from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from PIL import Image
from transformers import ViTConfig, ViTModel

from src.train_mim_trocr import (
    MIMDataset,
    MIMHead,
    run_mim_pretraining,
)


class DummyTokenizer:
    model_max_length = 8
    pad_token_id = 0

    def __call__(self, *args, **kwargs):
        return SimpleNamespace(
            input_ids=torch.tensor(
                [[1, 2, 3, 0, 0, 0, 0, 0]]
            )
        )


class DummyProcessor:
    tokenizer = DummyTokenizer()
    feature_extractor = SimpleNamespace(
        size={"height": 32, "width": 32}
    )

    def __init__(self, pixels):
        self.pixels = pixels

    def __call__(self, images, return_tensors):
        return SimpleNamespace(
            pixel_values=self.pixels.unsqueeze(0)
        )


@pytest.fixture
def sample_data(tmp_path):
    image_dir = tmp_path / "images"
    text_dir = tmp_path / "texts"

    image_dir.mkdir()
    text_dir.mkdir()

    Image.new("RGB", (32, 32), "white").save(
        image_dir / "sample.png"
    )

    (text_dir / "sample.txt").write_text(
        "sample transcription",
        encoding="utf-8"
    )

    # Give every patch a distinct nonzero value.
    pixels = torch.ones(3, 32, 32)

    pixels[:, :16, :16] = 1.0
    pixels[:, :16, 16:] = 2.0
    pixels[:, 16:, :16] = 3.0
    pixels[:, 16:, 16:] = 4.0

    processor = DummyProcessor(pixels)

    return image_dir, text_dir, processor, pixels


def extract_patches(pixels):
    return (
        pixels.unfold(1, 16, 16)
        .unfold(2, 16, 16)
        .permute(1, 2, 0, 3, 4)
        .reshape(-1, 768)
    )


@pytest.fixture
def mim_sample(sample_data):
    image_dir, text_dir, processor, pixels = sample_data

    dataset = MIMDataset(
        str(image_dir),
        str(text_dir),
        processor
    )

    item = dataset[0]

    return item, pixels


def test_mask_ratio(mim_sample):
    item, _ = mim_sample

    indices = item["mask_indices"]

    assert len(indices) == 2
    assert len(torch.unique(indices)) == 2
    assert torch.all(indices >= 0)
    assert torch.all(indices < 4)


def test_selected_patches_are_masked(mim_sample):
    item, _ = mim_sample

    patches = extract_patches(item["pixel_values"])
    indices = item["mask_indices"]

    assert torch.all(patches[indices] == 0)


def test_unselected_patches_remain_unchanged(mim_sample):
    item, original_pixels = mim_sample

    original_patches = extract_patches(original_pixels)
    masked_patches = extract_patches(item["pixel_values"])

    selected = set(item["mask_indices"].tolist())

    unselected = [
        i for i in range(4)
        if i not in selected
    ]

    assert torch.equal(
        masked_patches[unselected],
        original_patches[unselected]
    )


def test_reconstruction_targets_are_preserved(mim_sample):
    item, original_pixels = mim_sample

    original_patches = extract_patches(original_pixels)
    indices = item["mask_indices"]

    assert item["patch_targets"].shape == (2, 768)

    assert torch.equal(
        item["patch_targets"],
        original_patches[indices]
    )


def test_original_image_is_not_modified(mim_sample):
    _, original_pixels = mim_sample

    original_patches = extract_patches(original_pixels)

    expected_values = torch.tensor(
        [1.0, 2.0, 3.0, 4.0]
    )

    assert torch.equal(
        original_patches[:, 0],
        expected_values
    )

    assert torch.all(
        original_patches == expected_values[:, None]
    )


def test_mim_head_selects_correct_patch_embeddings():
    head = MIMHead(
        hidden_size=2,
        patch_size=16,
        image_size=32
    )

    head.decoder = nn.Identity()

    # Patch-only embeddings, following the MIMHead contract.
    hidden = torch.tensor([
        [
            [10.0, 10.0],
            [20.0, 20.0],
            [30.0, 30.0],
            [40.0, 40.0]
        ]
    ])

    mask_indices = [torch.tensor([0, 2])]

    actual = head(hidden, mask_indices)[0]

    expected = torch.tensor([
        [10.0, 10.0],
        [30.0, 30.0]
    ])

    assert torch.equal(actual, expected)


def test_mim_training_step(sample_data, monkeypatch):
    image_dir, text_dir, processor, _ = sample_data

    config = ViTConfig(
        image_size=32,
        patch_size=16,
        num_channels=3,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64
    )

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = ViTModel(config)

    model = TinyModel()

    captured = {}

    original_forward = model.encoder.forward

    def capture_encoder_forward(*args, **kwargs):
        pixels = kwargs["pixel_values"]

        captured["pixels"] = pixels.detach().clone()

        output = original_forward(*args, **kwargs)

        captured["hidden"] = (
            output.last_hidden_state.detach().clone()
        )

        return output

    monkeypatch.setattr(
        model.encoder,
        "forward",
        capture_encoder_forward
    )

    original_head_forward = MIMHead.forward

    def capture_head_forward(self, hidden, indices):
        captured["head_input"] = hidden.detach().clone()
        captured["indices"] = torch.stack(
            list(indices)
        ).detach().clone()

        return original_head_forward(
            self, hidden, indices
        )

    monkeypatch.setattr(
        MIMHead,
        "forward",
        capture_head_forward
    )

    initial_weights = (
        model.encoder.embeddings
        .patch_embeddings.projection.weight
        .detach().clone()
    )

    run_mim_pretraining(
        model=model,
        processor=processor,
        image_dir=str(image_dir),
        transcription_dir=str(text_dir),
        device=torch.device("cpu"),
        mim_epochs=1,
        batch_size=1,
        lr=1e-3
    )

    # Four patches plus the CLS token.
    assert captured["hidden"].shape == (1, 5, 32)

    # The reconstruction head must receive only four patch tokens.
    assert captured["head_input"].shape == (1, 4, 32)

    assert torch.equal(
        captured["head_input"],
        captured["hidden"][:, 1:, :]
    )

    # Verify the encoder actually received masked patches.
    patches = extract_patches(captured["pixels"][0])
    indices = captured["indices"][0]

    assert torch.all(patches[indices] == 0)

    # Verify that backpropagation updated the encoder.
    updated_weights = (
        model.encoder.embeddings
        .patch_embeddings.projection.weight
        .detach()
    )

    assert torch.isfinite(updated_weights).all()

    assert not torch.equal(
        initial_weights,
        updated_weights
    )