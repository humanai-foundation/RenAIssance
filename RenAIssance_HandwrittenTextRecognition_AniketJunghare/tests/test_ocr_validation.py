from types import SimpleNamespace

import jiwer
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

import src.train_mim_trocr as training


class DummyDataset(Dataset):

    def __init__(self, *args, **kwargs):
        self.samples = [0, 1]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return {
            "pixel_values": torch.tensor([float(index)]),
            "labels": torch.tensor([index + 1]),
        }


class DummyProcessor:

    def __init__(self):
        self.tokenizer = SimpleNamespace(
            cls_token_id=0,
            pad_token_id=0,
        )

        self.texts = {
            1: "cat",
            2: "the quick brown fox jumps over the lazy dog",
            3: "dog",
            4: "the slow brown cat jumps over the lazy dog",
        }

        self.saved_paths = []

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [
            self.texts[int(sequence[0].item())]
            for sequence in sequences
        ]

    def save_pretrained(self, path):
        self.saved_paths.append(path)


class DummyModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(torch.tensor(1.0))
        self.config = SimpleNamespace()

        self.validation_epoch = 0
        self.saved_epochs = []

    def forward(self, pixel_values, labels):
        loss = self.weight.square()

        return SimpleNamespace(loss=loss)

    def eval(self):
        self.validation_epoch += 1
        return super().eval()

    def generate(self, pixel_values, **kwargs):
        sample_ids = pixel_values[:, 0].long()

        if self.validation_epoch == 1:
            # Model A predictions
            prediction_ids = [3, 2]
        else:
            # Model B predictions
            prediction_ids = [1, 4]

        return torch.tensor(
            [[prediction_ids[i]] for i in sample_ids.tolist()],
            device=pixel_values.device,
        )

    def save_pretrained(self, path):
        self.saved_epochs.append(self.validation_epoch)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_supervised_validation_uses_corpus_metrics(
    monkeypatch,
    capsys,
    batch_size,
):
    monkeypatch.setattr(
        training,
        "HandwritingDataset",
        DummyDataset,
    )

    model = DummyModel()
    processor = DummyProcessor()

    training.run_supervised_finetuning(
        model=model,
        processor=processor,
        train_dir="unused",
        train_txt_dir="unused",
        val_dir="unused",
        val_txt_dir="unused",
        device=torch.device("cpu"),
        num_epochs=2,
        batch_size=batch_size,
    )

    output = capsys.readouterr().out

    truths = [
        "cat",
        "the quick brown fox jumps over the lazy dog",
    ]

    predictions_a = [
        "dog",
        "the quick brown fox jumps over the lazy dog",
    ]

    predictions_b = [
        "cat",
        "the slow brown cat jumps over the lazy dog",
    ]

    cer_a = jiwer.cer(truths, predictions_a)
    wer_a = jiwer.wer(truths, predictions_a)

    cer_b = jiwer.cer(truths, predictions_b)
    wer_b = jiwer.wer(truths, predictions_b)

    epoch_lines = [
        line for line in output.splitlines()
        if "Val CER:" in line
    ]

    assert len(epoch_lines) == 2

    assert (
        f"Val CER: {cer_a:.4f} | Val WER: {wer_a:.4f}"
        in epoch_lines[0]
    )

    assert (
        f"Val CER: {cer_b:.4f} | Val WER: {wer_b:.4f}"
        in epoch_lines[1]
    )

    # Model A has the lower corpus-level CER.
    # Model B must not overwrite its checkpoint.
    assert cer_a < cer_b
    assert model.saved_epochs == [1]

    assert processor.saved_paths == [
        "best_mim_trocr_model"
    ]
