import contextlib
import importlib
import sys
import types
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _import_clip_reranking():
    """Import src.clip_reranking, stubbing heavy optional deps only if absent."""
    stubbed = []

    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ImportError:
            torch_stub = types.ModuleType("torch")
            torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
            torch_stub.device = lambda name: name
            torch_stub.no_grad = contextlib.nullcontext
            sys.modules["torch"] = torch_stub
            stubbed.append("torch")

    if "pandas" not in sys.modules:
        try:
            importlib.import_module("pandas")
        except ImportError:
            sys.modules["pandas"] = types.ModuleType("pandas")
            stubbed.append("pandas")

    if "PIL" not in sys.modules:
        try:
            importlib.import_module("PIL")
        except ImportError:
            pil_stub = types.ModuleType("PIL")
            pil_image_stub = types.ModuleType("PIL.Image")
            pil_stub.Image = pil_image_stub
            sys.modules["PIL"] = pil_stub
            sys.modules["PIL.Image"] = pil_image_stub
            stubbed.append("PIL")

    if "transformers" not in sys.modules:
        try:
            importlib.import_module("transformers")
        except ImportError:
            tf_stub = types.ModuleType("transformers")
            tf_stub.CLIPProcessor = object
            tf_stub.CLIPModel = object
            sys.modules["transformers"] = tf_stub
            stubbed.append("transformers")

    try:
        return importlib.import_module("src.clip_reranking")
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
            if name == "PIL":
                sys.modules.pop("PIL.Image", None)


clip_reranking = _import_clip_reranking()


class _FakeTensor:
    """Minimal tensor-like container supporting softmax, indexing, cpu, and tolist."""

    def __init__(self, array):
        self._array = np.asarray(array, dtype=np.float64)

    def softmax(self, dim=-1):
        shifted = self._array - np.max(self._array, axis=dim, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp, axis=dim, keepdims=True)
        return _FakeTensor(probs)

    def __getitem__(self, idx):
        return _FakeTensor(self._array[idx])

    def cpu(self):
        return self

    def tolist(self):
        return self._array.tolist()


class _FakeBatchEncoding(dict):
    """Dict-like processor output supporting .to(device)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def to(self, device):
        return self


class _FakeCLIPProcessor:
    """Whitespace-based tokenizer/processor mimicking CLIP BOS/EOS truncation and padding."""

    def __init__(self, model_max_length=77):
        self.tokenizer = types.SimpleNamespace(model_max_length=model_max_length)
        self.calls = []

    def __call__(self, text=None, images=None, return_tensors=None, padding=False,
                 truncation=False, max_length=None):
        self.calls.append({
            "text": list(text),
            "images": images,
            "return_tensors": return_tensors,
            "padding": padding,
            "truncation": truncation,
            "max_length": max_length,
        })

        # Simulate CLIP BPE sequence: [BOS] + content tokens + [EOS]
        encoded = [["<bos>"] + t.split() + ["<eos>"] for t in text]

        if truncation:
            limit = max_length if max_length is not None else self.tokenizer.model_max_length
            if limit is not None:
                truncated = []
                for seq in encoded:
                    if len(seq) > limit:
                        # Preserve BOS at index 0 and EOS at index limit - 1
                        seq = seq[: max(limit - 1, 0)] + (["<eos>"] if limit >= 2 else [])
                    truncated.append(seq)
                encoded = truncated

        if padding:
            pad_to = max(len(seq) for seq in encoded) if encoded else 0
            attention_mask = [[1] * len(seq) + [0] * (pad_to - len(seq)) for seq in encoded]
            encoded = [seq + ["<pad>"] * (pad_to - len(seq)) for seq in encoded]
        else:
            attention_mask = [[1] * len(seq) for seq in encoded]

        return _FakeBatchEncoding(input_ids=encoded, attention_mask=attention_mask, pixel_values=images)


class _FakeCLIPModel:
    """Fake CLIPModel enforcing text_config.max_position_embeddings like CLIPTextEmbeddings."""

    def __init__(self, max_position_embeddings=77, score_fn=None):
        self.config = types.SimpleNamespace(
            text_config=types.SimpleNamespace(max_position_embeddings=max_position_embeddings)
        )
        self._score_fn = score_fn
        self.seen_input_ids = []

    def __call__(self, input_ids=None, attention_mask=None, pixel_values=None, **kwargs):
        self.seen_input_ids = [list(seq) for seq in input_ids]
        max_pos = self.config.text_config.max_position_embeddings
        seq_len = max((len(seq) for seq in input_ids), default=0)
        if seq_len > max_pos:
            raise RuntimeError(
                f"The size of tensor a ({seq_len}) must match the size of tensor b ({max_pos}) "
                "at non-singleton dimension 1"
            )

        if self._score_fn is not None:
            logits = [self._score_fn(seq) for seq in input_ids]
        else:
            # Deterministic score based on truncated token sequence content
            logits = [float(sum(hash(tok) % 100 for tok in seq if tok != "<pad>")) / 100.0 for seq in input_ids]

        return types.SimpleNamespace(logits_per_image=_FakeTensor([logits]))


class TestClipReranking(unittest.TestCase):
    def test_short_candidates_scored_and_ranked(self):
        candidates = [
            "de los siete infantes",
            "de los siete enfantes",
            "de los siete nifantes",
        ]
        logprobs = [-200.0, -100.0, -300.0]

        def score_fn(seq):
            return 5.0 if "infantes" in seq else 0.0

        processor = _FakeCLIPProcessor(model_max_length=77)
        model = _FakeCLIPModel(max_position_embeddings=77, score_fn=score_fn)

        reranked = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
            device="cpu",
        )

        # Verify exact ranking order and fused score values
        expected_probs = _FakeTensor([[5.0, 0.0, 0.0]]).softmax(dim=1)[0].tolist()
        expected_norm_lps = [0.5, 1.0, 0.0]
        expected_scores = [0.5 * cp + 0.5 * nlp for cp, nlp in zip(expected_probs, expected_norm_lps)]

        self.assertEqual(
            [item[0] for item in reranked],
            ["de los siete infantes", "de los siete enfantes", "de los siete nifantes"],
        )
        self.assertAlmostEqual(reranked[0][2], expected_probs[0], places=6)
        self.assertAlmostEqual(reranked[0][3], expected_scores[0], places=6)
        self.assertAlmostEqual(reranked[1][3], expected_scores[1], places=6)
        self.assertAlmostEqual(reranked[2][3], expected_scores[2], places=6)
        for seq in model.seen_input_ids:
            self.assertEqual(seq[0], "<bos>")
            non_pad = [tok for tok in seq if tok != "<pad>"]
            self.assertEqual(non_pad[-1], "<eos>")

    def test_long_candidates_exceeding_context_limit_do_not_crash(self):
        # 194 words -> 196 tokens with <bos> and <eos>
        long_a = " ".join(["la", "feri"] * 97)
        long_b = " ".join(["la", "feri"] * 90)
        short_c = "short candidate"
        candidates = [long_a, long_b, short_c]
        logprobs = [-4195.52, -2912.17, -1704.05]

        processor = _FakeCLIPProcessor(model_max_length=77)
        model = _FakeCLIPModel(max_position_embeddings=77)

        # Confirm the model enforces the 77-token limit when inputs are untruncated
        untruncated = processor(text=candidates, images="fake_image", padding=True, truncation=False)
        self.assertEqual(len(untruncated["input_ids"][0]), 196)
        with self.assertRaises(RuntimeError):
            model(**untruncated)

        reranked = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
            device="cpu",
        )

        # Model actually received 77-token sequences with BOS and EOS preserved
        self.assertEqual(len(model.seen_input_ids), 3)
        for seq in model.seen_input_ids:
            self.assertEqual(len(seq), 77)
            self.assertEqual(seq[0], "<bos>")
            non_pad = [tok for tok in seq if tok != "<pad>"]
            self.assertEqual(non_pad[-1], "<eos>")

        # Full untruncated candidates remain preserved in output
        self.assertEqual({item[0] for item in reranked}, {long_a, long_b, short_c})

    def test_original_ocr_candidates_never_modified_and_preserved_in_output(self):
        full_long_a = " ".join(f"word{i}" for i in range(150)) + " tail_alpha"
        full_long_b = " ".join(f"word{i}" for i in range(150)) + " tail_beta"
        candidates = [full_long_a, full_long_b]
        original_snapshot = list(candidates)
        logprobs = [-50.0, -10.0]

        processor = _FakeCLIPProcessor(model_max_length=77)
        model = _FakeCLIPModel(max_position_embeddings=77)

        reranked = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )

        self.assertEqual(candidates, original_snapshot)
        self.assertEqual(len(model.seen_input_ids[0]), 77)
        self.assertEqual({item[0] for item in reranked}, {full_long_a, full_long_b})
        # Also verify generator inputs work without consuming texts before ranking
        reranked_gen = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=(t for t in candidates),
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )
        self.assertEqual({item[0] for item in reranked_gen}, {full_long_a, full_long_b})

    def test_candidates_differing_only_after_context_limit_tie_clip_and_break_by_logprobs(self):
        # 77-token limit holds <bos> + 75 content tokens + <eos>.
        # Differing at token index 76+ produces identical truncated token sequences.
        shared_prefix = " ".join(f"tok{i}" for i in range(75))
        cand_lower_lp = f"{shared_prefix} ending_one extra_a"
        cand_higher_lp = f"{shared_prefix} ending_two extra_b"
        candidates = [cand_lower_lp, cand_higher_lp]
        logprobs = [-500.0, -100.0]

        processor = _FakeCLIPProcessor(model_max_length=77)
        model = _FakeCLIPModel(max_position_embeddings=77)

        reranked = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )

        # Truncated sequences seen by the model are identical and preserve BOS/EOS
        self.assertEqual(model.seen_input_ids[0], model.seen_input_ids[1])
        self.assertEqual(len(model.seen_input_ids[0]), 77)
        self.assertEqual(model.seen_input_ids[0][0], "<bos>")
        self.assertEqual(model.seen_input_ids[0][-1], "<eos>")

        # CLIP scores tie at 0.5 each; higher logprob yields score 0.75 vs 0.25
        self.assertAlmostEqual(reranked[0][2], 0.5, places=6)
        self.assertAlmostEqual(reranked[1][2], 0.5, places=6)
        self.assertAlmostEqual(reranked[0][3], 0.75, places=6)
        self.assertAlmostEqual(reranked[1][3], 0.25, places=6)
        self.assertEqual([item[0] for item in reranked], [cand_higher_lp, cand_lower_lp])

    def test_candidates_differing_after_limit_preserve_order_when_logprobs_also_tie(self):
        shared_prefix = " ".join(f"tok{i}" for i in range(75))
        cand_first = f"{shared_prefix} first_tail"
        cand_second = f"{shared_prefix} second_tail"
        candidates = [cand_first, cand_second]
        logprobs = [-250.0, -250.0]

        processor = _FakeCLIPProcessor(model_max_length=77)
        model = _FakeCLIPModel(max_position_embeddings=77)

        reranked = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )

        self.assertAlmostEqual(reranked[0][2], reranked[1][2], places=6)
        self.assertAlmostEqual(reranked[0][3], reranked[1][3], places=6)
        self.assertEqual([item[0] for item in reranked], [cand_first, cand_second])

    def test_uses_model_configured_max_position_embeddings_not_hardcoded_77(self):
        candidates = [" ".join(f"w{i}" for i in range(60)), "short text"]
        logprobs = [-10.0, -20.0]

        # Processor reports 77, but model config restricts context to 32
        processor = _FakeCLIPProcessor(model_max_length=77)
        model = _FakeCLIPModel(max_position_embeddings=32)

        self.assertEqual(clip_reranking.get_clip_max_length(model, processor), 32)
        reranked = clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )

        self.assertEqual(processor.calls[0]["max_length"], 32)
        self.assertEqual(len(model.seen_input_ids[0]), 32)
        self.assertEqual(model.seen_input_ids[0][0], "<bos>")
        self.assertEqual(model.seen_input_ids[0][-1], "<eos>")
        self.assertEqual({item[0] for item in reranked}, set(candidates))

    def test_validates_tokenizer_model_max_length_fallback_and_rejects_sentinels(self):
        valid_processor = _FakeCLIPProcessor(model_max_length=64)
        model_without_text_config = types.SimpleNamespace(config=types.SimpleNamespace())
        self.assertEqual(clip_reranking.get_clip_max_length(model_without_text_config, valid_processor), 64)

        # Unrealistic Hugging Face sentinel (e.g. int(1e30)) and invalid values must be rejected
        for invalid_value in (int(1e30), 1_000_000, 0, -1, True, "77"):
            bad_processor = _FakeCLIPProcessor(model_max_length=invalid_value)
            self.assertIsNone(clip_reranking.get_clip_max_length(model_without_text_config, bad_processor))

        # When both text_config and tokenizer carry sentinel/invalid values, max_length is omitted
        recording_processor = _FakeCLIPProcessor(model_max_length=int(1e30))

        class _NoLimitModel(_FakeCLIPModel):
            def __call__(self, input_ids=None, attention_mask=None, pixel_values=None, **kwargs):
                self.seen_input_ids = [list(seq) for seq in input_ids]
                logits = [1.0 for _ in input_ids]
                return types.SimpleNamespace(logits_per_image=_FakeTensor([logits]))

        clip_reranking.rerank_candidates(
            image="fake_image",
            pred_texts=["alpha", "beta"],
            logprobs=[-1.0, -2.0],
            clip_model=_NoLimitModel(max_position_embeddings=int(1e30)),
            clip_processor=recording_processor,
            alpha=0.5,
        )
        self.assertTrue(recording_processor.calls[0]["truncation"])
        self.assertIsNone(recording_processor.calls[0]["max_length"])


def _load_real_clip_deps():
    """Attempt to load real torch/PIL/transformers and locally cached CLIP weights."""
    try:
        import ast
        import csv
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).eval()
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
        return {
            "ast": ast,
            "csv": csv,
            "torch": torch,
            "Image": Image,
            "model": model,
            "processor": processor,
        }
    except Exception:
        return None


class TestRealClipReranking(unittest.TestCase):
    """Integration regression tests against real openai/clip-vit-base-patch32."""

    @classmethod
    def setUpClass(cls):
        cls.deps = _load_real_clip_deps()
        if cls.deps is None:
            raise unittest.SkipTest("Real torch/transformers/PIL or cached openai/clip-vit-base-patch32 unavailable")

    def test_real_clip_196_token_csv_case_fails_untruncated_and_succeeds_with_fix(self):
        csv_path = PROJECT_ROOT / "output" / "mim_trocr_predictions.csv"
        if not csv_path.exists():
            self.skipTest("output/mim_trocr_predictions.csv not present")

        with open(csv_path, encoding="utf-8") as f:
            row687 = list(self.deps["csv"].DictReader(f))[687]

        self.assertEqual(row687["image_name"], "Rodrigo_00443_23.png")
        candidates = self.deps["ast"].literal_eval(row687["predictions"])
        logprobs = self.deps["ast"].literal_eval(row687["logprobs"])
        image = self.deps["Image"].new("RGB", (384, 64), color=(255, 255, 255))
        model = self.deps["model"]
        processor = self.deps["processor"]

        # Confirm the real processor + model fail on the 196-token sequence without truncation
        untruncated = processor(text=candidates, images=image, return_tensors="pt", padding=True)
        self.assertEqual(tuple(untruncated["input_ids"].shape), (5, 196))
        with self.assertRaises((RuntimeError, ValueError)):
            with self.deps["torch"].no_grad():
                model(**untruncated)

        # Confirm rerank_candidates respects configured 77-token limit and preserves full strings
        configured_max = clip_reranking.get_clip_max_length(model, processor)
        self.assertEqual(configured_max, 77)
        reranked = clip_reranking.rerank_candidates(
            image=image,
            pred_texts=candidates,
            logprobs=logprobs,
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )
        self.assertEqual(len(reranked), 5)
        self.assertEqual({item[0] for item in reranked}, set(candidates))

    def test_real_clip_tokenizer_preserves_bos_and_eos_at_77_tokens(self):
        model = self.deps["model"]
        processor = self.deps["processor"]
        image = self.deps["Image"].new("RGB", (64, 64), color=(128, 128, 128))
        max_len = clip_reranking.get_clip_max_length(model, processor)

        long_text = " ".join(["manuscript"] * 120)
        encoded = processor(
            text=[long_text],
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        input_ids = encoded["input_ids"][0]
        self.assertEqual(len(input_ids), 77)
        self.assertEqual(int(input_ids[0]), processor.tokenizer.bos_token_id)
        self.assertEqual(int(input_ids[-1]), processor.tokenizer.eos_token_id)

    def test_real_clip_candidates_differing_after_limit_tie_clip_and_break_by_logprobs(self):
        model = self.deps["model"]
        processor = self.deps["processor"]
        image = self.deps["Image"].new("RGB", (64, 64), color=(200, 200, 200))

        shared_prefix = " ".join(["manuscript"] * 90)
        cand_lower_lp = f"{shared_prefix} alpha_ending"
        cand_higher_lp = f"{shared_prefix} beta_ending"
        candidates = [cand_lower_lp, cand_higher_lp]

        reranked = clip_reranking.rerank_candidates(
            image=image,
            pred_texts=candidates,
            logprobs=[-500.0, -100.0],
            clip_model=model,
            clip_processor=processor,
            alpha=0.5,
        )

        self.assertAlmostEqual(reranked[0][2], reranked[1][2], places=6)
        self.assertEqual([item[0] for item in reranked], [cand_higher_lp, cand_lower_lp])


if __name__ == "__main__":
    unittest.main()
