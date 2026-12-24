import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from clip_reranking import fuse_and_rerank


def test_fuse_and_rerank_orders_by_combined_score():
    pred_texts = ["cand_a", "cand_b", "cand_c"]
    logprobs = [-10.0, -2.0, -6.0]
    clip_probs = [0.8, 0.1, 0.1]

    reranked = fuse_and_rerank(pred_texts, logprobs, clip_probs, alpha=0.5)

    assert [item[0] for item in reranked] == ["cand_b", "cand_a", "cand_c"]
    assert reranked[0][3] == pytest.approx(0.55)
    assert reranked[1][3] == pytest.approx(0.40)


def test_fuse_and_rerank_handles_equal_logprobs():
    pred_texts = ["first", "second"]
    logprobs = [-5.0, -5.0]
    clip_probs = [0.2, 0.8]

    reranked = fuse_and_rerank(pred_texts, logprobs, clip_probs, alpha=0.5)

    assert [item[0] for item in reranked] == ["second", "first"]
    assert reranked[0][3] == pytest.approx(0.4)


def test_fuse_and_rerank_handles_empty_inputs():
    assert fuse_and_rerank([], [], []) == []


def test_fuse_and_rerank_raises_on_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        fuse_and_rerank(["a", "b"], [-1.0], [0.5, 0.5])
