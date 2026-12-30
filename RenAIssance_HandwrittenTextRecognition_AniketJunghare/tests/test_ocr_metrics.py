import jiwer
import pytest

from src.train_mim_trocr import OCRMetricAccumulator


@pytest.fixture
def transcriptions():
    truths = [
        "cat",
        "the quick brown fox jumps over the lazy dog",
        "hello world",
        "machine learning is interesting",
    ]

    preds = [
        "dog",
        "the quick brown fox jumps over the lazy dog",
        "hello world",
        "machine learning is interesting",
    ]

    return truths, preds


def test_matches_corpus_level_metrics(transcriptions):
    truths, preds = transcriptions

    metrics = OCRMetricAccumulator()
    metrics.update(truths, preds)

    cer, wer = metrics.compute()

    assert cer == pytest.approx(jiwer.cer(truths, preds))
    assert wer == pytest.approx(jiwer.wer(truths, preds))


@pytest.mark.parametrize("batch_size", [1, 2, 3, 4])
def test_batch_size_invariance(transcriptions, batch_size):
    truths, preds = transcriptions

    metrics = OCRMetricAccumulator()

    for i in range(0, len(truths), batch_size):
        metrics.update(
            truths[i:i + batch_size],
            preds[i:i + batch_size],
        )

    cer, wer = metrics.compute()

    assert cer == pytest.approx(jiwer.cer(truths, preds))
    assert wer == pytest.approx(jiwer.wer(truths, preds))


def test_perfect_predictions():
    metrics = OCRMetricAccumulator()

    metrics.update(
        ["hello world", "machine learning"],
        ["hello world", "machine learning"],
    )

    assert metrics.compute() == (0.0, 0.0)


@pytest.mark.parametrize(
    "truths,preds",
    [
        ([""], [""]),
        ([""], ["hello"]),
        (["hello"], [""]),
        (["", "hello"], ["world", "hello"]),
        (["", ""], ["hello", "world"]),
    ],
)
def test_empty_transcriptions(truths, preds):
    metrics = OCRMetricAccumulator()

    for truth, pred in zip(truths, preds):
        metrics.update([truth], [pred])

    cer, wer = metrics.compute()

    assert cer == pytest.approx(jiwer.cer(truths, preds))
    assert wer == pytest.approx(jiwer.wer(truths, preds))


def test_empty_validation_dataset():
    metrics = OCRMetricAccumulator()

    with pytest.raises(ValueError, match="empty validation dataset"):
        metrics.compute()


def test_checkpoint_ranking():
    truths = [
        "cat",
        "the quick brown fox jumps over the lazy dog",
    ]

    model_a_preds = [
        "dog",
        "the quick brown fox jumps over the lazy dog",
    ]

    model_b_preds = [
        "cat",
        "the slow brown cat jumps over the lazy dog",
    ]

    model_a = OCRMetricAccumulator()
    model_b = OCRMetricAccumulator()

    for truth, pred_a, pred_b in zip(
        truths, model_a_preds, model_b_preds
    ):
        model_a.update([truth], [pred_a])
        model_b.update([truth], [pred_b])

    cer_a, _ = model_a.compute()
    cer_b, _ = model_b.compute()

    assert cer_a == pytest.approx(
        jiwer.cer(truths, model_a_preds)
    )

    assert cer_b == pytest.approx(
        jiwer.cer(truths, model_b_preds)
    )

    assert cer_a < cer_b
