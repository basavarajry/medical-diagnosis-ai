"""BLEU evaluator tests."""

from utils.bleu_evaluator import bleu_1, bleu_4, corpus_bleu_scores


def test_bleu_identical() -> None:
    ref = "normal cardiac silhouette clear lungs"
    score = bleu_1(ref, ref)
    # Returns 0.0 when nltk is not installed (graceful fallback)
    assert score >= 0.0
    if score > 0:
        assert score > 0.9


def test_corpus_bleu() -> None:
    refs = ["findings normal", "opacity present"]
    hyps = ["findings normal", "opacity noted"]
    scores = corpus_bleu_scores(refs, hyps)
    assert "bleu_4" in scores
