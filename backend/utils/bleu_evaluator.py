"""
BLEU score evaluation for radiology report generation.
"""

from __future__ import annotations

import logging
from typing import List, Sequence, Union

logger = logging.getLogger(__name__)

try:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False
    logger.warning("nltk not available; BLEU scores will return 0.0")


def _tokenize(text: str) -> List[str]:
    return text.lower().strip().split()


def compute_bleu(
    reference: str,
    hypothesis: str,
    n_gram: int = 4,
) -> float:
    """
    Compute BLEU-n for a single reference/hypothesis pair.

    Args:
        reference: Ground-truth report.
        hypothesis: Generated report.
        n_gram: 1, 2, or 4 (weights adjusted accordingly).

    Returns:
        BLEU score in [0, 1].
    """
    if not _NLTK_AVAILABLE:
        return 0.0

    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0

    if n_gram == 1:
        weights = (1.0, 0, 0, 0)
    elif n_gram == 2:
        weights = (0.5, 0.5, 0, 0)
    else:
        weights = (0.25, 0.25, 0.25, 0.25)

    smooth = SmoothingFunction().method1
    return float(sentence_bleu([ref_tokens], hyp_tokens, weights=weights, smoothing_function=smooth))


def bleu_1(reference: str, hypothesis: str) -> float:
    return compute_bleu(reference, hypothesis, n_gram=1)


def bleu_2(reference: str, hypothesis: str) -> float:
    return compute_bleu(reference, hypothesis, n_gram=2)


def bleu_4(reference: str, hypothesis: str) -> float:
    return compute_bleu(reference, hypothesis, n_gram=4)


def corpus_bleu_scores(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, float]:
    """Average BLEU-1, BLEU-2, BLEU-4 over a corpus."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses length mismatch")
    if not references:
        return {"bleu_1": 0.0, "bleu_2": 0.0, "bleu_4": 0.0}

    b1 = [bleu_1(r, h) for r, h in zip(references, hypotheses)]
    b2 = [bleu_2(r, h) for r, h in zip(references, hypotheses)]
    b4 = [bleu_4(r, h) for r, h in zip(references, hypotheses)]
    return {
        "bleu_1": float(sum(b1) / len(b1)),
        "bleu_2": float(sum(b2) / len(b2)),
        "bleu_4": float(sum(b4) / len(b4)),
    }
