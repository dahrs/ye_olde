"""Unit tests for eval/mt_metrics.py. The expected scores were computed with
sacrebleu 2.6.0 (`corpus_chrf(..., word_order=2)`, `corpus_bleu`) on
2026-12-29; on 304 real Bible test sentences the two implementations also
agreed to six decimals, with one and with two references.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import mt_metrics  # noqa: E402

_HYPOTHESES = [
    "And the Word was made flesh, and dwelt among us.",
    "In the beginning was the Word.",
    "He came not to his own (people).",
]
_REFS_A = [
    "And the Word became flesh, and lived among us.",
    "In the beginning was the Word, and the Word was with God.",
    "He came unto his own, and his own received him not.",
]
_REFS_B = ["And the Word was made flesh, and dwelt among us.", "In the beginning was the Word", "He came to his own."]


def test_corpus_chrf_pp_matches_sacrebleu_single_reference() -> None:
    refs = [[r] for r in _REFS_A]
    assert mt_metrics.corpus_chrf_pp(_HYPOTHESES, refs) == pytest.approx(48.819105947968424)


def test_corpus_bleu_matches_sacrebleu_single_reference() -> None:
    refs = [[r] for r in _REFS_A]
    assert mt_metrics.corpus_bleu(_HYPOTHESES, refs) == pytest.approx(26.597020710893176)


def test_corpus_scores_match_sacrebleu_with_two_references() -> None:
    refs = [[a, b] for a, b in zip(_REFS_A, _REFS_B, strict=True)]
    assert mt_metrics.corpus_chrf_pp(_HYPOTHESES, refs) == pytest.approx(92.12597988979341)
    assert mt_metrics.corpus_bleu(_HYPOTHESES, refs) == pytest.approx(66.41500742579542)


def test_corpus_scores_are_100_for_identical_text_and_0_for_empty_hypothesis() -> None:
    sentence = ["the quick brown fox jumps over the lazy dog"]
    assert mt_metrics.corpus_chrf_pp(sentence, [sentence]) == pytest.approx(100.0)
    assert mt_metrics.corpus_bleu(sentence, [sentence]) == pytest.approx(100.0)
    assert mt_metrics.corpus_chrf_pp([""], [sentence]) == 0.0
    assert mt_metrics.corpus_bleu([""], [sentence]) == 0.0


def test_corpus_scores_reject_mismatched_or_empty_references() -> None:
    with pytest.raises(ValueError, match="reference lists"):
        mt_metrics.corpus_bleu(["a", "b"], [["a"]])
    with pytest.raises(ValueError, match="at least one reference"):
        mt_metrics.corpus_chrf_pp(["a"], [[]])
