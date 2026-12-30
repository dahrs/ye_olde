"""Unit tests for ye_olde.ingest.pair_filters."""

from __future__ import annotations

from ye_olde.ingest.pair_filters import length_ratio_ok


def test_length_ratio_ok_accepts_ordinary_translations_and_rejects_outliers() -> None:
    assert length_ratio_ok("Arma virumque cano", "I sing of arms and the man")
    assert not length_ratio_ok("a", "a very much longer translation")
    assert not length_ratio_ok("a very much longer source text", "b")


def test_length_ratio_ok_rejects_empty_text() -> None:
    assert not length_ratio_ok("", "text")
    assert not length_ratio_ok("text", "")
