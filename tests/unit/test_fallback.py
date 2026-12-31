"""Unit tests for fallback/: `retrieval.lookup` is monkeypatched throughout
— none of this should need a live Search API, matching test_retrieval.py's
own mocking of httpx one layer down.
"""

from __future__ import annotations

import pytest

from ye_olde import fallback
from ye_olde.retrieval import LookupHit


def _hit(span: str | None, confidence: float, **overrides: object) -> LookupHit:
    base: dict[str, object] = {
        "pair_id": "p1",
        "target_sentence": "sentence containing the word",
        "highlighted_span": span,
        "source_sentence": "source sentence",
        "citation": "Sir Gawayne",
        "confidence": confidence,
    }
    base.update(overrides)
    return LookupHit(**base)


def test_resolve_returns_the_highlighted_word_not_the_whole_sentence(monkeypatch):
    # The bug this guards against: an earlier version used a whole
    # /search hit's sentence text as if it were a single word's attested
    # form. /lookup's highlighted_span is the actual word-level form.
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: [_hit("gaeth", 0.9)])
    result = fallback.resolve("goes", "eng", 2000, "enm", 1400)
    assert result.status == "attested"
    assert result.form == "gaeth"


def test_resolve_skips_a_hit_with_no_highlighted_span(monkeypatch):
    # Word-alignment hasn't covered this pair (spec §6) -- no word-level
    # form to extract, so it must never fall back to the whole sentence.
    hits = [_hit(None, 0.95), _hit("gaeth", 0.8)]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("goes", "eng", 2000, "enm", 1400)
    assert result.status == "attested"
    assert result.form == "gaeth"


def test_resolve_does_not_let_many_unusable_hits_hide_a_usable_one(monkeypatch):
    # Regression test for the bug found live (2026-11-06) querying "bearn"
    # against real ang/eng data: several no-span hits sat ahead of the
    # first usable (spanned) hit in confidence order. Unusable hits are
    # dropped before ranking, so the real match is still found.
    hits = [_hit(None, 0.99 - i * 0.01) for i in range(5)] + [_hit("gaeth", 0.8)]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("goes", "eng", 2000, "enm", 1400)
    assert result.status == "attested"
    assert result.form == "gaeth"


def test_resolve_skips_low_confidence_hits(monkeypatch):
    hits = [_hit("weak-match", 0.2), _hit("gaeth", 0.9)]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("goes", "eng", 2000, "enm", 1400)
    assert result.form == "gaeth"


def test_resolve_falls_back_to_source_term_when_only_unusable_hits_exist(monkeypatch):
    # A hit with no span and a hit below threshold -- neither usable.
    hits = [_hit(None, 0.99), _hit("weak", 0.1)]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("television", "eng", 2000, "enm", 1400)
    assert result.status == "anachronism-passthrough"
    assert result.form == "television"


def test_resolve_falls_back_to_source_term_when_no_hits_at_all(monkeypatch):
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: [])
    result = fallback.resolve("television", "eng", 2000, "enm", 1400)
    assert result.status == "anachronism-passthrough"
    assert result.form == "television"


def test_resolve_passes_through_both_language_year_pairs(monkeypatch):
    captured = {}

    def fake_lookup(text, lang, year, target_lang, target_year, *, lemma=None):
        captured.update(text=text, lang=lang, year=year, target_lang=target_lang, target_year=target_year)
        return []

    monkeypatch.setattr(fallback.retrieval, "lookup", fake_lookup)
    fallback.resolve("light", "enm", 1400, "eng", 1999)
    assert captured == {"text": "light", "lang": "enm", "year": 1400, "target_lang": "eng", "target_year": 1999}


def test_resolve_loan_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="first_borrowing_year"):
        fallback.resolve_loan("term", "eng", 2000, "enm", 1400)


def test_resolve_constructed_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="constructed-compound"):
        fallback.resolve_constructed("term", "eng", 2000, "enm", 1400)


def test_resolve_prefers_an_exact_match_over_a_more_confident_fuzzy_one(monkeypatch):
    hits = [
        _hit("madness", 0.95, matched_surface="rabies", edit_distance=2),
        _hit("face", 0.8, matched_surface="facies", edit_distance=0),
    ]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("facies", "lat", 2, "eng", 1855)
    assert result.form == "face"


def test_resolve_rejects_a_near_spelling_of_a_different_lemma(monkeypatch):
    # Found live (2026-12-25): puella (girl) matched mella and came back "honey".
    hits = [_hit("honey", 0.95, matched_surface="mella", edit_distance=2, matched_lemma="mel")]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("puella", "lat", 2, "eng", 1855, lemma="puella")
    assert result.status == "unattested"


def test_resolve_accepts_another_inflection_of_the_same_lemma(monkeypatch):
    hits = [_hit("learn", 0.9, matched_surface="Discite", edit_distance=3, matched_lemma="disco")]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("discit", "lat", 2, "eng", 1855, lemma="disco")
    assert result.form == "learn"


def test_resolve_ranks_a_same_lemma_match_ahead_of_an_uncomparable_fuzzy_one(monkeypatch):
    hits = [
        _hit("unknown", 0.95, matched_surface="curas", edit_distance=1),
        _hit("cares", 0.8, matched_surface="curae", edit_distance=1, matched_lemma="cura"),
    ]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("cura", "lat", 2, "eng", 1855, lemma="cura")
    assert result.form == "cares"


def test_resolve_queries_the_lemma_when_the_surface_form_finds_nothing(monkeypatch):
    queried = []

    def fake_lookup(text, *a, **k):
        queried.append(text)
        if text == "disco":
            return [_hit("learn", 0.9, matched_surface="disco", edit_distance=0, matched_lemma="disco")]
        return []

    monkeypatch.setattr(fallback.retrieval, "lookup", fake_lookup)
    result = fallback.resolve("discimus", "lat", 2, "eng", 1855, lemma="disco")
    assert queried == ["discimus", "disco"]
    assert result.form == "learn"


def test_resolve_keeps_accepting_fuzzy_spelling_variants_when_no_lemma_is_known(monkeypatch):
    # þat/that-style historical spelling variants are why /lookup is fuzzy.
    hits = [_hit("that", 0.9, matched_surface="þat", edit_distance=1)]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("that", "eng", 2000, "enm", 1400)
    assert result.form == "that"


def test_resolve_marks_an_unfound_word_unattested_between_different_languages(monkeypatch):
    # Keeping the source word made lat->eng output macaronic (smoke test, 2026-12-26).
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: [])
    result = fallback.resolve("tutela", "lat", 2, "eng", 1855, lemma="tutela")
    assert result.status == "unattested"
    assert result.form == "tutela"


def test_resolve_keeps_the_passthrough_between_stages_of_the_same_language(monkeypatch):
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: [])
    result = fallback.resolve("bearn", "ang", 975, "eng", 2021)
    assert result.status == "anachronism-passthrough"


def test_resolve_rejects_a_span_that_translates_a_longer_phrase(monkeypatch):
    # Production check (2026-12-28): καὶ came back as "supplicating and entreating".
    hits = [
        _hit("supplicating and entreating", 0.95, matched_surface="καὶ", edit_distance=0, link_token_count=3),
        _hit("and", 0.8, matched_surface="καὶ", edit_distance=0, link_token_count=1),
    ]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("καὶ", "grc", 100, "eng", 1910, lemma="καί")
    assert result.form == "and"


def test_resolve_marks_a_word_unattested_when_only_phrase_links_match(monkeypatch):
    hits = [_hit("Woe that it should be", 0.95, matched_surface="οὐχ", edit_distance=0, link_token_count=2)]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("οὐχ", "grc", 100, "eng", 1910, lemma="οὐ")
    assert result.status == "unattested"


def test_resolve_rejects_a_name_sense_for_a_lowercase_common_noun(monkeypatch):
    # Found in the 2026-12-29 baseline: ἥλιος (the sun) matched Ἥλιον, lemma
    # Ἥλιος (the god), and came back "Helios".
    hits = [_hit("Helios", 0.85, matched_surface="Ἥλιον", edit_distance=1, matched_lemma="Ἥλιος")]
    monkeypatch.setattr(fallback.retrieval, "lookup", lambda *a, **k: hits)
    result = fallback.resolve("ἥλιος", "grc", 100, "eng", 1917, lemma="ἥλιος")
    assert result.status == "unattested"
