"""Unit tests for ye_olde.ingest.length_align."""

from __future__ import annotations

from ye_olde.ingest import length_align as la


def test_split_sentences_uses_each_languages_sentence_ends() -> None:
    assert la.split_sentences("Quis est? Est homo. Venit; abiit.", "lat") == ["Quis est?", "Est homo.", "Venit; abiit."]
    # Greek ";" is a question mark; the raised dot is a colon
    assert la.split_sentences("τίς ἐστιν; ἄνθρωπος· ἦλθεν. ", "grc") == ["τίς ἐστιν;", "ἄνθρωπος· ἦλθεν."]
    assert la.split_sentences("He came; he went. Then?", "eng") == ["He came; he went.", "Then?"]


def test_split_sentences_keeps_abbreviations_and_closing_quotes_together() -> None:
    text = "M. Tullius dixit. Cn. Pompeius tacuit. “Veni.” Tum abiit."
    assert la.split_sentences(text, "lat") == ["M. Tullius dixit.", "Cn. Pompeius tacuit.", "“Veni.”", "Tum abiit."]


def test_gale_church_align_pairs_one_to_one_when_lengths_agree() -> None:
    source = ["a" * 40, "b" * 80, "c" * 20]
    target = ["x" * 44, "y" * 90, "z" * 21]
    beads = la.gale_church_align(source, target)
    assert [(b.source_start, b.source_end, b.target_start, b.target_end) for b in beads] == [
        (0, 1, 0, 1),
        (1, 2, 1, 2),
        (2, 3, 2, 3),
    ]


def test_gale_church_align_merges_a_sentence_split_in_two() -> None:
    source = ["a" * 40, "b" * 100, "c" * 30]
    target = ["x" * 42, "y" * 50, "w" * 52, "z" * 31]
    beads = la.gale_church_align(source, target)
    assert [(b.source_start, b.source_end, b.target_start, b.target_end) for b in beads] == [
        (0, 1, 0, 1),
        (1, 2, 1, 3),
        (2, 3, 3, 4),
    ]


def test_gale_church_align_returns_nothing_for_an_empty_side() -> None:
    assert la.gale_church_align([], ["x"]) == []


def test_align_passage_returns_a_one_sentence_passage_whole() -> None:
    assert la.align_passage("Veni, vidi, vici.", "I came. I saw. I conquered.", "lat", "eng") == [
        ("Veni, vidi, vici.", "I came. I saw. I conquered.", 0.0)
    ]


def test_align_passage_joins_sentences_of_a_bead() -> None:
    source = "Primus homo venit ad urbem. Secundus homo, qui erat fessus et aeger, domi mansit diu."
    target = "The first man came to the city. The second man was tired. And he was ill, so he stayed at home."
    pairs = la.align_passage(source, target, "lat", "eng")
    assert [(s, t) for s, t, _ in pairs] == [
        ("Primus homo venit ad urbem.", "The first man came to the city."),
        (
            "Secundus homo, qui erat fessus et aeger, domi mansit diu.",
            "The second man was tired. And he was ill, so he stayed at home.",
        ),
    ]
