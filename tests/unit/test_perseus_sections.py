"""Unit tests for ye_olde.ingest.perseus_sections."""

from __future__ import annotations

from pathlib import Path

from ye_olde.ingest import perseus_sections as ps


def test_merge_to_depth_joins_children_into_their_ancestor_in_order() -> None:
    sections = {("1", "1"): "a", ("1", "2"): "b", ("2",): "c", ("2", "1"): "d"}
    assert ps.merge_to_depth(sections, 1) == {("1",): "a b", ("2",): "c d"}
    assert ps.merge_to_depth(sections, 2) == sections


def test_pair_sections_uses_the_deepest_depth_both_sides_cover() -> None:
    source = {("1", "1"): "Primus sermo est.", ("1", "2"): "Secundus sermo est."}
    target = {("1", "1"): "The first speech.", ("1", "2"): "The second speech."}
    pairs, stats = ps.pair_sections(source, target)
    assert stats.depth == 2 and stats.coverage == 1.0
    assert pairs == [
        (("1", "1"), "Primus sermo est.", "The first speech."),
        (("1", "2"), "Secundus sermo est.", "The second speech."),
    ]


def test_pair_sections_falls_back_to_chapters_when_the_translation_has_no_sections() -> None:
    source = {("1", "1"): "Primus.", ("1", "2"): "Secundus.", ("2", "1"): "Tertius."}
    target = {("1",): "The first and second.", ("2",): "The third."}
    pairs, stats = ps.pair_sections(source, target)
    assert stats.depth == 1
    assert [p[0] for p in pairs] == [("1",), ("2",)]
    assert pairs[0][1] == "Primus. Secundus."


def test_pair_sections_refuses_documents_whose_citations_do_not_match() -> None:
    pairs, stats = ps.pair_sections({("1",): "Unus."}, {("7",): "Seven."})
    assert pairs == [] and stats.depth is None and stats.coverage_by_depth == {1: 0.0}


def test_pair_sections_drops_too_long_and_length_ratio_outliers() -> None:
    long_text = "x" * (ps.MAX_PASSAGE_CHARS + 1)
    source = {("1",): long_text, ("2",): "Breve.", ("3",): "Rectum est."}
    target = {("1",): long_text, ("2",): "A far, far, far longer English rendering of it.", ("3",): "It is right."}
    pairs, stats = ps.pair_sections(source, target)
    assert [p[0] for p in pairs] == [("3",)]
    assert (stats.too_long, stats.length_ratio_outliers, stats.paired) == (1, 1, 1)


def test_build_records_has_the_align_record_shape() -> None:
    source = ps.Side("grc", -360, "Hiero", "Xenophon", "urn:cts:greekLit:tlg0032.tlg007.perseus-grc2", "https://g")
    target = ps.Side(
        "eng", 1925, "Hiero", "E. C. Marchant", "urn:cts:greekLit:tlg0032.tlg007.perseus-eng2", "https://e"
    )
    (record,) = ps.build_records([(("1", "2"), "ὦ Σιμωνίδη", "Simonides")], source, target, ingested_at="t")
    assert record["pair_id"] == "perseus_tlg0032.tlg007_perseus-grc2xperseus-eng2_1.2"
    assert record["citation"] == "1.2"
    assert record["source"] == {"lang_code": "grc", "year": -360, "work": "Hiero", "author": "Xenophon"}
    assert record["sentence_method"] == "tei_citation" and record["alignment_links"] == []
    assert record["metadata"]["source_urls"] == ["https://g", "https://e"]


def test_work_folder_index_finds_an_acquired_work_by_language_title_and_author(tmp_path: Path) -> None:
    folder = tmp_path / "grc-BC360-Hiero-Xenophon-Perseus_Digital_Library"
    folder.mkdir()
    (folder / "grc-BC360-Hiero-Xenophon-Perseus_Digital_Library.txt").write_text("x", encoding="utf-8")
    (folder / "eng-1925-Hiero-Edgar_Carew_Marchant-Perseus_Digital_Library.txt").write_text("x", encoding="utf-8")
    index = ps.WorkFolderIndex(tmp_path)
    found = index.find("grc", "Hiero", "Xenophon")
    assert found is not None and found[0] == folder and found[1].year == -360
    assert index.find("lat", "Hiero", "Xenophon") is None
    assert index.find("grc", "Hiero", "Plato") is None
