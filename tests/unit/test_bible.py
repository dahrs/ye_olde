"""Unit tests for ye_olde.ingest.bible — no network, tiny inline editions."""

from __future__ import annotations

from pathlib import Path

import pytest

from ye_olde.ingest import bible
from ye_olde.ingest.bible import BibleCatalog, BibleEdition


def _catalog() -> BibleCatalog:
    return BibleCatalog(
        editions={
            "lat": BibleEdition(lang="lat", year=405, title="Vulgate", translator="Jerome", versification="vulgate"),
            "dra": BibleEdition(lang="eng", year=1752, title="DRA", translator="Challoner", versification="vulgate"),
            "kjv": BibleEdition(lang="eng", year=1769, title="KJV", translator="KJV team", versification="hebrew"),
            "lxx": BibleEdition(lang="grc", year=-200, title="LXX", translator="unknown", versification="lxx"),
        },
        pairs={"lat": ["dra", "kjv"]},
    )


def test_parse_vpl_reads_verses_and_strips_editorial_marks(tmp_path: Path) -> None:
    path = tmp_path / "x_vpl.txt"
    path.write_text("\ufeffGEN 1:1 In the beginning\nPSA 23:1 The LORD [is] my  shepherd ¶\n\n", encoding="utf-8")

    assert bible.parse_vpl(path) == {"GEN 1:1": "In the beginning", "PSA 23:1": "The LORD is my shepherd"}


def test_parse_vpl_rejects_a_line_that_is_not_a_verse(tmp_path: Path) -> None:
    path = tmp_path / "x_vpl.txt"
    path.write_text("GEN 1:1 ok\nnot a verse line\n", encoding="utf-8")

    with pytest.raises(ValueError, match=":2 is not a verse-per-line entry"):
        bible.parse_vpl(path)


def test_pair_editions_pairs_old_testament_within_one_numbering_family() -> None:
    source = {"PSA 22:1": "Dominus regit me", "JOH 1:1": "In principio erat Verbum"}
    target = {"PSA 22:1": "The Lord ruleth me", "JOH 1:1": "In the beginning was the Word"}

    records, stats = bible.pair_editions("lat", source, "dra", target, _catalog())

    assert [r["citation"] for r in records] == ["PSA 22:1", "JOH 1:1"]
    assert stats.paired == 2


def test_pair_editions_skips_old_testament_across_numbering_families() -> None:
    # Vulgate Psalm 22 is the King James Psalm 23: same id, different verse.
    source = {"PSA 22:1": "Dominus regit me", "JOH 1:1": "In principio erat Verbum"}
    target = {"PSA 22:1": "My God, my God, why hast thou forsaken me", "JOH 1:1": "In the beginning was the Word"}

    records, stats = bible.pair_editions("lat", source, "kjv", target, _catalog())

    assert [r["citation"] for r in records] == ["JOH 1:1"]
    assert stats.other_family_old_testament == 1


def test_pair_editions_drops_length_ratio_outliers_and_missing_verses() -> None:
    source = {"JOH 1:1": "In principio erat Verbum", "JOH 1:2": "Hoc erat", "JOH 1:3": "x"}
    target = {"JOH 1:1": "In the beginning was the Word", "JOH 1:2": "The same was in the beginning with God " * 3}

    records, stats = bible.pair_editions("lat", source, "dra", target, _catalog())

    assert [r["citation"] for r in records] == ["JOH 1:1"]
    assert (stats.length_ratio_outliers, stats.missing_in_target) == (1, 1)
    assert stats.outlier_books == {"JOH": 1}


def test_pair_editions_writes_the_align_record_shape() -> None:
    records, _ = bible.pair_editions(
        "lat", {"JOH 1:1": "In principio"}, "dra", {"JOH 1:1": "In the beginning"}, _catalog(), ingested_at="t"
    )

    record = records[0]
    assert record["pair_id"] == "bible_latxdra_JOH_1_1"
    assert record["source"] == {"lang_code": "lat", "year": 405, "work": "Vulgate", "author": "Jerome"}
    assert record["source_tokens"] == ["In", "principio"]
    assert record["alignment_links"] == []
    assert record["sentence_method"] == "verse_id"
    assert record["metadata"]["license"] == "public domain"


def test_load_catalog_rejects_a_pair_naming_an_undefined_edition(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(
        "editions:\n  a: {lang: lat, year: 405, title: T, translator: J, versification: vulgate}\npairs:\n  a: [b]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="'b'"):
        bible.load_catalog(path)


def test_load_catalog_reads_the_real_catalogue() -> None:
    catalog = bible.load_catalog(Path(__file__).resolve().parents[2] / "data" / "catalog" / "bible_editions.yaml")

    assert catalog.editions["latVUC"].year == 405
    assert "engDRA" in catalog.pairs["latVUC"]


def test_work_folder_name_and_bitext_filename_follow_corpus_naming() -> None:
    catalog = _catalog()

    assert bible.work_folder_name(catalog.editions["lxx"]) == "grc-BC200-LXX-unknown-eBible_org"
    assert bible.bitext_filename(catalog.editions["lxx"], catalog.editions["kjv"]) == "grc--200_eng-1769.bitext.jsonl"


def test_parse_vpl_maps_greek_verse_suffixes_to_latin_ones(tmp_path: Path) -> None:
    # The Septuagint writes 1KI 5:14α where Brenton's translation writes 1KI 5:14a.
    path = tmp_path / "x_vpl.txt"
    path.write_text("1KI 5:14 base\n1KI 5:14α first extra\n1KI 5:14κ tenth extra\n", encoding="utf-8")

    assert list(bible.parse_vpl(path)) == ["1KI 5:14", "1KI 5:14a", "1KI 5:14k"]
