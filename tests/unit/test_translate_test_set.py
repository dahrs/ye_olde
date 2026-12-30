"""Unit tests for eval/translate_test_set.py; no LLM: systems are stubbed or
`reference:<year>`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import translate_test_set as tts  # noqa: E402


def _row(pair_id: str, source: str, target_year: int, target: str, **extra: object) -> dict[str, object]:
    row: dict[str, object] = {
        "pair_id": pair_id,
        "split": "test",
        "work_key": "lat-405-Vulgata-Jerome-eBible_org",
        "source_lang": "lat",
        "source_year": 405,
        "target_lang": "eng",
        "target_year": target_year,
        "source_text": source,
        "target_text": target,
        "citation": "JOH 1:1",
        "sentence_method": "verse_id",
    }
    row.update(extra)
    return row


def _split_file(tmp_path: Path) -> Path:
    rows = [
        _row("p1_1901", "In principio erat Verbum", 1901, "In the beginning was the Word"),
        _row("p1_1769", "In principio erat Verbum", 1769, "In the beginning was the Word."),
        _row("p2_1769", "Et Verbum caro factum est", 1769, "And the Word was made flesh"),
        _row("p3_1901", "Ego sum lux mundi", 1901, "I am the light of the world"),
        _row("g1_1901", "Ἐν ἀρχῇ ἦν ὁ λόγος", 1901, "In the beginning was the Word", source_lang="grc"),
    ]
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _items(tmp_path: Path) -> list[tts.TestItem]:
    return tts.load_items(
        _split_file(tmp_path),
        source_lang="lat",
        source_year=None,
        target_lang="eng",
        target_year=1901,
        work_filter=None,
    )


def test_load_items_groups_editions_and_keeps_only_sentences_with_a_primary_reference(tmp_path: Path) -> None:
    items = _items(tmp_path)
    assert [i.item_id for i in items] == ["p1_1901", "p3_1901"]
    assert items[0].references_by_year == {
        1901: "In the beginning was the Word",
        1769: "In the beginning was the Word.",
    }


def test_sample_items_is_deterministic_for_a_seed() -> None:
    items = [
        tts.TestItem(f"id{i}", "w", None, "lat", 405, f"s{i}", "eng", 1901, f"r{i}", {1901: f"r{i}"}) for i in range(50)
    ]
    first = [i.item_id for i in tts.sample_items(items, 10, seed=3)]
    assert first == [i.item_id for i in tts.sample_items(items, 10, seed=3)]
    assert len(set(first)) == 10
    assert tts.sample_items(items, None, seed=3) == items


def test_run_resumes_and_retries_failed_items(tmp_path: Path) -> None:
    items = _items(tmp_path)
    output = tmp_path / "out.jsonl"
    calls: list[str] = []

    def flaky(item: tts.TestItem) -> str:
        calls.append(item.item_id)
        if item.item_id == "p3_1901" and calls.count("p3_1901") == 1:
            raise RuntimeError("usage limit")
        return item.source_text.upper()

    assert tts.run(items, flaky, "stub", output) == (1, 1)
    assert tts.run(items, flaky, "stub", output) == (1, 0)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["p1_1901", "p3_1901"]
    assert all(r["hypothesis"] and r["error"] is None for r in rows)
    assert calls == ["p1_1901", "p3_1901", "p3_1901"]


def test_run_refuses_output_written_by_another_system(tmp_path: Path) -> None:
    items = _items(tmp_path)
    output = tmp_path / "out.jsonl"
    tts.run(items, tts.make_translator("reference:1769"), "reference:1769", output)
    with pytest.raises(ValueError, match="reference:1769"):
        tts.run(items, tts.make_translator("reference:1769"), "pipeline", output)


def test_make_translator_reference_returns_that_edition_or_fails() -> None:
    item = tts.TestItem("x", "w", None, "lat", 405, "s", "eng", 1901, "r", {1901: "r", 1769: "old"})
    assert tts.make_translator("reference:1769")(item) == "old"
    with pytest.raises(KeyError):
        tts.make_translator("reference:2000")(item)
    with pytest.raises(ValueError, match="unknown system"):
        tts.make_translator("mystery")


def test_load_items_without_target_year_uses_each_sentences_latest_translation(tmp_path: Path) -> None:
    items = tts.load_items(
        _split_file(tmp_path),
        source_lang="lat",
        source_year=None,
        target_lang="eng",
        target_year=None,
        work_filter=None,
        sentence_method="verse_id",
    )
    by_source = {i.source_text: (i.target_year, i.primary_reference) for i in items}
    assert by_source["In principio erat Verbum"] == (1901, "In the beginning was the Word")
    assert by_source["Et Verbum caro factum est"] == (1769, "And the Word was made flesh")
    assert (
        tts.load_items(
            _split_file(tmp_path),
            source_lang="lat",
            source_year=None,
            target_lang="eng",
            target_year=None,
            work_filter=None,
            sentence_method="tei_citation",
        )
        == []
    )


def test_load_items_skips_excluded_works(tmp_path: Path) -> None:
    items = tts.load_items(
        _split_file(tmp_path),
        source_lang="lat",
        source_year=None,
        target_lang="eng",
        target_year=1901,
        work_filter=None,
        exclude_works=frozenset({"lat-405-Vulgata-Jerome-eBible_org"}),
    )
    assert items == []
