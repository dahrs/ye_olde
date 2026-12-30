"""Smoke tests for scripts/build_splits.py on a tiny fake corpus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_splits  # noqa: E402

_CONFIG = """
bible_books: {test: [JOH], dev: []}
works: {test: [], dev: [lat-2-Ars-Ovid-Perseus_Digital_Library]}
test_percent: 0
dev_percent: 0
perseus_bible_books: {}
"""


def _record(pair_id: str, citation: str) -> dict[str, object]:
    return {
        "pair_id": pair_id,
        "source": {"lang_code": "lat", "year": 405},
        "target": {"lang_code": "eng", "year": 1769},
        "source_text": "src",
        "target_text": "tgt",
        "citation": citation,
        "sentence_method": "verse_id",
    }


def _write(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_main_writes_each_pair_to_its_split(tmp_path: Path) -> None:
    config = tmp_path / "split.yaml"
    config.write_text(_CONFIG, encoding="utf-8")
    bible, works, out = tmp_path / "bible", tmp_path / "works", tmp_path / "out"
    _write(
        bible / "lat-405-Vulgate-Jerome-eBible_org" / "lat-405_eng-1769.bitext.jsonl",
        [_record("bible_a_JOH_1_1", "JOH 1:1"), _record("bible_a_MAT_1_1", "MAT 1:1")],
    )
    _write(works / "lat-2-Ars-Ovid-Perseus_Digital_Library" / "lat-2_eng-1900.bitext.jsonl", [_record("ars_0", "1")])

    build_splits.main(
        ["--config", str(config), "--input-dir", str(bible), "--input-dir", str(works), "--output-dir", str(out)]
    )

    def ids(split: str) -> list[str]:
        return [json.loads(line)["pair_id"] for line in (out / f"{split}.jsonl").read_text().splitlines()]

    assert ids("test") == ["bible_a_JOH_1_1"]
    assert ids("train") == ["bible_a_MAT_1_1"]
    assert ids("dev") == ["ars_0"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["test"]["by_language_pair"] == {"lat_eng": 1}
    first = json.loads((out / "test.jsonl").read_text().splitlines()[0])
    assert first["source_year"] == 405 and first["target_lang"] == "eng" and "source_tokens" not in first
