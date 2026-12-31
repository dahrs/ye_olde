"""Smoke tests for scripts/split_perseus_sentences.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import split_perseus_sentences as sps  # noqa: E402


def _passage(source_text: str, target_text: str) -> dict[str, object]:
    return {
        "pair_id": "perseus_w_grc2xeng2_1.1",
        "source": {"lang_code": "lat", "year": -50, "work": "W", "author": "A"},
        "target": {"lang_code": "eng", "year": 1900, "work": "W", "author": "T"},
        "source_text": source_text,
        "target_text": target_text,
        "citation": "1.1",
        "sentence_method": "tei_citation",
        "alignment_links": [],
        "metadata": {"license": "CC BY-SA 4.0", "source_urls": ["a", "b"]},
    }


def test_main_writes_sentence_pairs_and_drops_short_ones(tmp_path: Path) -> None:
    source = "SOC. Primus homo venit ad urbem magnam. Secundus homo domi mansit diu et quievit."
    target = "Soc. The first man came to the great city. The second man stayed long at home and rested."
    folder = tmp_path / "in" / "lat-BC50-W-A-Perseus_Digital_Library"
    folder.mkdir(parents=True)
    (folder / "lat--50_eng-1900.bitext.jsonl").write_text(json.dumps(_passage(source, target)) + "\n", encoding="utf-8")

    sps.main(["--input-dir", str(tmp_path / "in"), "--output-dir", str(tmp_path / "out")])

    written = tmp_path / "out" / folder.name / "lat--50_eng-1900.bitext.jsonl"
    records = [json.loads(line) for line in written.read_text(encoding="utf-8").splitlines()]
    assert [r["target_text"] for r in records] == [
        "The first man came to the great city.",
        "The second man stayed long at home and rested.",
    ]
    assert [r["pair_id"] for r in records] == ["perseus_w_grc2xeng2_1.1.1", "perseus_w_grc2xeng2_1.1.2"]
    assert records[0]["sentence_method"] == "tei_citation+gale_church"
    assert records[0]["citation"] == "1.1" and "bead_cost" in records[0]["metadata"]
