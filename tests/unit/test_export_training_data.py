"""Smoke tests for scripts/export_training_data.py."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import export_training_data as etd  # noqa: E402


def _split_row(text: str, method: str) -> dict[str, object]:
    return {
        "source_text": text,
        "target_text": text.upper(),
        "source_lang": "lat",
        "source_year": 405,
        "target_lang": "eng",
        "target_year": 1901,
        "sentence_method": method,
    }


def test_main_exports_examples_eval_items_script_and_zip(tmp_path: Path) -> None:
    splits, evals, out = tmp_path / "splits", tmp_path / "eval", tmp_path / "out"
    splits.mkdir()
    evals.mkdir()
    rows = [_split_row("verbum", "verse_id"), _split_row("passus", "tei_citation"), _split_row("x" * 2000, "verse_id")]
    for name in ("train", "dev"):
        (splits / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    eval_rows = [
        {
            "id": "a",
            "system": "pipeline",
            "source": "lux",
            "source_lang": "lat",
            "source_year": 405,
            "target_lang": "eng",
            "target_year": 1901,
            "hypothesis": "light",
        },
        {
            "id": "b",
            "system": "pipeline",
            "source": "nox",
            "source_lang": "lat",
            "source_year": 405,
            "target_lang": "eng",
            "target_year": 1901,
            "hypothesis": None,
        },
    ]
    (evals / "pipeline_lat.jsonl").write_text("".join(json.dumps(r) + "\n" for r in eval_rows), encoding="utf-8")

    etd.main(["--name", "t", "--splits-dir", str(splits), "--eval-dir", str(evals), "--output-dir", str(out)])

    train = [json.loads(line) for line in (out / "t" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    # the passage-level pair and the over-long one are left out
    assert train == [{"input": "translate lat 405 to eng 1901: verbum", "target": "VERBUM"}]
    items = [json.loads(line) for line in (out / "t" / "eval_items" / "pipeline_lat.jsonl").read_text().splitlines()]
    assert [i["id"] for i in items] == ["a"] and items[0]["input"] == "translate lat 405 to eng 1901: lux"
    names = set(zipfile.ZipFile(out / "t.zip").namelist())
    assert {"train.jsonl", "dev.jsonl", "finetune_seq2seq.py", "README.txt", "eval_items/pipeline_lat.jsonl"} <= names
