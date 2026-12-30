"""Unit tests for eval/score_translations.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import score_translations  # noqa: E402


def _write(path: Path, system: str, rows: list[tuple[str | None, str, dict[str, str]]]) -> Path:
    lines = []
    for i, (hypothesis, primary, refs) in enumerate(rows):
        row = {
            "id": f"id{i}",
            "system": system,
            "citation": "JOH 1:1",
            "source_lang": "lat",
            "source_year": 405,
            "target_lang": "eng",
            "target_year": 1901,
            "source": "src",
            "hypothesis": hypothesis,
            "primary_reference": primary,
            "references_by_year": refs,
            "seconds": 2.0,
            "error": None if hypothesis else "RuntimeError: x",
        }
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_score_file_counts_errors_and_scores_the_rest(tmp_path: Path) -> None:
    text = "in the beginning was the word of god"
    path = _write(tmp_path / "p.jsonl", "pipeline", [(text, text, {"1901": text}), (None, text, {"1901": text})])
    score = score_translations.score_file(path)
    assert (score["scored"], score["errors"]) == (1, 1)
    assert score["chrf_primary"] == pytest.approx(100.0)
    assert score["direction"] == "lat 405 → eng 1901"


def test_score_file_leaves_a_reference_systems_own_edition_out_of_all_refs(tmp_path: Path) -> None:
    old, new = "and the word was made flesh", "the word became a human being"
    path = _write(tmp_path / "r.jsonl", "reference:1769", [(old, new, {"1769": old, "1901": new})])
    score = score_translations.score_file(path)
    assert score["mean_references"] == 1.0
    assert score["chrf_all"] == pytest.approx(score["chrf_primary"])
    assert score["chrf_all"] < 100


def test_format_report_has_one_row_per_file(tmp_path: Path) -> None:
    text = "in the beginning was the word of god"
    scores = [score_translations.score_file(_write(tmp_path / "p.jsonl", "pipeline", [(text, text, {"1901": text})]))]
    report = score_translations.format_report(scores)
    assert "| pipeline | lat 405 → eng 1901 | 1 | 0 | 100.0 |" in report


def test_score_file_direction_shows_a_range_of_target_years(tmp_path: Path) -> None:
    text = "in the beginning was the word of god"
    path = _write(tmp_path / "p.jsonl", "pipeline", [(text, text, {"1901": text}), (text, text, {"1901": text})])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["target_year"] = 1925
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert score_translations.score_file(path)["direction"] == "lat 405 → eng 1901..1925"
