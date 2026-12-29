"""Smoke tests for scripts/build_bible_pairs.py — no network: editions are
pre-placed in the raw directory, so `ensure_downloaded` never fetches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_bible_pairs  # noqa: E402

_CATALOG = """
editions:
  latA: {lang: lat, year: 405, title: Vulgate, translator: Jerome, versification: vulgate}
  engB: {lang: eng, year: 1752, title: DRA, translator: Challoner, versification: vulgate}
pairs:
  latA: [engB]
"""


def _write_edition(raw_dir: Path, edition_id: str, text: str) -> None:
    (raw_dir / edition_id).mkdir(parents=True)
    (raw_dir / edition_id / f"{edition_id}_vpl.txt").write_text(text, encoding="utf-8")


def test_main_writes_a_bitext_file_per_configured_pair(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(_CATALOG, encoding="utf-8")
    raw, out = tmp_path / "raw", tmp_path / "out"
    _write_edition(raw, "latA", "JOH 1:1 In principio erat Verbum\n")
    _write_edition(raw, "engB", "JOH 1:1 In the beginning was the Word\n")

    build_bible_pairs.main(["--catalog", str(catalog), "--raw-dir", str(raw), "--output-dir", str(out)])

    written = out / "lat-405-Vulgate-Jerome-eBible_org" / "lat-405_eng-1752.bitext.jsonl"
    records = [json.loads(line) for line in written.read_text(encoding="utf-8").splitlines()]
    assert [r["citation"] for r in records] == ["JOH 1:1"]


def test_ensure_downloaded_skips_an_edition_already_on_disk(tmp_path: Path, monkeypatch) -> None:
    _write_edition(tmp_path, "latA", "JOH 1:1 x\n")
    monkeypatch.setattr(build_bible_pairs.httpx, "get", lambda *a, **k: pytest.fail("must not download"))

    assert build_bible_pairs.ensure_downloaded(tmp_path, "latA").name == "latA_vpl.txt"


def test_main_exits_non_zero_when_the_catalogue_is_invalid(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("editions: {}\npairs:\n  missing: [also_missing]\n", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        build_bible_pairs.main(["--catalog", str(catalog), "--raw-dir", str(tmp_path), "--output-dir", str(tmp_path)])

    assert excinfo.value.code == 1
