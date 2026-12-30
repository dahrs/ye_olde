"""Smoke tests for scripts/build_perseus_sections.py's per-work step, on an
in-memory work (no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_perseus_sections as bps  # noqa: E402
from ye_olde.ingest.perseus_sections import WorkFolderIndex  # noqa: E402
from ye_olde.ingest.structured_sources import PerseusWork, TeiDocument, _parse_xml  # noqa: E402


def _doc(role: str, lang: str, version: str, year: int | None, sections: list[tuple[str, str]]) -> TeiDocument:
    divs = "".join(f'<div type="textpart" n="{n}"><p>{text}</p></div>' for n, text in sections)
    root = _parse_xml(f'<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>{divs}</body></text></TEI>'.encode())
    urn = f"urn:cts:greekLit:tlg0032.tlg007.perseus-{version}"
    return TeiDocument(role=role, urn=urn, lang=lang, url=f"https://x/{version}.xml", author="A", year=year, root=root)  # type: ignore[arg-type]


def _raw_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "raw" / "grc-BC360-Hiero-Xenophon-Perseus_Digital_Library"
    folder.mkdir(parents=True)
    (folder / "grc-BC360-Hiero-Xenophon-Perseus_Digital_Library.txt").write_text("x", encoding="utf-8")
    (folder / "eng-1925-Hiero-E_C_Marchant-Perseus_Digital_Library.txt").write_text("x", encoding="utf-8")
    return tmp_path / "raw"


def test_pair_work_writes_one_bitext_per_translation_under_the_acquired_folder(tmp_path: Path) -> None:
    sections = [("1", "Πρῶτον λέγω."), ("2", "Δεύτερον λέγω.")]
    work = PerseusWork(
        work_lang="grc",
        title="Hiero",
        original_author="Xenophon",
        documents=[
            _doc("edition", "grc", "grc2", None, sections),
            _doc("translation", "eng", "eng2", 1925, [("1", "I speak first."), ("2", "I speak second.")]),
            _doc("translation", "eng", "eng3", 1925, [("1", "First I say."), ("2", "Second I say.")]),
        ],
    )
    out = tmp_path / "out"
    entry = bps.pair_work(work, WorkFolderIndex(_raw_dir(tmp_path)), out, ingested_at="t")

    assert entry["status"] == "paired" and entry["pairs"] == 4
    folder = out / "grc-BC360-Hiero-Xenophon-Perseus_Digital_Library"
    assert sorted(p.name for p in folder.iterdir()) == [
        "grc--360_eng-1925.bitext.jsonl",
        "grc--360_eng-1925_perseus-eng3.bitext.jsonl",
    ]
    first = json.loads((folder / "grc--360_eng-1925.bitext.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert (first["source"]["year"], first["target_text"], first["citation"]) == (-360, "I speak first.", "1")


def test_pair_work_skips_a_work_not_acquired_under_data_raw(tmp_path: Path) -> None:
    work = PerseusWork(
        work_lang="grc",
        title="Unknown work",
        original_author="Nobody",
        documents=[
            _doc("edition", "grc", "grc2", None, [("1", "α")]),
            _doc("translation", "eng", "eng2", 1900, [("1", "a")]),
        ],
    )
    entry = bps.pair_work(work, WorkFolderIndex(_raw_dir(tmp_path)), tmp_path / "out", ingested_at="t")
    assert entry["status"] == "skipped" and "data/raw" in entry["reason"]
