#!/usr/bin/env python
"""Builds verse-aligned Bible pairs (spec §14) from the public-domain eBible.org
editions listed in `data/catalog/bible_editions.yaml`.

Downloads each edition's verse-per-line file once (skipped if already there),
pairs editions by verse id as the catalogue's `pairs` section says, and writes
`<output-dir>/<work folder>/<lang>-<year>_<lang>-<year>.bitext.jsonl` in the same
record format as `scripts/align_corpus.py`, so `scripts/build_index.py` can read
it. No LLM and no embeddings are involved. See `ye_olde.ingest.bible`.

`data/bible` is a symlink to the external drive (the full set is hundreds of MB).

Usage:
    python scripts/build_bible_pairs.py
    python scripts/build_bible_pairs.py --only latVUC grctr
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx

from ye_olde.common.logging import get_logger
from ye_olde.ingest.bible import (
    SOURCE_URL,
    BibleCatalog,
    bitext_filename,
    load_catalog,
    pair_editions,
    parse_vpl,
    work_folder_name,
)

_log = get_logger(__name__)


def _vpl_path(raw_dir: Path, edition_id: str) -> Path:
    return raw_dir / edition_id / f"{edition_id}_vpl.txt"


def ensure_downloaded(raw_dir: Path, edition_id: str) -> Path:
    """Downloads and extracts `<edition_id>_vpl.txt` unless it's already there."""
    path = _vpl_path(raw_dir, edition_id)
    if path.exists():
        return path
    response = httpx.get(SOURCE_URL.format(edition_id=edition_id), timeout=180, follow_redirects=True)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        data = archive.read(path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def build_pairs(catalog: BibleCatalog, raw_dir: Path, output_dir: Path, only: list[str] | None) -> list[str]:
    """Writes every configured pair; returns one summary line per pair."""
    stamp = datetime.now(UTC).isoformat()
    verses_by_edition: dict[str, dict[str, str]] = {}

    def verses(edition_id: str) -> dict[str, str]:
        if edition_id not in verses_by_edition:
            verses_by_edition[edition_id] = parse_vpl(ensure_downloaded(raw_dir, edition_id))
        return verses_by_edition[edition_id]

    summary = []
    for source_id, target_ids in catalog.pairs.items():
        if only and source_id not in only:
            continue
        source = catalog.editions[source_id]
        folder = output_dir / work_folder_name(source)
        folder.mkdir(parents=True, exist_ok=True)
        for target_id in target_ids:
            target = catalog.editions[target_id]
            records, stats = pair_editions(
                source_id, verses(source_id), target_id, verses(target_id), catalog, ingested_at=stamp
            )
            out_path = folder / bitext_filename(source, target)
            with out_path.open("w", encoding="utf-8") as out:
                for record in records:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
            summary.append(
                f"{source_id} -> {target_id}: {stats.paired} pairs "
                f"(dropped: {stats.other_family_old_testament} other-numbering OT, "
                f"{stats.missing_in_target} missing in target, {stats.length_ratio_outliers} length outliers, "
                f"{stats.empty} empty)"
            )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalog", default="data/catalog/bible_editions.yaml")
    parser.add_argument("--raw-dir", default="data/bible/raw", help="where downloaded editions are kept")
    parser.add_argument("--output-dir", default="data/bible/processed", help="where bitext folders are written")
    parser.add_argument("--only", nargs="+", help="build only the pairs whose source is one of these edition ids")
    args = parser.parse_args(argv)

    try:
        catalog = load_catalog(args.catalog)
        summary = build_pairs(catalog, Path(args.raw_dir), Path(args.output_dir), args.only)
    except Exception:
        # Boundary catch (CLAUDE.md "Error handling"): network, zip and file
        # errors end up in logs/ye_olde.log, not only a terminal traceback.
        _log.exception("build_bible_pairs failed")
        raise SystemExit(1) from None
    for line in summary:
        print(f"[bible] {line}", file=sys.stderr)


if __name__ == "__main__":
    main()
