#!/usr/bin/env python
"""Builds Perseus passage pairs by TEI citation number (spec §14), with no LLM.

For every work in the PerseusDL canonical repositories that has an English
translation, fetches the original-language edition(s) and the English
translation(s), pairs passages that share a citation
(`ye_olde.ingest.perseus_sections`) and writes
`<output-dir>/<work folder>/<lang>-<year>_<lang>-<year>.bitext.jsonl` in the
`scripts/align_corpus.py` record format.

A work is paired only if it is already acquired under `data/raw/` (matched
by title and author): its folder name becomes the work's split key and its
original file gives the composition year, which otherwise only an LLM call
provides. Other works are skipped and counted.

Progress is kept in `<output-dir>/../progress.json` (one entry per
`__cts__.xml` URL), so a stopped run resumes; `--retry-errors` retries works
that failed. `data/perseus_sections` is a symlink to the external drive.

Usage:
    python scripts/build_perseus_sections.py
    python scripts/build_perseus_sections.py --repo PerseusDL/canonical-latinLit --limit 20
    python scripts/build_perseus_sections.py --only tlg0032
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ye_olde.common.logging import get_logger
from ye_olde.ingest.align import PairRecord
from ye_olde.ingest.perseus_sections import Side, WorkFolderIndex, build_records, pair_sections
from ye_olde.ingest.structured_sources import (
    PerseusWork,
    TeiDocument,
    discover_perseus_cts_urls,
    fetch_perseus_work,
    tei_citation_sections,
)

_log = get_logger(__name__)

_DEFAULT_REPOS = ["PerseusDL/canonical-greekLit", "PerseusDL/canonical-latinLit"]
_TARGET_LANGS = {"eng"}
# Milestone units tried for splitting divisions; the one pairing more passages wins (prose is
# usually cut by section, verse by Perseus's `card` milestones, see `tei_citation_sections`).
_MILESTONES: tuple[tuple[str, ...], ...] = (("section",), ("card",))


def _version(urn: str) -> str:
    return urn.rsplit(".", 1)[-1]


def pair_work(work: PerseusWork, index: WorkFolderIndex, output_dir: Path, *, ingested_at: str) -> dict[str, Any]:
    """Pairs one fetched work and writes its bitext files; returns its progress entry."""
    editions = [d for d in work.documents if d.role == "edition" and d.lang == work.work_lang]
    translations = [d for d in work.documents if d.role == "translation" and d.lang in _TARGET_LANGS]
    if not editions or not translations:
        return {"status": "skipped", "reason": "no edition or no English translation"}
    found = index.find(work.work_lang, work.title, work.original_author or "unknown")
    if found is None:
        return {"status": "skipped", "reason": "not acquired under data/raw (no composition year)"}
    folder, anchor = found
    edition_sections = {
        (d.urn, units): tei_citation_sections(d.root, milestone_units=units) for d in editions for units in _MILESTONES
    }
    files: list[dict[str, Any]] = []
    written: set[str] = set()
    for translation in translations:
        if translation.year is None:
            files.append({"translation": translation.urn, "skipped": "no publication year"})
            continue
        best: tuple[TeiDocument, tuple[str, ...], list[tuple[tuple[str, ...], str, str]], Any] | None = None
        for units in _MILESTONES:
            target_sections = tei_citation_sections(translation.root, milestone_units=units)
            for edition in editions:
                pairs, stats = pair_sections(edition_sections[(edition.urn, units)], target_sections)
                if best is None or len(pairs) > len(best[2]):
                    best = (edition, units, pairs, stats)
        assert best is not None
        edition, units, pairs, stats = best
        entry: dict[str, Any] = {
            "edition": edition.urn,
            "translation": translation.urn,
            "milestones": list(units),
            **asdict(stats),
        }
        if pairs:
            source = Side(
                lang=work.work_lang,
                year=anchor.year,
                work=work.title,
                author=edition.author or anchor.author,
                urn=edition.urn,
                url=edition.url,
            )
            target = Side(
                lang=translation.lang,
                year=translation.year,
                work=work.title,
                author=translation.author or "unknown",
                urn=translation.urn,
                url=translation.url,
            )
            records = build_records(pairs, source, target, ingested_at=ingested_at)
            name = f"{source.lang}-{source.year}_{target.lang}-{target.year}"
            if name in written:
                name += f"_{_version(translation.urn)}"
            written.add(name)
            _write_records(output_dir / folder.name / f"{name}.bitext.jsonl", records)
            entry["file"] = f"{folder.name}/{name}.bitext.jsonl"
        files.append(entry)
    paired = sum(int(f.get("paired", 0)) for f in files)
    return {"status": "paired" if paired else "no pairs", "work_key": folder.name, "pairs": paired, "files": files}


def _write_records(path: Path, records: list[PairRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_progress(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    progress: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return progress


def _save_progress(path: Path, progress: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", action="append", dest="repos", help="default: canonical-greekLit and -latinLit")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/perseus_sections/processed"))
    parser.add_argument("--only", help="only __cts__.xml URLs containing this text (e.g. tlg0032)")
    parser.add_argument("--limit", type=int, help="stop after this many works not yet done")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    progress_path = args.output_dir.parent / "progress.json"
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        progress = _load_progress(progress_path)
        index = WorkFolderIndex(args.raw_dir)
        print(f"{len(index)} acquired works indexed", flush=True)
        urls = [url for repo in args.repos or _DEFAULT_REPOS for url in discover_perseus_cts_urls(repo)]
    except Exception:
        _log.exception("build_perseus_sections setup failed")
        raise SystemExit(1) from None
    if args.only:
        urls = [url for url in urls if args.only in url]
    todo = [
        url for url in urls if url not in progress or (args.retry_errors and progress[url].get("status") == "error")
    ][: args.limit]
    print(f"{len(urls)} works, {len(todo)} to do", flush=True)
    stamp = datetime.now(UTC).isoformat()
    for done, url in enumerate(todo, start=1):
        # Per-work boundary (CLAUDE.md "Error handling"): one bad document is
        # logged and recorded, and the run goes on to the next work.
        try:
            work = fetch_perseus_work(url, translation_langs=_TARGET_LANGS)
            entry = pair_work(work, index, args.output_dir, ingested_at=stamp)
            entry["title"] = work.title
        except Exception as exc:
            _log.exception("pairing %s failed", url)
            entry = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        progress[url] = entry
        _save_progress(progress_path, progress)
        print(
            f"[{done}/{len(todo)}] {entry['status']:9} {entry.get('pairs', '')!s:>5} {url.split('/data/')[-1]}",
            flush=True,
        )
    statuses: dict[str, int] = {}
    for entry in progress.values():
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    total = sum(int(e.get("pairs", 0)) for e in progress.values())
    print(f"done: {statuses}; {total} pairs in total")


if __name__ == "__main__":
    main(sys.argv[1:])
