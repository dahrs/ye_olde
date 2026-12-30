#!/usr/bin/env python
"""Translates a fixed sample of the held-out test split with a candidate system
and writes one JSON line per sentence, for `eval/score_translations.py` (spec §14).

The sample is deterministic: the same `--split-file`, filters, `--sample` and
`--seed` always pick the same sentences, so every candidate (the current
pipeline now, fine-tuned models later) can be scored on identical input. A
source sentence is one item however many editions translate it; its
references are every target-language translation of it in the split, and
its primary reference is the one dated `--target-year`. Only sentences that
have a primary reference are sampled.

Runs resume: items already in `--output` are skipped, so a run stopped by a
usage limit continues where it left off. A failed item is written with its
error and no hypothesis, and is retried on the next run.

Systems:
- `pipeline`: `ye_olde.api.translate()` (retrieval + LLM, spec §2). Needs
  `SEARCH_API_URL` and a configured LLM, like any `translate()` call.
- `reference:<year>`: another human translation, the target-language edition
  dated <year>; gives the agreement between two human translations as context.

Usage:
    python eval/translate_test_set.py --source-lang lat --target-year 1901 --sample 25 \\
        --output eval/outputs/translations/pipeline_lat-405_eng-1901.jsonl
    python eval/translate_test_set.py --source-lang grc --source-year -200 --target-year 1851 --sample 15 \\
        --output eval/outputs/translations/pipeline_grc-BC200_eng-1851.jsonl
    python eval/translate_test_set.py --source-lang lat --sentence-method tei_citation --exclude-works-in data/processed --sample 15 \\
        --output eval/outputs/translations/pipeline_lat_perseus.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ye_olde.common.logging import get_logger

_log = get_logger(__name__)

Translator = Callable[["TestItem"], str]


@dataclass
class TestItem:
    item_id: str
    work_key: str
    citation: str | None
    source_lang: str
    source_year: int
    source_text: str
    target_lang: str
    target_year: int
    primary_reference: str
    references_by_year: dict[int, str] = field(default_factory=dict)


def load_items(
    split_file: Path,
    *,
    source_lang: str,
    source_year: int | None,
    target_lang: str,
    target_year: int | None,
    work_filter: str | None,
    sentence_method: str | None = None,
    exclude_works: frozenset[str] = frozenset(),
) -> list[TestItem]:
    """One item per distinct source sentence that has a `target_year`
    translation; with `target_year=None`, each sentence's latest translation
    is its primary reference (for works whose translations differ in date)."""
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    with split_file.open(encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            if record["source_lang"] != source_lang or record["target_lang"] != target_lang:
                continue
            if source_year is not None and record["source_year"] != source_year:
                continue
            if work_filter is not None and work_filter not in record["work_key"]:
                continue
            if sentence_method is not None and record["sentence_method"] != sentence_method:
                continue
            if record["work_key"] in exclude_works:
                continue
            key = (record["source_lang"], record["source_year"], record["source_text"])
            groups.setdefault(key, []).append(record)
    items = []
    for (lang, year, text), records in groups.items():
        by_year = {r["target_year"]: r["target_text"] for r in records}
        if target_year is None:
            primary = max(records, key=lambda r: r["target_year"])
        else:
            primary = next((r for r in records if r["target_year"] == target_year), None)
        if primary is None:
            continue
        items.append(
            TestItem(
                item_id=primary["pair_id"],
                work_key=primary["work_key"],
                citation=primary["citation"],
                source_lang=lang,
                source_year=year,
                source_text=text,
                target_lang=target_lang,
                target_year=primary["target_year"],
                primary_reference=primary["target_text"],
                references_by_year=by_year,
            )
        )
    items.sort(key=lambda item: item.item_id)
    return items


def sample_items(items: list[TestItem], sample: int | None, seed: int) -> list[TestItem]:
    if sample is None or sample >= len(items):
        return items
    return sorted(random.Random(seed).sample(items, sample), key=lambda item: item.item_id)


def _pipeline_translator(item: TestItem) -> str:
    from ye_olde import api

    return api.translate(
        item.source_text, item.source_lang, item.source_year, item.target_lang, item.target_year
    ).sentence


def _reference_translator(year: int) -> Translator:
    def translate(item: TestItem) -> str:
        if year not in item.references_by_year:
            raise KeyError(f"no {item.target_lang} {year} translation of {item.item_id}")
        return item.references_by_year[year]

    return translate


def make_translator(system: str) -> Translator:
    if system == "pipeline":
        return _pipeline_translator
    if system.startswith("reference:"):
        return _reference_translator(int(system.split(":", 1)[1]))
    raise ValueError(f"unknown system {system!r}: expected 'pipeline' or 'reference:<year>'")


def _done_ids(output: Path, system: str) -> set[str]:
    if not output.exists():
        return set()
    done = set()
    for line in output.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["system"] != system:
            raise ValueError(f"{output} holds output of system {row['system']!r}, not {system!r}")
        if row.get("hypothesis") is not None:
            done.add(row["id"])
    return done


def _drop_failed_rows(output: Path) -> None:
    """Rewrites `output` without its failed rows, which this run retries."""
    if not output.exists():
        return
    rows = [line for line in output.read_text(encoding="utf-8").splitlines() if json.loads(line).get("hypothesis")]
    output.write_text("".join(row + "\n" for row in rows), encoding="utf-8")


def run(items: list[TestItem], translator: Translator, system: str, output: Path) -> tuple[int, int]:
    """Translates every item not already in `output`; returns `(translated, failed)`.

    The per-item catch is this script's boundary (CLAUDE.md "Error handling"):
    one failed sentence is logged and recorded, and the run goes on.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(output, system)
    _drop_failed_rows(output)
    translated = failed = 0
    with output.open("a", encoding="utf-8") as out:
        for item in items:
            if item.item_id in done:
                continue
            started = time.monotonic()
            hypothesis: str | None = None
            error: str | None = None
            try:
                hypothesis = translator(item)
                translated += 1
            except Exception as exc:
                _log.exception("translating %s with %s failed", item.item_id, system)
                error = f"{type(exc).__name__}: {exc}"
                failed += 1
            row = {
                "id": item.item_id,
                "system": system,
                "work_key": item.work_key,
                "citation": item.citation,
                "source_lang": item.source_lang,
                "source_year": item.source_year,
                "target_lang": item.target_lang,
                "target_year": item.target_year,
                "source": item.source_text,
                "hypothesis": hypothesis,
                "primary_reference": item.primary_reference,
                "references_by_year": {str(y): t for y, t in sorted(item.references_by_year.items())},
                "seconds": round(time.monotonic() - started, 1),
                "error": error,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{item.item_id}: {'ERROR ' + error if error else hypothesis}", flush=True)
    return translated, failed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/test.jsonl"))
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--source-year", type=int, help="only this source edition (e.g. -200 for the Septuagint)")
    parser.add_argument("--target-lang", default="eng")
    parser.add_argument("--target-year", type=int, help="default: each sentence's latest translation")
    parser.add_argument("--work-filter", help="only works whose folder name contains this text")
    parser.add_argument("--sentence-method", help="only pairs aligned this way (verse_id, tei_citation, ...)")
    parser.add_argument(
        "--exclude-works-in",
        type=Path,
        help="skip works with a folder here (e.g. data/processed, whose works are in the Search API index)",
    )
    parser.add_argument("--sample", type=int, help="number of sentences (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--system", default="pipeline")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        items = load_items(
            args.split_file,
            source_lang=args.source_lang,
            source_year=args.source_year,
            target_lang=args.target_lang,
            target_year=args.target_year,
            work_filter=args.work_filter,
            sentence_method=args.sentence_method,
            exclude_works=frozenset(p.name for p in args.exclude_works_in.iterdir())
            if args.exclude_works_in
            else frozenset(),
        )
        chosen = sample_items(items, args.sample, args.seed)
        print(f"{len(chosen)} of {len(items)} candidate sentences", flush=True)
        translated, failed = run(chosen, make_translator(args.system), args.system, args.output)
    except Exception:
        _log.exception("translate_test_set failed")
        raise SystemExit(1) from None
    print(f"translated {translated}, failed {failed}, output {args.output}")
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
