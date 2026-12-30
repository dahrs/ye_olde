#!/usr/bin/env python
"""Scores `eval/translate_test_set.py` output files with chrF++ and BLEU (spec §14).

For each file: chrF++ and BLEU against the primary reference (the translation
dated the requested target year), and against every reference translation of
the same sentence in the target language (several English editions, for the
Bible). A `reference:<year>` system's own edition is left out of its
references. Rows with an error are counted, not scored. Sentence-level chrF++
is listed for the worst items, for a human spot check.

Usage:
    python eval/score_translations.py eval/outputs/translations/*.jsonl \\
        --report eval/reports/translations/pipeline_baseline.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_metrics import corpus_bleu, corpus_chrf_pp  # noqa: E402
from ye_olde.common.logging import get_logger  # noqa: E402

_log = get_logger(__name__)

_WORST_SHOWN = 5


def _other_references(row: dict[str, Any]) -> list[str]:
    system = str(row["system"])
    own_year = system.split(":", 1)[1] if system.startswith("reference:") else None
    return [text for year, text in row["references_by_year"].items() if year != own_year]


def _direction(rows: list[dict[str, Any]]) -> str:
    def span(field: str) -> str:
        values = sorted({int(row[field]) for row in rows})
        return str(values[0]) if len(values) == 1 else f"{values[0]}..{values[-1]}"

    return f"{rows[0]['source_lang']} {span('source_year')} → {rows[0]['target_lang']} {span('target_year')}"


def score_file(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = [row for row in rows if row.get("hypothesis")]
    if not ok:
        raise ValueError(f"{path} has no scored rows")
    first = ok[0]
    hypotheses = [row["hypothesis"] for row in ok]
    primary = [[row["primary_reference"]] for row in ok]
    if first["system"].startswith("reference:") and first["system"].split(":", 1)[1] == str(first["target_year"]):
        raise ValueError(f"{path}: a reference system can't be scored against its own edition")
    every = [_other_references(row) for row in ok]
    sentence_chrf = sorted(
        ((corpus_chrf_pp([row["hypothesis"]], [[row["primary_reference"]]]), row) for row in ok),
        key=lambda pair: pair[0],
    )
    return {
        "file": str(path),
        "system": first["system"],
        "direction": _direction(ok),
        "items": len(rows),
        "scored": len(ok),
        "errors": len(rows) - len(ok),
        "chrf_primary": corpus_chrf_pp(hypotheses, primary),
        "bleu_primary": corpus_bleu(hypotheses, primary),
        "chrf_all": corpus_chrf_pp(hypotheses, every),
        "bleu_all": corpus_bleu(hypotheses, every),
        "mean_references": sum(len(refs) for refs in every) / len(every),
        "mean_seconds": sum(float(row.get("seconds") or 0) for row in ok) / len(ok),
        "worst": [(score, row) for score, row in sentence_chrf[:_WORST_SHOWN]],
    }


def format_report(scores: list[dict[str, Any]]) -> str:
    lines = [
        "| system | direction | scored | errors | chrF++ (primary) | BLEU (primary) | chrF++ (all refs) | BLEU (all refs) "
        "| refs/sentence | s/sentence |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        lines.append(
            f"| {s['system']} | {s['direction']} | {s['scored']} | {s['errors']} | {s['chrf_primary']:.1f} "
            f"| {s['bleu_primary']:.1f} | {s['chrf_all']:.1f} | {s['bleu_all']:.1f} | {s['mean_references']:.1f} "
            f"| {s['mean_seconds']:.0f} |"
        )
    for s in scores:
        lines += ["", f"### Lowest sentence chrF++: {s['system']}, {s['direction']}", ""]
        for score, row in s["worst"]:
            lines += [
                f"- **{score:.1f}** `{row['id']}` ({row['citation']})",
                f"  - source: {row['source']}",
                f"  - output: {row['hypothesis']}",
                f"  - reference: {row['primary_reference']}",
            ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outputs", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, help="also write the Markdown report here")
    args = parser.parse_args(argv)
    try:
        report = format_report([score_file(path) for path in args.outputs])
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(report, encoding="utf-8")
    except Exception:
        _log.exception("score_translations failed")
        raise SystemExit(1) from None
    print(report)


if __name__ == "__main__":
    main(sys.argv[1:])
