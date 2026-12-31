#!/usr/bin/env python
"""Splits the Perseus passage pairs (`scripts/build_perseus_sections.py`) into
sentence pairs with the length-based aligner `ye_olde.ingest.length_align`
(spec §14). No LLM, no model.

Reads `<input-dir>/<work>/*.bitext.jsonl` and writes the same layout under
`<output-dir>`, one record per aligned group of sentences, with
`sentence_method="tei_citation+gale_church"`, the passage's citation and the
pair id `<passage pair id>.<n>`. Sentences one side leaves unmatched are
dropped, and so are pairs under `--min-chars` on either side (mostly bare
dialogue speaker labels such as "ΠΩΛ." / "Pol.", measured 2026-12-31).

Usage:
    python scripts/split_perseus_sentences.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ye_olde.common.logging import get_logger
from ye_olde.common.tokenize import tokenize
from ye_olde.ingest.length_align import align_passage

_log = get_logger(__name__)

SENTENCE_METHOD = "tei_citation+gale_church"


def split_record(record: dict[str, Any], *, min_chars: int) -> tuple[list[dict[str, Any]], int]:
    """The sentence records of one passage record, and how many short pairs were dropped."""
    beads = align_passage(
        record["source_text"], record["target_text"], record["source"]["lang_code"], record["target"]["lang_code"]
    )
    out: list[dict[str, Any]] = []
    short = 0
    for number, (source_text, target_text, cost) in enumerate(beads):
        if min(len(source_text), len(target_text)) < min_chars:
            short += 1
            continue
        out.append(
            {
                **record,
                "pair_id": f"{record['pair_id']}.{number}",
                "source_text": source_text,
                "target_text": target_text,
                "source_tokens": tokenize(source_text),
                "target_tokens": tokenize(target_text),
                "sentence_confidence": None,
                "sentence_method": SENTENCE_METHOD,
                "metadata": {**record["metadata"], "bead_cost": round(cost, 3)},
            }
        )
    return out, short


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=Path("data/perseus_sections/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/perseus_sections/sentences"))
    parser.add_argument("--min-chars", type=int, default=15)
    args = parser.parse_args(argv)
    counts: Counter[str] = Counter()
    try:
        for path in sorted(args.input_dir.glob("*/*.bitext.jsonl")):
            destination = args.output_dir / path.parent.name / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with path.open(encoding="utf-8") as lines, destination.open("w", encoding="utf-8") as out:
                for line in lines:
                    records, short = split_record(json.loads(line), min_chars=args.min_chars)
                    counts["passages"] += 1
                    counts["sentence_pairs"] += len(records)
                    counts["dropped_short"] += short
                    for record in records:
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        _log.exception("split_perseus_sentences failed")
        raise SystemExit(1) from None
    print(dict(counts))


if __name__ == "__main__":
    main(sys.argv[1:])
