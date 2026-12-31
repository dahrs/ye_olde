#!/usr/bin/env python
"""Compares settings of the length-based sentence aligner
(`ye_olde.ingest.length_align`) on Perseus passages, by asking the configured
LLM whether each resulting sentence pair is a real translation
(`alignment_methods.llm_score`, calibrated 0-1, shared prompt).

For a seeded sample of passages that have at least two sentences on each
side, every variant aligns the passage and one of its pairs is drawn at
random (the same draw position for every variant) and scored. A pair
produced identically by two variants is scored once. Scores are cached in
`--cache`, so a stopped run resumes.

Reported per variant: mean score, the share of pairs judged faithful (>= 0.9)
and wrong (< 0.6), pairs per passage, and the mean score of the costliest
fifth of pairs (does a high bead cost flag bad pairs?).

Usage:
    python eval/sentence_align_eval.py --sample 60
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_methods import llm_score  # noqa: E402
from ye_olde.common.logging import get_logger  # noqa: E402
from ye_olde.ingest.length_align import (  # noqa: E402
    DEFAULT_BEAD_PRIORS,
    WIDE_BEAD_PRIORS,
    align_passage,
    split_sentences,
)

_log = get_logger(__name__)

VARIANTS: dict[str, dict[str, Any]] = {
    "A_default": {},
    "B_greek_raised_dot_wide_beads": {
        "source_terminals_by_lang": {"grc": ".;\u037e!\u00b7\u0387"},
        "bead_priors": WIDE_BEAD_PRIORS,
    },
}


def _align(record: dict[str, Any], settings: dict[str, Any]) -> list[tuple[str, str, float]]:
    lang = record["source"]["lang_code"]
    return align_passage(
        record["source_text"],
        record["target_text"],
        lang,
        record["target"]["lang_code"],
        source_terminals=settings.get("source_terminals_by_lang", {}).get(lang),
        bead_priors=settings.get("bead_priors", DEFAULT_BEAD_PRIORS),
    )


def load_passages(input_dir: Path, sample: int, seed: int) -> list[dict[str, Any]]:
    records = []
    for path in sorted(glob.glob(str(input_dir / "*" / "*.bitext.jsonl"))):
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                record = json.loads(line)
                source_lang, target_lang = record["source"]["lang_code"], record["target"]["lang_code"]
                if (
                    len(split_sentences(record["source_text"], source_lang)) >= 2
                    and len(split_sentences(record["target_text"], target_lang)) >= 2
                ):
                    records.append(record)
    return random.Random(seed).sample(records, min(sample, len(records)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=Path("data/perseus_sections/processed"))
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=Path("eval/outputs/sentence_align/judged.jsonl"))
    args = parser.parse_args(argv)
    try:
        passages = load_passages(args.input_dir, args.sample, args.seed)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        cache: dict[tuple[str, str], float | None] = {}
        if args.cache.exists():
            for line in args.cache.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                cache[(row["source"], row["target"])] = row["score"]
        draw = random.Random(args.seed + 1)
        positions = [draw.random() for _ in passages]
        results: dict[str, list[tuple[float, float]]] = {name: [] for name in VARIANTS}
        pair_counts: dict[str, int] = dict.fromkeys(VARIANTS, 0)
        with args.cache.open("a", encoding="utf-8") as out:
            for number, (record, position) in enumerate(zip(passages, positions, strict=True), start=1):
                for name, settings in VARIANTS.items():
                    beads = _align(record, settings)
                    pair_counts[name] += len(beads)
                    if not beads:
                        continue
                    source, target, cost = beads[int(position * len(beads))]
                    if (source, target) not in cache:
                        score = llm_score(source, target, record["source"]["lang_code"], record["target"]["lang_code"])
                        cache[(source, target)] = score
                        row = {"pair_id": record["pair_id"], "source": source, "target": target, "score": score}
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                    score = cache[(source, target)]
                    if score is not None:
                        results[name].append((score, cost))
                print(f"[{number}/{len(passages)}] {record['pair_id']}", flush=True)
    except Exception:
        _log.exception("sentence_align_eval failed")
        raise SystemExit(1) from None
    print("| variant | scored | mean | faithful (>=0.9) | wrong (<0.6) | pairs/passage | mean of costliest 20% |")
    print("|---|---|---|---|---|---|---|")
    for name, rows in results.items():
        if not rows:
            continue
        scores = [s for s, _ in rows]
        costliest = sorted(rows, key=lambda r: -r[1])[: max(1, len(rows) // 5)]
        print(
            f"| {name} | {len(rows)} | {sum(scores) / len(scores):.3f} | {sum(s >= 0.9 for s in scores) / len(scores):.0%} "
            f"| {sum(s < 0.6 for s in scores) / len(scores):.0%} | {pair_counts[name] / len(passages):.1f} "
            f"| {sum(s for s, _ in costliest) / len(costliest):.3f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
