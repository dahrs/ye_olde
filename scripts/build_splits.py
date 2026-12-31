#!/usr/bin/env python
"""Writes the train/dev/test split files for training and scoring translation
models (spec §14) from every aligned bitext under the input directories.

Each input directory holds one folder per work (`<work>/*.bitext.jsonl`, the
`scripts/align_corpus.py` record format). The split is decided by
`ye_olde.ingest.splits` from `data/catalog/eval_split.yaml`: by Bible book for
Bible pairs, by work folder for everything else. Output is
`<output-dir>/{train,dev,test}.jsonl`, one slim record per pair (no tokens or
word links), plus `<output-dir>/summary.json` with counts per split and
language pair.

`data/splits` is a symlink to the external drive (the train file is ~150MB).

Usage:
    python scripts/build_splits.py
    python scripts/build_splits.py --input-dir data/processed --input-dir data/bible/processed
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ye_olde.common.logging import get_logger
from ye_olde.ingest.splits import Split, SplitConfig, load_split_config, record_split

_log = get_logger(__name__)

_DEFAULT_INPUT_DIRS = [
    Path("data/processed"),
    Path("data/bible/processed"),
    Path("data/perseus_sections/processed"),
    Path("data/perseus_sections/sentences"),
]
_SPLITS: tuple[Split, ...] = ("train", "dev", "test")


def slim_record(record: dict[str, Any], work_key: str, split: Split) -> dict[str, Any]:
    return {
        "pair_id": record["pair_id"],
        "split": split,
        "work_key": work_key,
        "source_lang": record["source"]["lang_code"],
        "source_year": record["source"]["year"],
        "target_lang": record["target"]["lang_code"],
        "target_year": record["target"]["year"],
        "source_text": record["source_text"],
        "target_text": record["target_text"],
        "citation": record.get("citation"),
        "sentence_method": record.get("sentence_method"),
    }


def build_splits(input_dirs: list[Path], output_dir: Path, config: SplitConfig) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[tuple[str, str]] = Counter()
    works: dict[Split, set[str]] = {split: set() for split in _SPLITS}
    handles = {split: (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") for split in _SPLITS}
    try:
        for input_dir in input_dirs:
            if not input_dir.is_dir():
                _log.info("skipping missing input directory %s", input_dir)
                continue
            for bitext in sorted(input_dir.glob("*/*.bitext.jsonl")):
                work_key = bitext.parent.name
                with bitext.open(encoding="utf-8") as lines:
                    for line in lines:
                        record = json.loads(line)
                        split = record_split(record, work_key, config)
                        handles[split].write(json.dumps(slim_record(record, work_key, split), ensure_ascii=False))
                        handles[split].write("\n")
                        pair = f"{record['source']['lang_code']}_{record['target']['lang_code']}"
                        counts[(split, pair)] += 1
                        works[split].add(work_key)
    finally:
        for handle in handles.values():
            handle.close()
    summary: dict[str, Any] = {
        split: {
            "pairs": sum(n for (s, _), n in counts.items() if s == split),
            "by_language_pair": {p: n for (s, p), n in sorted(counts.items()) if s == split},
            "works": sorted(works[split]),
        }
        for split in _SPLITS
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("data/catalog/eval_split.yaml"))
    parser.add_argument("--input-dir", type=Path, action="append", dest="input_dirs")
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args(argv)
    try:
        summary = build_splits(args.input_dirs or _DEFAULT_INPUT_DIRS, args.output_dir, load_split_config(args.config))
    except Exception:
        _log.exception("build_splits failed")
        raise SystemExit(1) from None
    for split in _SPLITS:
        print(f"{split}: {summary[split]['pairs']} pairs, {len(summary[split]['works'])} works")
        for pair, n in summary[split]["by_language_pair"].items():
            print(f"  {pair}: {n}")


if __name__ == "__main__":
    main(sys.argv[1:])
