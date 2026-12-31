#!/usr/bin/env python
"""Exports the training data and evaluation samples for a cloud fine-tuning run
(spec §14) as one folder and zip file, to upload as a Kaggle dataset.

Reads `data/splits/{train,dev}.jsonl` (`scripts/build_splits.py`) and the
evaluation samples the current pipeline was scored on
(`eval/outputs/translations/pipeline*.jsonl`), and writes
`<output-dir>/<name>/`:

    train.jsonl, dev.jsonl   {"input": "translate lat 405 to eng 1901: ...", "target": "..."}
    eval_items/*.jsonl       the evaluation rows, plus "input"
    finetune_seq2seq.py      the training script (training/), so the dataset is self-contained
    README.txt               what this export holds

and `<output-dir>/<name>.zip`. `data/training` is a gitignored symlink to the
external drive. Test pairs are never exported: the model is scored on the
evaluation samples only.

Usage:
    python scripts/export_training_data.py --name ye-olde-train
    python scripts/export_training_data.py --name small --max-train 20000
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from ye_olde.common.logging import get_logger
from ye_olde.ingest.training_data import eval_item, training_example

_log = get_logger(__name__)

_TRAINING_SCRIPT = Path(__file__).resolve().parents[1] / "training" / "finetune_seq2seq.py"


def export_split(
    source: Path, destination: Path, *, max_chars: int, exclude_methods: set[str], limit: int | None, seed: int
) -> Counter[str]:
    """Writes `source`'s pairs as training examples; returns kept counts by method."""
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if row.get("sentence_method") in exclude_methods:
                continue
            if max(len(row["source_text"]), len(row["target_text"])) > max_chars:
                continue
            rows.append(row)
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    with destination.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(training_example(row), ensure_ascii=False) + "\n")
    return Counter(str(row.get("sentence_method")) for row in rows)


def export_eval_items(sources: list[Path], destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    total = 0
    for path in sources:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r.get("system") == "pipeline" and r.get("hypothesis")]
        if not rows:
            continue
        with (destination / path.name).open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(eval_item(row), ensure_ascii=False) + "\n")
        total += len(rows)
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="ye-olde-train")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/outputs/translations"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/training"))
    parser.add_argument("--max-chars", type=int, default=1000, help="drop pairs longer than this on either side")
    parser.add_argument(
        "--exclude-method",
        action="append",
        help="drop pairs aligned this way (default: tei_citation, the Perseus passages whose sentence-level "
        "split, tei_citation+gale_church, covers the same text)",
    )
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    folder = args.output_dir / args.name
    try:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        excluded = set(args.exclude_method if args.exclude_method is not None else ["tei_citation"])
        train = export_split(
            args.splits_dir / "train.jsonl",
            folder / "train.jsonl",
            max_chars=args.max_chars,
            exclude_methods=excluded,
            limit=args.max_train,
            seed=args.seed,
        )
        dev = export_split(
            args.splits_dir / "dev.jsonl",
            folder / "dev.jsonl",
            max_chars=args.max_chars,
            exclude_methods=excluded,
            limit=None,
            seed=args.seed,
        )
        n_eval = export_eval_items(sorted(args.eval_dir.glob("pipeline*.jsonl")), folder / "eval_items")
        shutil.copy(_TRAINING_SCRIPT, folder / _TRAINING_SCRIPT.name)
        summary = {"train": dict(train), "dev": dict(dev), "eval_items": n_eval, "max_chars": args.max_chars}
        (folder / "README.txt").write_text(
            "ye_olde training export (spec §14). Inputs: 'translate <lang> <year> to <lang> <year>: <text>'.\n"
            f"{json.dumps(summary, indent=2)}\nTrain with: python finetune_seq2seq.py --data-dir <this folder> "
            "--output-dir <somewhere writable>\n",
            encoding="utf-8",
        )
        archive = args.output_dir / f"{args.name}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    zipped.write(path, path.relative_to(folder))
    except Exception:
        _log.exception("export_training_data failed")
        raise SystemExit(1) from None
    print(json.dumps(summary, indent=2))
    print(f"wrote {folder} and {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:])
