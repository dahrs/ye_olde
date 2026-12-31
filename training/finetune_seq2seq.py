#!/usr/bin/env python
"""Fine-tunes a pretrained seq2seq model (mT5, ByT5, ...) on ye_olde's exported
training data and translates the evaluation samples (spec §14).

Standalone on purpose: it runs on a rented or free cloud GPU (Kaggle, RunPod)
with only `torch` and `transformers`, and doesn't import the `ye_olde`
package. Its input is the folder `scripts/export_training_data.py` writes:

    train.jsonl, dev.jsonl     {"input": "translate lat 405 to eng 1901: ...", "target": "..."}
    eval_items/*.jsonl         rows of eval/translate_test_set.py's format, plus "input"

Its output, in `--output-dir`:

    checkpoint/                the latest model + optimizer state (for --resume-from)
    model/                     the final model and tokenizer
    predictions/*.jsonl        eval_items with this model's "hypothesis", "system"
                               and "seconds"; score them on the Pi with
                               eval/score_translations.py
    log.jsonl                  training loss, dev loss, learning rate, time

Training stops at the end of `--epochs`, after `--max-steps`, or when
`--max-hours` is reached (Kaggle sessions end at 12 hours), saving a
checkpoint either way; `--resume-from <checkpoint dir>` continues it.

T5-family models overflow in fp16, and Kaggle's T4s have no bf16, so the
default is fp32; pass `--bf16` on an A100/H100.

Usage (Kaggle):
    python finetune_seq2seq.py --data-dir /kaggle/input/ye-olde-train --output-dir /kaggle/working/run \\
        --model google/mt5-base --max-hours 11
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def batches(rows: list[dict[str, Any]], batch_size: int, *, shuffle: bool, seed: int) -> Iterator[list[dict[str, Any]]]:
    """Batches of similar input length (less padding), in random batch order when `shuffle`."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input"]))
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.Random(seed).shuffle(chunks)
    for chunk in chunks:
        yield [rows[i] for i in chunk]


def encode(
    tokenizer: Any, batch: list[dict[str, Any]], args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    enc = tokenizer(
        [r["input"] for r in batch],
        max_length=args.max_source_tokens,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    labels = tokenizer(
        text_target=[r["target"] for r in batch],
        max_length=args.max_target_tokens,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "labels": labels.to(device),
    }


def dev_loss(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], args: argparse.Namespace, device: torch.device
) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
        for batch in batches(rows, args.batch_size, shuffle=False, seed=0):
            loss = model(**encode(tokenizer, batch, args, device)).loss.mean()
            total += float(loss) * len(batch)
            count += len(batch)
    model.train()
    return total / max(count, 1)


def save_checkpoint(
    model: Any, tokenizer: Any, optimizer: Any, scheduler: Any, state: dict[str, Any], path: Path
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(
        {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": state},
        path / "trainer_state.pt",
    )


def translate_items(
    model: Any, tokenizer: Any, data_dir: Path, output_dir: Path, args: argparse.Namespace, device: torch.device
) -> None:
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.eval()
    system = args.system_name or f"{args.model.rsplit('/', 1)[-1]}-finetuned"
    (output_dir / "predictions").mkdir(parents=True, exist_ok=True)
    for path in sorted((data_dir / "eval_items").glob("*.jsonl")):
        rows = read_jsonl(path)
        out_rows = []
        for start in range(0, len(rows), args.eval_batch_size):
            chunk = rows[start : start + args.eval_batch_size]
            started = time.monotonic()
            enc = tokenizer(
                [r["input"] for r in chunk],
                max_length=args.max_source_tokens,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                generated = unwrapped.generate(**enc, num_beams=args.num_beams, max_new_tokens=args.max_target_tokens)
            texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
            seconds = (time.monotonic() - started) / len(chunk)
            for row, text in zip(chunk, texts, strict=True):
                out_rows.append(
                    {
                        **{k: v for k, v in row.items() if k != "input"},
                        "system": system,
                        "hypothesis": text.strip(),
                        "seconds": round(seconds, 2),
                        "error": None,
                    }
                )
        name = path.name.replace("pipeline", system, 1) if "pipeline" in path.name else f"{system}_{path.name}"
        with (output_dir / "predictions" / name).open("w", encoding="utf-8") as out:
            for row in out_rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"predictions: {name} ({len(out_rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="google/mt5-base")
    parser.add_argument("--resume-from", type=Path, help="a checkpoint/ directory written by an earlier run")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-hours", type=float, default=11.0)
    parser.add_argument("--max-train", type=int, help="use only this many training pairs (random, seeded)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-source-tokens", type=int, default=256)
    parser.add_argument("--max-target-tokens", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=2000, help="optimizer steps between dev-loss checks")
    parser.add_argument("--dev-size", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--system-name", help="label for predictions (default: <model>-finetuned)")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-training", action="store_true", help="only translate the eval items")
    args = parser.parse_args()

    started = time.monotonic()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.resume_from is not None:
        # The base model's name labels the predictions, so it travels with the checkpoint.
        args.model = torch.load(args.resume_from / "trainer_state.pt", map_location="cpu")["state"]["base_model"]
    source = args.resume_from or args.model
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSeq2SeqLM.from_pretrained(source).to(device)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    print(f"device {device} x{max(torch.cuda.device_count(), 1)}, model {source}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_training:
        train = read_jsonl(args.data_dir / "train.jsonl")
        if args.max_train is not None and args.max_train < len(train):
            train = random.Random(args.seed).sample(train, args.max_train)
        dev = read_jsonl(args.data_dir / "dev.jsonl")
        dev = random.Random(args.seed).sample(dev, min(args.dev_size, len(dev)))
        steps_per_epoch = math.ceil(len(train) / args.batch_size / args.grad_accum)
        total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scheduler = get_linear_schedule_with_warmup(optimizer, min(args.warmup_steps, total_steps // 10), total_steps)
        state: dict[str, Any] = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "base_model": args.model}
        if args.resume_from is not None:
            saved = torch.load(args.resume_from / "trainer_state.pt", map_location=device)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            state = saved["state"]
        print(f"{len(train)} train pairs, {total_steps} optimizer steps, resuming at step {state['step']}", flush=True)
        log = (args.output_dir / "log.jsonl").open("a", encoding="utf-8")
        model.train()
        running, stop = 0.0, False
        while not stop:
            for batch_number, batch in enumerate(
                batches(train, args.batch_size, shuffle=True, seed=args.seed + state["epoch"])
            ):
                if batch_number < state["batch_in_epoch"]:
                    continue
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                    loss = model(**encode(tokenizer, batch, args, device)).loss.mean() / args.grad_accum
                loss.backward()
                running += float(loss)
                state["batch_in_epoch"] = batch_number + 1
                if state["batch_in_epoch"] % args.grad_accum:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                state["step"] += 1
                hours = (time.monotonic() - started) / 3600
                entry: dict[str, Any] = {
                    "step": state["step"],
                    "loss": round(running, 4),
                    "lr": scheduler.get_last_lr()[0],
                    "hours": round(hours, 3),
                }
                running = 0.0
                if state["step"] % args.eval_every == 0:
                    entry["dev_loss"] = round(dev_loss(model, tokenizer, dev, args, device), 4)
                if state["step"] % 50 == 0 or "dev_loss" in entry:
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    print(json.dumps(entry), flush=True)
                if state["step"] % args.save_every == 0:
                    save_checkpoint(model, tokenizer, optimizer, scheduler, state, args.output_dir / "checkpoint")
                if state["step"] >= total_steps or hours >= args.max_hours:
                    stop = True
                    break
            else:
                state["epoch"] += 1
                state["batch_in_epoch"] = 0
        final = {
            "step": state["step"],
            "dev_loss": round(dev_loss(model, tokenizer, dev, args, device), 4),
            "final": True,
        }
        log.write(json.dumps(final) + "\n")
        log.close()
        print(json.dumps(final), flush=True)
        save_checkpoint(model, tokenizer, optimizer, scheduler, state, args.output_dir / "checkpoint")
        unwrapped = model.module if hasattr(model, "module") else model
        unwrapped.save_pretrained(args.output_dir / "model")
        tokenizer.save_pretrained(args.output_dir / "model")
    translate_items(model, tokenizer, args.data_dir, args.output_dir, args, device)
    print(f"done in {(time.monotonic() - started) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
