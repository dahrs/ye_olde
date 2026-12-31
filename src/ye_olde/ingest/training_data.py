"""Training examples for the translation model — spec §14.

One model covers every language pair and period, so each input names both
ends: `translate lat 405 to eng 1901: <source text>`. Plain words and
numbers, not new special tokens, so a pretrained tokenizer (mT5's
SentencePiece, ByT5's bytes) needs no new vocabulary. `translate()` must
build its model input with the same `model_input` once a trained model is
plugged in (§14 step 5).
"""

from __future__ import annotations

from typing import Any, TypeAlias

SplitRow: TypeAlias = dict[str, Any]


def model_input(text: str, source_lang: str, source_year: int, target_lang: str, target_year: int) -> str:
    return f"translate {source_lang} {source_year} to {target_lang} {target_year}: {text}"


def training_example(row: SplitRow) -> dict[str, str]:
    """`{"input", "target"}` from a `scripts/build_splits.py` row."""
    return {
        "input": model_input(
            row["source_text"], row["source_lang"], row["source_year"], row["target_lang"], row["target_year"]
        ),
        "target": row["target_text"],
    }


def eval_item(row: SplitRow) -> SplitRow:
    """An `eval/translate_test_set.py` output row with its model input added."""
    return {
        **row,
        "input": model_input(
            row["source"], row["source_lang"], row["source_year"], row["target_lang"], row["target_year"]
        ),
    }


__all__ = ["eval_item", "model_input", "training_example"]
