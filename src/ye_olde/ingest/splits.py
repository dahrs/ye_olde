"""Train/dev/test split by whole work or Bible book — spec §14's evaluation plan.

`data/catalog/eval_split.yaml` holds the split; this module decides which
split a pair belongs to, and `scripts/build_splits.py` writes the split
files. A pair is never assigned on its own: Bible pairs go by book (across
every edition, since the same verse exists in up to 11 of them), every other
pair goes by its work's folder name. See the YAML's header comment for why.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, TypeAlias

import yaml
from pydantic import BaseModel, model_validator

from .align import PairRecord

Split: TypeAlias = Literal["train", "dev", "test"]
HeldOut: TypeAlias = Literal["test", "dev"]
HELD_OUT: tuple[HeldOut, HeldOut] = ("test", "dev")

_BIBLE_PAIR_PREFIX = "bible_"
_PERSEUS_NT_MARKER = "-New_Testament-"


class SplitConfig(BaseModel):
    bible_books: dict[HeldOut, list[str]]
    works: dict[HeldOut, list[str]]
    test_percent: int
    dev_percent: int
    perseus_bible_books: dict[str, str]

    @model_validator(mode="after")
    def _check_disjoint(self) -> SplitConfig:
        for name, groups in (("bible_books", self.bible_books), ("works", self.works)):
            overlap = set(groups.get("test", [])) & set(groups.get("dev", []))
            if overlap:
                raise ValueError(f"{name} listed in both test and dev: {sorted(overlap)}")
        if not 0 <= self.test_percent + self.dev_percent <= 100 or min(self.test_percent, self.dev_percent) < 0:
            raise ValueError("test_percent and dev_percent must be non-negative and sum to at most 100")
        return self


def load_split_config(path: Path) -> SplitConfig:
    return SplitConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def bible_book_split(book: str, config: SplitConfig) -> Split:
    for split in HELD_OUT:
        if book in config.bible_books.get(split, []):
            return split
    return "train"


def _hash_percentile(work_key: str) -> int:
    return int(hashlib.sha256(work_key.encode("utf-8")).hexdigest()[:8], 16) % 100


def work_split(work_key: str, config: SplitConfig) -> Split:
    """Split of a non-Bible work, by its folder name: listed works first,
    then Perseus New Testament books by the Bible book split, then the
    stable hash rule.
    """
    for split in HELD_OUT:
        if work_key in config.works.get(split, []):
            return split
    if _PERSEUS_NT_MARKER in work_key:
        title = work_key.split(_PERSEUS_NT_MARKER, 1)[0].split("-", 2)[-1]
        book = config.perseus_bible_books.get(title)
        if book is None:
            raise ValueError(f"New Testament work {work_key!r} has no entry in perseus_bible_books")
        return bible_book_split(book, config)
    percentile = _hash_percentile(work_key)
    if percentile < config.test_percent:
        return "test"
    if percentile < config.test_percent + config.dev_percent:
        return "dev"
    return "train"


def record_split(record: PairRecord, work_key: str, config: SplitConfig) -> Split:
    pair_id = str(record["pair_id"])
    if pair_id.startswith(_BIBLE_PAIR_PREFIX):
        return bible_book_split(str(record["citation"]).split(" ", 1)[0], config)
    return work_split(work_key, config)


__all__ = [
    "HELD_OUT",
    "HeldOut",
    "Split",
    "SplitConfig",
    "bible_book_split",
    "load_split_config",
    "record_split",
    "work_split",
]
