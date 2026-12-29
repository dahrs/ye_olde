"""Verse-aligned Bible pairs — spec §14's data plan.

Every Bible edition numbers its verses, so two editions are aligned by
verse id alone: no LLM, no embeddings, no GPU. `data/catalog/bible_editions.yaml`
lists the public-domain eBible.org editions and which ones to pair;
`scripts/build_bible_pairs.py` downloads them and writes the pairs.

**Numbering families.** The Vulgate and Douay-Rheims, and the Septuagint
and Brenton's translation of it, number the Psalms (and verses in several
other books) differently from the Hebrew-based Protestant editions: the
Vulgate's Psalm 22 is the King James Psalm 23. Old Testament verses are
therefore only paired within one family. The New Testament is numbered
the same everywhere, so it is paired across families.

**Sanity filter.** A pair whose character-length ratio falls outside
`_MIN_LENGTH_RATIO`/`_MAX_LENGTH_RATIO` is dropped and counted, as a
guard against residual numbering differences (a verse split differently
in one edition) and empty or placeholder verses.

Output records have the same shape as `ye_olde.ingest.align`'s
(`PairRecord`), so `scripts/build_index.py` can index them; they carry no
word links (`alignment_links` is empty) and `sentence_method="verse_id"`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from ..common.logging import get_logger
from ..common.tokenize import tokenize
from .align import PairRecord
from .corpus_files import build_corpus_filename

_log = get_logger(__name__)

# eBible.org's VPL book codes for the 27 New Testament books.
NT_BOOKS = frozenset(
    "MAT MAR LUK JOH ACT ROM 1CO 2CO GAL EPH PHI COL 1TH 2TH 1TI 2TI TIT PHM HEB JAM 1PE 2PE 1JO 2JO 3JO JUD REV".split()
)

# Loose bounds on len(source) / len(target) in characters: verse
# translations vary a lot (a terse Latin verse against a paraphrase), so
# only clear outliers are dropped. Open, untuned constants.
_MIN_LENGTH_RATIO = 0.25
_MAX_LENGTH_RATIO = 4.0

_VPL_LINE_RE = re.compile(r"^(?P<book>[0-9A-Z]{3}) (?P<chapter>\d+):(?P<verse>\d+)(?P<suffix>[a-zα-ω]*) (?P<text>.*)$")
# Extra verses carry a letter suffix (`1KI 5:14a`). The Septuagint uses
# Greek letters where Brenton's translation uses Latin ones, in the same
# order with no "j": mapping by position gives matching ids for 101 of the
# Septuagint's 105 lettered verses (2026-12-28).
_GREEK_TO_LATIN_SUFFIX = str.maketrans("αβγδεζηθικλμνξοπρστυφχψω", "abcdefghiklmnopqrstuvwxy")
# KJV-style italics brackets ("[is]"), pilcrows and similar editorial marks.
_EDITORIAL_MARKS_RE = re.compile(r"[\[\]¶]")
_WHITESPACE_RE = re.compile(r"\s+")

SOURCE_URL = "https://ebible.org/Scriptures/{edition_id}_vpl.zip"


class BibleEdition(BaseModel):
    lang: str
    year: int
    title: str
    translator: str
    versification: Literal["hebrew", "vulgate", "lxx"]


class BibleCatalog(BaseModel):
    editions: dict[str, BibleEdition]
    pairs: dict[str, list[str]]


@dataclass
class PairingStats:
    """What `pair_editions` kept and why it dropped the rest."""

    paired: int = 0
    missing_in_target: int = 0
    other_family_old_testament: int = 0
    length_ratio_outliers: int = 0
    empty: int = 0
    outlier_books: dict[str, int] = field(default_factory=dict)


def load_catalog(path: str | Path) -> BibleCatalog:
    """Loads and validates the editions catalogue, and checks every edition
    named in `pairs` is defined."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    catalog = BibleCatalog.model_validate(raw)
    for source_id, target_ids in catalog.pairs.items():
        for edition_id in [source_id, *target_ids]:
            if edition_id not in catalog.editions:
                raise ValueError(f"pairs names edition {edition_id!r}, which isn't defined under editions")
    return catalog


def clean_verse(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", _EDITORIAL_MARKS_RE.sub("", text)).strip()


def parse_vpl(path: str | Path) -> dict[str, str]:
    """Reads an eBible.org verse-per-line file (`GEN 1:1 In principio...`)
    into `{"GEN 1:1": "In principio..."}`, cleaning editorial marks. Raises
    `ValueError` on a line that isn't in VPL format."""
    verses: dict[str, str] = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        match = _VPL_LINE_RE.match(line)
        if match is None:
            raise ValueError(f"{path}:{line_number} is not a verse-per-line entry: {line[:80]!r}")
        suffix = match["suffix"].translate(_GREEK_TO_LATIN_SUFFIX)
        verse_id = f"{match['book']} {match['chapter']}:{match['verse']}{suffix}"
        verses[verse_id] = clean_verse(match["text"])
    return verses


def _book(verse_id: str) -> str:
    return verse_id.split(" ", 1)[0]


def pair_editions(
    source_id: str,
    source_verses: dict[str, str],
    target_id: str,
    target_verses: dict[str, str],
    catalog: BibleCatalog,
    *,
    ingested_at: str | None = None,
) -> tuple[list[PairRecord], PairingStats]:
    """Pairs two editions verse by verse, in the source edition's order.
    See the module docstring for the numbering-family and length rules."""
    source, target = catalog.editions[source_id], catalog.editions[target_id]
    same_family = source.versification == target.versification
    stamp = ingested_at or datetime.now(UTC).isoformat()
    stats = PairingStats()
    records: list[PairRecord] = []
    for verse_id, source_text in source_verses.items():
        target_text = target_verses.get(verse_id)
        if target_text is None:
            stats.missing_in_target += 1
            continue
        book = _book(verse_id)
        if book not in NT_BOOKS and not same_family:
            stats.other_family_old_testament += 1
            continue
        if not source_text or not target_text:
            stats.empty += 1
            continue
        ratio = len(source_text) / len(target_text)
        if not _MIN_LENGTH_RATIO <= ratio <= _MAX_LENGTH_RATIO:
            stats.length_ratio_outliers += 1
            stats.outlier_books[book] = stats.outlier_books.get(book, 0) + 1
            continue
        chapter_verse = verse_id.split(" ", 1)[1].replace(":", "_")
        records.append(
            {
                "pair_id": f"bible_{source_id}x{target_id}_{book}_{chapter_verse}",
                "source": {
                    "lang_code": source.lang,
                    "year": source.year,
                    "work": source.title,
                    "author": source.translator,
                },
                "target": {
                    "lang_code": target.lang,
                    "year": target.year,
                    "work": target.title,
                    "author": target.translator,
                },
                "source_text": source_text,
                "target_text": target_text,
                "source_tokens": tokenize(source_text),
                "target_tokens": tokenize(target_text),
                "citation": verse_id,
                "sentence_confidence": 1.0,
                "alignment_links": [],
                "sentence_method": "verse_id",
                "metadata": {
                    "license": "public domain",
                    "source_urls": [
                        SOURCE_URL.format(edition_id=source_id),
                        SOURCE_URL.format(edition_id=target_id),
                    ],
                    "ingested_at": stamp,
                },
            }
        )
    stats.paired = len(records)
    if stats.length_ratio_outliers:
        _log.info(
            "%s -> %s: dropped %d length-ratio outliers (by book: %s)",
            source_id,
            target_id,
            stats.length_ratio_outliers,
            stats.outlier_books,
        )
    return records, stats


def work_folder_name(edition: BibleEdition) -> str:
    """`<lang>-<year>-<title>-<translator>-eBible_org`, built by
    `corpus_files.build_corpus_filename` so it follows the same naming as
    the rest of `data/processed/` (BC years as `BC200`)."""
    return build_corpus_filename(
        lang_code=edition.lang,
        year=edition.year,
        title=edition.title,
        author=edition.translator,
        source="eBible.org",
        ext="",
    )


def bitext_filename(source: BibleEdition, target: BibleEdition) -> str:
    """Same pattern as `corpus_files.pair_slug` (`grc--200_eng-1851`)."""
    return f"{source.lang}-{source.year}_{target.lang}-{target.year}.bitext.jsonl"
