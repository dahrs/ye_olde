"""Perseus passages paired by TEI citation number — spec §14's data plan.

A Perseus original and its English translation number their text the same
way (book, chapter, section), so passages sharing a citation are
translations of each other: no LLM, no embeddings. `structured_sources`
fetches the TEI documents and keys their text by citation
(`tei_citation_sections`); this module chooses the citation depth to pair
at and builds the records. `scripts/build_perseus_sections.py` runs it over
the PerseusDL repositories.

**Choosing the depth.** The two sides don't always cite to the same depth
(an original cut into sections, a translation only into chapters). Each
side's text is merged up to a candidate depth and the share of all text,
both sides, that falls in a citation found on both sides is measured. The
deepest depth covering at least `_MIN_COVERAGE` is used; if none does, the
best-covered depth if it reaches `_MIN_USABLE_COVERAGE`; otherwise the
work isn't paired.

**Output.** Records have the `align` format (`PairRecord`) with
`sentence_method="tei_citation"` and no word links. A record is a passage,
not a sentence: passages longer than `MAX_PASSAGE_CHARS` on either side are
dropped (too long to train a sequence model on), and splitting passages
into sentences is a later, separate step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..common.logging import get_logger
from ..common.tokenize import tokenize
from .align import PairRecord
from .corpus_files import CorpusFile, authors_plausibly_match, normalize_for_matching, oldest_parseable_file
from .pair_filters import length_ratio_ok
from .structured_sources import Citation

_log = get_logger(__name__)

_MIN_COVERAGE = 0.9
_MIN_USABLE_COVERAGE = 0.5
MAX_PASSAGE_CHARS = 3000
LICENSE = "CC BY-SA 4.0"


@dataclass
class SectionPairingStats:
    """How a pair of documents was paired, and what was dropped."""

    depth: int | None = None
    coverage: float = 0.0
    paired: int = 0
    unmatched_source: int = 0
    unmatched_target: int = 0
    too_long: int = 0
    length_ratio_outliers: int = 0
    coverage_by_depth: dict[int, float] = field(default_factory=dict)


def merge_to_depth(sections: dict[Citation, str], depth: int) -> dict[Citation, str]:
    """Joins every section's text into its ancestor at `depth` (a shallower
    section keeps its own key), preserving document order."""
    merged: dict[Citation, list[str]] = {}
    for key, text in sections.items():
        merged.setdefault(key[:depth], []).append(text)
    return {key: " ".join(texts) for key, texts in merged.items()}


def _coverage(source: dict[Citation, str], target: dict[Citation, str]) -> float:
    total = sum(map(len, source.values())) + sum(map(len, target.values()))
    if total == 0:
        return 0.0
    shared = source.keys() & target.keys()
    return (sum(len(source[k]) for k in shared) + sum(len(target[k]) for k in shared)) / total


def pair_sections(
    source: dict[Citation, str], target: dict[Citation, str]
) -> tuple[list[tuple[Citation, str, str]], SectionPairingStats]:
    """`(citation, source_text, target_text)` for every passage both sides
    cite, at the depth the module docstring describes, in source order."""
    stats = SectionPairingStats()
    max_depth = max((len(key) for key in [*source, *target]), default=0)
    merged: dict[int, tuple[dict[Citation, str], dict[Citation, str]]] = {}
    for depth in range(1, max_depth + 1):
        merged[depth] = (merge_to_depth(source, depth), merge_to_depth(target, depth))
        stats.coverage_by_depth[depth] = round(_coverage(*merged[depth]), 4)
    covering = [d for d, c in stats.coverage_by_depth.items() if c >= _MIN_COVERAGE]
    if covering:
        depth = max(covering)
    elif stats.coverage_by_depth and max(stats.coverage_by_depth.values()) >= _MIN_USABLE_COVERAGE:
        depth = max(stats.coverage_by_depth, key=lambda d: (stats.coverage_by_depth[d], d))
    else:
        return [], stats
    stats.depth, stats.coverage = depth, stats.coverage_by_depth[depth]
    source_at, target_at = merged[depth]
    stats.unmatched_source = len(source_at.keys() - target_at.keys())
    stats.unmatched_target = len(target_at.keys() - source_at.keys())
    pairs: list[tuple[Citation, str, str]] = []
    for key, source_text in source_at.items():
        target_text = target_at.get(key)
        if target_text is None:
            continue
        if max(len(source_text), len(target_text)) > MAX_PASSAGE_CHARS:
            stats.too_long += 1
        elif not length_ratio_ok(source_text, target_text):
            stats.length_ratio_outliers += 1
        else:
            pairs.append((key, source_text, target_text))
    stats.paired = len(pairs)
    return pairs, stats


@dataclass(frozen=True)
class Side:
    """One side of a pair: what `PairRecord`'s `source`/`target` field holds,
    plus the document's CTS URN and URL for the id and provenance."""

    lang: str
    year: int
    work: str
    author: str
    urn: str
    url: str


def build_records(
    pairs: list[tuple[Citation, str, str]], source: Side, target: Side, *, ingested_at: str | None = None
) -> list[PairRecord]:
    stamp = ingested_at or datetime.now(UTC).isoformat()
    source_version, target_version = source.urn.rsplit(".", 1)[-1], target.urn.rsplit(".", 1)[-1]
    work_id = source.urn.split(":")[-1].rsplit(".", 1)[0]
    records: list[PairRecord] = []
    for citation, source_text, target_text in pairs:
        cited = ".".join(citation)
        records.append(
            {
                "pair_id": f"perseus_{work_id}_{source_version}x{target_version}_{cited}",
                "source": {"lang_code": source.lang, "year": source.year, "work": source.work, "author": source.author},
                "target": {"lang_code": target.lang, "year": target.year, "work": target.work, "author": target.author},
                "source_text": source_text,
                "target_text": target_text,
                "source_tokens": tokenize(source_text),
                "target_tokens": tokenize(target_text),
                "citation": cited,
                "sentence_confidence": 1.0,
                "alignment_links": [],
                "sentence_method": "tei_citation",
                "metadata": {"license": LICENSE, "source_urls": [source.url, target.url], "ingested_at": stamp},
            }
        )
    return records


class WorkFolderIndex:
    """`data/raw/` work folders indexed by their original's title and author,
    built once: gives an already-acquired work's folder name (its split key,
    see `ingest.splits`) and its original's composition year, so the section
    path needs no LLM to date a work.
    """

    def __init__(self, raw_dir: Path) -> None:
        self._anchors: list[tuple[Path, CorpusFile]] = []
        if raw_dir.is_dir():
            for folder in sorted(raw_dir.iterdir()):
                anchor = oldest_parseable_file(folder) if folder.is_dir() else None
                if anchor is not None:
                    self._anchors.append((folder, anchor))

    def __len__(self) -> int:
        return len(self._anchors)

    def find(self, lang: str, title: str, original_author: str) -> tuple[Path, CorpusFile] | None:
        """Same matching rule as `corpus_files.find_matching_work_folder`,
        plus the language: title and plausibly the same author."""
        normalized = normalize_for_matching(title)
        for folder, anchor in self._anchors:
            if (
                anchor.lang_code == lang
                and normalize_for_matching(anchor.work_label) == normalized
                and authors_plausibly_match(anchor.author, original_author)
            ):
                return folder, anchor
        return None


__all__ = [
    "LICENSE",
    "MAX_PASSAGE_CHARS",
    "SectionPairingStats",
    "Side",
    "WorkFolderIndex",
    "build_records",
    "merge_to_depth",
    "pair_sections",
]
