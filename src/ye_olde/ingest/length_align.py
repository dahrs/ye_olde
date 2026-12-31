"""Sentence alignment inside an already-aligned passage, by length — spec §14.

`perseus_sections` pairs whole passages (a median of ~400 characters), but a
translation model trains best on sentences. Inside one passage the order of
sentences is nearly always kept, so the classic Gale-Church method is enough:
dynamic programming over "beads" (1-1, 1-2, 2-1, 1-3, 3-1, 2-2 sentence groups,
plus a sentence left unmatched on one side), each scored by how well its
character lengths fit the passage's own length ratio. No LLM, no model, no
vocabulary: it works between Greek and English, where character overlap
(`sentence_align.lexical_align`) means nothing.

Gale, W. A. and Church, K. W. (1993), "A Program for Aligning Sentences in
Bilingual Corpora", Computational Linguistics 19(1). The bead priors and the
variance below are theirs; the 1-3/3-1 beads are added because Greek and
Latin periodic sentences are often split into several English ones. The
expected ratio is each passage's own (target length / source length) rather
than a global constant, so one model serves every language pair.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Gale & Church's variance of the length difference per source character.
_VARIANCE = 6.8
# Prior probability of each bead (source sentences, target sentences).
DEFAULT_BEAD_PRIORS: dict[tuple[int, int], float] = {
    (1, 1): 0.89,
    (1, 0): 0.0045,
    (0, 1): 0.0045,
    (2, 1): 0.045,
    (1, 2): 0.045,
    (2, 2): 0.011,
    (3, 1): 0.005,
    (1, 3): 0.005,
}
# Also 2-3 and 3-2, for when the source side is split more finely (Greek at
# the raised dot), taken evenly out of the 1-1 mass.
WIDE_BEAD_PRIORS: dict[tuple[int, int], float] = {**DEFAULT_BEAD_PRIORS, (1, 1): 0.886, (2, 3): 0.002, (3, 2): 0.002}
_BEAD_COSTS = {bead: -math.log(p) for bead, p in DEFAULT_BEAD_PRIORS.items()}

# Sentence ends. Greek editions mark questions with ";" (U+037E, often typed
# as an ASCII semicolon); the ano teleia "·" is a colon, not a sentence end.
# In Latin and English ";" is a clause break.
_TERMINALS = {"grc": ".;\u037e!", "lat": ".?!", "eng": ".?!", "enm": ".?!", "ang": ".?!"}
_DEFAULT_TERMINALS = ".?!"
_CLOSERS = "\"'”’»)]"
# A period after one of these is an abbreviation, not a sentence end:
# Latin praenomina (M. Tullius, Cn. Pompeius), English titles, initials.
_ABBREVIATIONS = frozenset(
    "a c d l m n p q s t ti cn sp sex ser ap m' mr mrs dr st mt vol cf viz ch bk ed fr no i.e e.g".split()
)


def split_sentences(text: str, lang: str, *, terminals: str | None = None) -> list[str]:
    """Splits on sentence-final punctuation followed by whitespace, for `lang`'s
    conventions (see `_TERMINALS`, or `terminals` to override them), not after
    a known abbreviation or an initial."""
    terminals = terminals or _TERMINALS.get(lang, _DEFAULT_TERMINALS)
    pattern = re.compile(rf"(?<=[{re.escape(terminals)}])[{re.escape(_CLOSERS)}]*\s+")
    sentences: list[str] = []
    start = 0
    for match in pattern.finditer(text):
        candidate = text[start : match.start()].rstrip(_CLOSERS)
        last_word = candidate.rsplit(None, 1)[-1] if candidate.split() else ""
        if candidate.endswith(".") and last_word[:-1].lower() in _ABBREVIATIONS:
            continue
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


def _match_cost(source_length: int, target_length: int, ratio: float) -> float:
    """−log P(length difference | a real match), Gale & Church's two-tailed normal."""
    if source_length == 0 and target_length == 0:
        return 0.0
    mean = (source_length + target_length / ratio) / 2
    delta = (target_length - source_length * ratio) / math.sqrt(max(mean, 1.0) * _VARIANCE)
    probability = math.erfc(abs(delta) / math.sqrt(2))
    return -math.log(max(probability, 1e-300))


@dataclass(frozen=True)
class Bead:
    """Consecutive source sentences `source[i:j]` aligned to `target[k:l]`."""

    source_start: int
    source_end: int
    target_start: int
    target_end: int
    cost: float


def gale_church_align(
    source: list[str], target: list[str], *, bead_priors: dict[tuple[int, int], float] | None = None
) -> list[Bead]:
    """The minimum-cost bead sequence covering every sentence of both sides,
    in order. `bead_priors` overrides `DEFAULT_BEAD_PRIORS`; it must keep 1-0 and
    0-1 beads so that a path always exists."""
    bead_costs = _BEAD_COSTS if bead_priors is None else {b: -math.log(p) for b, p in bead_priors.items()}
    n, m = len(source), len(target)
    if n == 0 or m == 0:
        return []
    ratio = sum(map(len, target)) / max(sum(map(len, source)), 1)
    source_prefix = [0]
    for sentence in source:
        source_prefix.append(source_prefix[-1] + len(sentence))
    target_prefix = [0]
    for sentence in target:
        target_prefix.append(target_prefix[-1] + len(sentence))

    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if cost[i][j] == inf:
                continue
            for (di, dj), bead_cost in bead_costs.items():
                ni, nj = i + di, j + dj
                if ni > n or nj > m:
                    continue
                length_cost = _match_cost(
                    source_prefix[ni] - source_prefix[i], target_prefix[nj] - target_prefix[j], ratio
                )
                total = cost[i][j] + bead_cost + length_cost
                if total < cost[ni][nj]:
                    cost[ni][nj] = total
                    back[ni][nj] = (di, dj)
    beads: list[Bead] = []
    i, j = n, m
    while (i, j) != (0, 0):
        step = back[i][j]
        if step is None:
            raise ValueError("no alignment path found")  # unreachable: 1-0 and 0-1 beads always connect
        di, dj = step
        previous = cost[i - di][j - dj]
        beads.append(Bead(i - di, i, j - dj, j, cost[i][j] - previous))
        i, j = i - di, j - dj
    beads.reverse()
    return beads


def align_passage(
    source_text: str,
    target_text: str,
    source_lang: str,
    target_lang: str,
    *,
    source_terminals: str | None = None,
    bead_priors: dict[tuple[int, int], float] | None = None,
) -> list[tuple[str, str, float]]:
    """`(source_sentences, target_sentences, bead_cost)` for every bead that
    has text on both sides; sentences left unmatched (1-0, 0-1) are dropped.
    A passage that is one sentence on either side comes back whole."""
    source = split_sentences(source_text, source_lang, terminals=source_terminals)
    target = split_sentences(target_text, target_lang)
    if len(source) <= 1 or len(target) <= 1:
        return [(source_text, target_text, 0.0)] if source and target else []
    return [
        (" ".join(source[b.source_start : b.source_end]), " ".join(target[b.target_start : b.target_end]), b.cost)
        for b in gale_church_align(source, target, bead_priors=bead_priors)
        if b.source_end > b.source_start and b.target_end > b.target_start
    ]


__all__ = ["DEFAULT_BEAD_PRIORS", "WIDE_BEAD_PRIORS", "Bead", "align_passage", "gale_church_align", "split_sentences"]
