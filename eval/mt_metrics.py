"""Corpus-level chrF++ and BLEU for scoring translation candidates (spec §14).

Re-implements sacrebleu's default definitions so the project needs no extra
dependency for its evaluation harness:

- **chrF++** = sacrebleu `CHRF(word_order=2)`: character n-grams of order 1-6
  (whitespace removed) plus word n-grams of order 1-2 (a word's leading or
  trailing ASCII punctuation split off), beta = 2, statistics summed over the
  corpus. With several references, each sentence uses the reference that gives
  it the best sentence-level score.
- **BLEU** = sacrebleu `BLEU()` defaults: `13a` tokenisation, n-grams 1-4,
  counts clipped by the maximum count in any reference, the closest reference
  length for the brevity penalty, `exp` smoothing for orders with no match.

Checked against sacrebleu 2.x on real outputs (see `tests/unit/test_mt_metrics.py`
for the fixed cases); scores are on sacrebleu's 0-100 scale.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_CHAR_ORDER = 6
_WORD_ORDER = 2
_BETA = 2.0
_BLEU_ORDER = 4
_EPS = 1e-16
_PUNCTUATION = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")

_BLEU_13A_RULES = [
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),
]


def _ngrams(items: Sequence[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(items[i : i + order]) for i in range(len(items) - order + 1))


def _chrf_words(sentence: str) -> list[str]:
    words: list[str] = []
    for word in sentence.split():
        if len(word) > 1 and word[-1] in _PUNCTUATION:
            words += [word[:-1], word[-1]]
        elif len(word) > 1 and word[0] in _PUNCTUATION:
            words += [word[0], word[1:]]
        else:
            words.append(word)
    return words


def _chrf_sentence_stats(hypothesis: str, reference: str) -> list[int]:
    """`[hyp_count, ref_count, match_count]` per order: char orders first, then word orders."""
    stats: list[int] = []
    hyp_chars, ref_chars = list("".join(hypothesis.split())), list("".join(reference.split()))
    hyp_words, ref_words = _chrf_words(hypothesis), _chrf_words(reference)
    for hyp_items, ref_items, max_order in ((hyp_chars, ref_chars, _CHAR_ORDER), (hyp_words, ref_words, _WORD_ORDER)):
        for order in range(1, max_order + 1):
            hyp_ngrams, ref_ngrams = _ngrams(hyp_items, order), _ngrams(ref_items, order)
            stats += [sum(hyp_ngrams.values()), sum(ref_ngrams.values()), sum((hyp_ngrams & ref_ngrams).values())]
    return stats


def _chrf_from_stats(stats: Sequence[int]) -> float:
    factor = _BETA**2
    avg_precision = avg_recall = 0.0
    effective_order = 0
    for i in range(_CHAR_ORDER + _WORD_ORDER):
        n_hyp, n_ref, n_match = stats[3 * i : 3 * i + 3]
        avg_precision += n_match / n_hyp if n_hyp > 0 else _EPS
        avg_recall += n_match / n_ref if n_ref > 0 else _EPS
        effective_order += 1 if n_hyp > 0 and n_ref > 0 else 0
    if effective_order == 0:
        return 0.0
    avg_precision /= effective_order
    avg_recall /= effective_order
    if avg_precision + avg_recall == 0:
        return 0.0
    return 100 * (1 + factor) * avg_precision * avg_recall / (factor * avg_precision + avg_recall)


def corpus_chrf_pp(hypotheses: Sequence[str], references: Sequence[Sequence[str]]) -> float:
    """chrF++ of `hypotheses[i]` against the references `references[i]` (one or more each)."""
    _check_lengths(hypotheses, references)
    totals = [0] * (3 * (_CHAR_ORDER + _WORD_ORDER))
    for hypothesis, refs in zip(hypotheses, references, strict=True):
        best = max((_chrf_sentence_stats(hypothesis, ref) for ref in refs), key=_chrf_from_stats)
        totals = [a + b for a, b in zip(totals, best, strict=True)]
    return _chrf_from_stats(totals)


def _tokenize_13a(line: str) -> list[str]:
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    line = f" {line} "
    for pattern, replacement in _BLEU_13A_RULES:
        line = pattern.sub(replacement, line)
    return line.split()


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[Sequence[str]]) -> float:
    """BLEU of `hypotheses[i]` against the references `references[i]` (one or more each)."""
    _check_lengths(hypotheses, references)
    matches, totals = [0] * _BLEU_ORDER, [0] * _BLEU_ORDER
    hyp_length = ref_length = 0
    for hypothesis, refs in zip(hypotheses, references, strict=True):
        hyp_tokens = _tokenize_13a(hypothesis)
        ref_tokens = [_tokenize_13a(ref) for ref in refs]
        hyp_length += len(hyp_tokens)
        ref_length += min((abs(len(r) - len(hyp_tokens)), len(r)) for r in ref_tokens)[1]
        for order in range(1, _BLEU_ORDER + 1):
            hyp_ngrams = _ngrams(hyp_tokens, order)
            max_ref: Counter[tuple[str, ...]] = Counter()
            for ref in ref_tokens:
                max_ref |= _ngrams(ref, order)
            matches[order - 1] += sum((hyp_ngrams & max_ref).values())
            totals[order - 1] += max(0, len(hyp_tokens) - order + 1)
    if hyp_length == 0:
        return 0.0
    log_precision = 0.0
    smooth = 1.0
    for match, total in zip(matches, totals, strict=True):
        if total == 0:
            return 0.0
        if match == 0:
            smooth *= 2
            precision = 1.0 / (smooth * total)
        else:
            precision = match / total
        log_precision += math.log(precision)
    brevity_penalty = 1.0 if hyp_length >= ref_length else math.exp(1 - ref_length / hyp_length)
    return 100 * brevity_penalty * math.exp(log_precision / _BLEU_ORDER)


def _check_lengths(hypotheses: Sequence[str], references: Sequence[Sequence[str]]) -> None:
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} reference lists")
    if any(not refs for refs in references):
        raise ValueError("every hypothesis needs at least one reference")
