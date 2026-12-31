"""Native -> loan -> constructed -> temporal-loan fallback chain — spec §2, §3a.

**Implemented today: only the native rung, plus a safe default.** Loan
attestation (gating on `first_borrowing_year`) and the constructed-compound
rung both need §3a relational attestation data (`/attest`) that doesn't
exist yet — no §3b contribution has been ingested (spec §13e: `/attest`
always returns `results: []` today). Building loan/constructed logic
against nothing to query would mean guessing rather than retrieving —
exactly what this project's retrieval-grounded design exists to avoid — so
`resolve_loan`/`resolve_constructed` raise `NotImplementedError` rather than
fabricating a result.

**The native rung is backed by `retrieval.lookup` (`/lookup`), not
`retrieval.search` (`/search`) — a correctness fix, not a style choice.**
An earlier version called `/search` and used a hit's whole `text` field as
the "attested form." `/search` is sentence/passage-level (spec §10: the
RAG-style "find a sentence, not just an exact word" endpoint,
`search_api/app/main.py`'s own docstring) — its results have no per-word
span at all, so that earlier version was feeding whole attested *sentences*
into `generation.generate`'s prompt as if they were single-word
substitutions for one content-word token. `/lookup` (spec §3c) is the
endpoint actually built for this: given a term at one point in a language's
history, it returns aligned pairs with the specific attested word/phrase
highlighted (`highlighted_span.surface`) wherever word-alignment covered
it. A hit with no `highlighted_span` (word-alignment didn't reach that
pair, spec §6) is skipped rather than falling back to its whole sentence —
the same principle, applied consistently: never let a sentence stand in
for a word.

**Trade-off accepted by this fix, and why**: `/lookup` doesn't return a
per-hit year the way `/search` does (spec §10 — it doesn't filter or rank
by year server-side yet either, only one shard exists today), so the
symmetric year-distance-decay preference an earlier version of this
docstring described (closest attestation to `year_b` in either direction)
has no year data to operate on anymore and isn't implemented here. Ranking
is by how directly the word matched (exact spelling, then same lemma, then
other near-spellings, see `_match_rank`), then by `/lookup`'s own
`confidence`. Restoring year-aware ranking needs `/lookup` to carry/filter by year
server-side first (§9, a genuine follow-up, not solved here) — a real,
temporarily-lost capability, not silently dropped: flagged here and in the
spec doc rather than left for someone to notice was missing.

`resolve`'s statuses: `"attested"` (a real word-level match cleared the
confidence threshold), or, when nothing usable was found, one of two:
`"anachronism-passthrough"` between two stages of the same language (the
source term is kept as-is, spec §2's SENSE branch), or `"unattested"`
between two different languages (`lat`→`eng`), where keeping the source
term produced macaronic output (smoke test, 2026-12-26), so
`generation.generate` translates it freely instead. `"unattested"` is a
stopgap for the end-to-end test phase, until a fine-tuned translation
model takes over the generation step (plan doc §14). This
pipeline still can't distinguish "genuinely anachronistic" from "not yet
in our corpus" — an honest limitation, not a bug.

The constructed-compound rung stays entirely unimplemented per spec §9's
own flag: no concrete method was ever settled on (see
`docs/diachronic-translation-pipeline-plan.md`'s discussion of the
options) — `resolve_constructed` raises rather than guessing at one now.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from .. import retrieval

# Below this confidence, a /lookup hit isn't trusted as a genuine attested
# match for the queried term — open, unvalidated constant, same honesty as
# ye_olde.resolver.LAMBDA_MAX (spec §9): needs empirical tuning once real
# query examples exist across more than one corpus. Compared against
# LookupHit.confidence, which itself mixes incompatible scales depending on
# how the underlying pair was aligned (search_api/app/schemas.py's
# LookupResult.confidence comment) — an existing, documented limitation
# this module inherits rather than re-solves.
_NATIVE_MATCH_THRESHOLD = 0.75

# ISO codes that are historical stages of one language, so that a lookup
# between them is diachronic, not translation between languages. Extend
# this when another language gains more than one stage code.
_LANGUAGE_OF_STAGE = {"ang": "eng", "enm": "eng", "eng": "eng"}


def same_language(lang_a: str, lang_b: str) -> bool:
    """Whether `lang_a`/`lang_b` are the same language, counting the
    historical stages in `_LANGUAGE_OF_STAGE` as one (`ang`/`enm`/`eng`)."""
    return _LANGUAGE_OF_STAGE.get(lang_a, lang_a) == _LANGUAGE_OF_STAGE.get(lang_b, lang_b)


class FallbackResult(BaseModel):
    """A fallback-chain resolution — a public function's return value, so a
    `BaseModel` per CLAUDE.md's Pydantic guidance. `status` intentionally
    excludes `"loan"`/`"constructed"` — see module docstring for why those
    two rungs raise instead of ever producing a result.
    """

    status: Literal["attested", "anachronism-passthrough", "unattested"]
    form: str
    note: str


def _match_rank(hit: retrieval.LookupHit, lemma: str | None) -> int | None:
    """How directly `hit` matched the queried word: 0 for the exact
    spelling, 1 for another form of the same lemma, 2 for a fuzzy match
    whose lemma can't be compared, or `None` to reject it.

    `/lookup` accepts near-spellings so that historical spelling variants
    (`þat`/`that`) are found, but a near-spelling is just as often a
    different word: live, `facies` (face) matched `rabies` and came back as
    "madness", `puella` (girl) matched `mella` and came back as "honey". A
    fuzzy hit whose lemma is known and differs from the query's is that
    case, so it's rejected outright rather than ranked low.
    """
    same_lemma = (
        lemma is not None and hit.matched_lemma is not None and hit.matched_lemma.casefold() == lemma.casefold()
    )
    if hit.edit_distance == 0:
        return 0
    if same_lemma:
        return 1
    if lemma is not None and hit.matched_lemma is not None:
        return None
    return 2


def _best_attested(
    hits: list[retrieval.LookupHit], lemma: str | None, *, term: str, term_token_count: int
) -> tuple[retrieval.LookupHit, str] | None:
    # Unusable hits (no highlighted_span to extract a word-level form from,
    # a rejected near-spelling, or below the confidence threshold) are
    # dropped before ranking, so however many of them /lookup returns, they
    # can never crowd out a usable one. Confirmed live (2026-11-06, first
    # real `ang` data test): querying "bearn" surfaced two exact,
    # 0.95-confidence sentence matches with no span ahead of the first
    # spanned hit.
    ranked: list[tuple[int, int, float, retrieval.LookupHit, str]] = []
    for hit in hits:
        rank = _match_rank(hit, lemma)
        if hit.highlighted_span is None or rank is None or hit.confidence < _NATIVE_MATCH_THRESHOLD:
            continue
        # A span from a link covering more source tokens than were queried
        # translates a whole phrase the term is only part of: production
        # check, 2026-12-28, καὶ came back as "supplicating and entreating".
        if hit.link_token_count is not None and hit.link_token_count > term_token_count:
            continue
        # A lowercase word matched to a corpus token whose lemma is
        # capitalized is a common noun matched to its use as a name: ἥλιος
        # ("the sun") came back as "Helios" through Ἥλιον (lemma Ἥλιος) in
        # the Hymn to Helios (2026-12-29 baseline). The lemma, not the
        # surface form, so a sentence-initial "Discite" (lemma disco) still
        # counts for "discit".
        if term[:1].islower() and (hit.matched_lemma or "")[:1].isupper():
            continue
        # An unknown distance (an older search_api) sorts after every known one.
        distance = hit.edit_distance if hit.edit_distance is not None else 1_000
        ranked.append((rank, distance, -hit.confidence, hit, hit.highlighted_span))
    if not ranked:
        return None
    _rank, _distance, _neg_confidence, hit, span = min(ranked, key=lambda entry: entry[:3])
    return hit, span


def resolve(
    term: str,
    lang_a: str,
    year_a: int,
    lang_b: str,
    year_b: int,
    *,
    lemma: str | None = None,
) -> FallbackResult:
    """Resolves `term` (a span in `lang_a`/`year_a`, already known to
    express a single sense) to its attested word-level form in
    `lang_b`/`year_b` — the native rung of spec §2's fallback chain, the
    only rung with real data behind it today. See module docstring for why
    this calls `retrieval.lookup`, not `retrieval.search`, and for the
    year-aware-ranking capability this currently lacks.

    `term` should be the surface form as it appears in the sentence: the
    index holds inflected forms, so a lemma like `disco` finds nothing
    where the corpus has `Discite`. `lemma`, when known, is used three ways:
    sent to `/lookup` so the server also matches other inflections by
    lemma, to rank hits (exact spelling first, then any form of the same
    lemma, see `_match_rank`) and, if the surface form finds nothing
    usable, as a second query.
    """
    term_token_count = max(len(term.split()), 1)
    hits = retrieval.lookup(term, lang_a, year_a, lang_b, year_b, lemma=lemma)
    best = _best_attested(hits, lemma, term=term, term_token_count=term_token_count)
    if best is None and lemma is not None and lemma.casefold() != term.casefold():
        hits = retrieval.lookup(lemma, lang_a, year_a, lang_b, year_b, lemma=lemma)
        best = _best_attested(hits, lemma, term=term, term_token_count=term_token_count)
    if best is not None:
        hit, span = best
        return FallbackResult(
            status="attested",
            form=span,
            note=f"attested via {hit.citation or 'corpus'} lookup (confidence {hit.confidence:.2f})",
        )

    if not same_language(lang_a, lang_b):
        return FallbackResult(
            status="unattested",
            form=term,
            note=(
                f"no attested {lang_b} form found for {lang_a!r} {year_a} term {term!r} in the indexed "
                "corpus — translated freely by the generation step, not grounded in the corpus."
            ),
        )
    return FallbackResult(
        status="anachronism-passthrough",
        form=term,
        note=(
            f"no attested {lang_b} form found for {lang_a!r} {year_a} term {term!r} in the indexed "
            "corpus — retained the source term. This may mean the concept is genuinely anachronistic, "
            "or simply that the corpus doesn't cover it yet; loan/constructed-compound gating needs "
            "§3a attestation data that doesn't exist yet (see module docstring)."
        ),
    )


def resolve_loan(term: str, lang_a: str, year_a: int, lang_b: str, year_b: int) -> FallbackResult:
    raise NotImplementedError(
        "the loan rung needs first_borrowing_year data from /attest (spec §3a), which has no "
        "real data yet — see search_api §13e"
    )


def resolve_constructed(term: str, lang_a: str, year_a: int, lang_b: str, year_b: int) -> FallbackResult:
    raise NotImplementedError(
        "the constructed-compound rung has no settled method yet — spec §9 flags this as an "
        "open decision, not something to guess at silently"
    )


__all__ = ["FallbackResult", "resolve", "resolve_loan", "resolve_constructed", "same_language"]
