"""Sanity filters shared by the alignment paths that pair text by an id
rather than by content (`bible`'s verse ids, `perseus_sections`' citation
numbers), where a numbering mismatch would otherwise pass unnoticed.
"""

from __future__ import annotations

# Loose bounds on len(source) / len(target) in characters: translations vary
# a lot (a terse Latin verse against a paraphrase), so only clear outliers
# are dropped. Open, untuned constants.
MIN_LENGTH_RATIO = 0.25
MAX_LENGTH_RATIO = 4.0


def length_ratio_ok(source_text: str, target_text: str) -> bool:
    """`False` for empty text or a character-length ratio outside the bounds."""
    if not source_text or not target_text:
        return False
    return MIN_LENGTH_RATIO <= len(source_text) / len(target_text) <= MAX_LENGTH_RATIO
