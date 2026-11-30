"""Booking reference and name normalisation.

Spoken references arrive in many shapes ("S K 4 8 2 1 3", "sk-48213") and are
reduced to one canonical form before validation and lookup.
"""

from __future__ import annotations

import re
import unicodedata

_NON_ALPHANUMERIC = re.compile(r"[^A-Z0-9]")


def normalize_reference(raw: str) -> str:
    """Upper-case and drop everything except letters and digits."""
    return _NON_ALPHANUMERIC.sub("", unicodedata.normalize("NFKC", raw).upper())


def matches_pattern(normalized_reference: str, pattern: str) -> bool:
    return re.fullmatch(pattern, normalized_reference) is not None


def normalize_name(raw: str) -> str:
    """Case- and accent-insensitive form of a name, for comparison only."""
    decomposed = unicodedata.normalize("NFKD", raw)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(without_marks.casefold().split())
