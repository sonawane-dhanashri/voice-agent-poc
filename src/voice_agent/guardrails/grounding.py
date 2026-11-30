"""Numeric grounding: a number may be spoken only if a trusted source contains it.

Sources are tool results, the system prompt and the caller's own words. The check
is plain code, not a second model. It catches invented or altered numbers; it
does not catch a correct number attached to the wrong thing, or numbers as words.
"""

from __future__ import annotations

import re
import unicodedata

# Three or more single digits read out one at a time ("4 8 2 1 3") are joined
# into one number. Two are left alone, so "5-7 days" stays 5 and 7.
_SPELLED_DIGITS = re.compile(r"(?<![\d.])\d(?:[\s\-,]+\d(?!\d)){2,}")
_DIGIT_SEPARATORS = re.compile(r"[\s\-,]+")
# Thousands separators, Western (38,500) and Indian (1,25,000) grouping.
_GROUPING_COMMA = re.compile(r"(?<=\d),(?=\d)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def extract_numbers(text: str) -> set[str]:
    """Return every number in ``text`` in canonical form.

    ASCII digits, no thousands separators, no insignificant zeros: "38,500.00",
    "38500" and "३८५००" all become ``"38500"``.
    """
    # NFKC maps Devanagari and full-width digits to ASCII digits.
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _to_ascii_digits(normalized)
    normalized = _SPELLED_DIGITS.sub(lambda m: _DIGIT_SEPARATORS.sub("", m.group()), normalized)
    normalized = _GROUPING_COMMA.sub("", normalized)
    return {_canonical(match) for match in _NUMBER.findall(normalized)}


def _to_ascii_digits(text: str) -> str:
    return "".join(
        str(unicodedata.digit(ch)) if ch.isdigit() and not ch.isascii() else ch for ch in text
    )


def _canonical(number: str) -> str:
    if "." in number:
        number = number.rstrip("0").rstrip(".")
    stripped = number.lstrip("0")
    if not stripped or stripped.startswith("."):
        return "0" + stripped
    return stripped


class GroundingLedger:
    """The numbers the agent may say during one call."""

    def __init__(self) -> None:
        self._numbers: set[str] = set()

    def add_source(self, text: str) -> None:
        """Trust every number in ``text``."""
        self._numbers |= extract_numbers(text)

    def unsupported_numbers(self, text: str) -> set[str]:
        """Numbers in ``text`` that no trusted source contains."""
        return extract_numbers(text) - self._numbers

    def __len__(self) -> int:
        return len(self._numbers)
