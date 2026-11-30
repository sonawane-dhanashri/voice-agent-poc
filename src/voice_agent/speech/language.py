"""Decide which language a caller's turn was spoken in, from the script of its words.

A few Devanagari words make a turn Hindi even when most words are English. One
stray Devanagari word (a transliterated name) does not. Very short turns keep the
previous language. Romanised Hindi is recognised from a configured word list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HINDI = "hi"
ENGLISH = "en"

_DEVANAGARI_WORD = re.compile(r"[ऀ-ॿ]+")
# Two letters or more: a lone letter belongs to a spelled-out reference or
# name and says nothing about the language.
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}(?:'[A-Za-z]+)?")


@dataclass(frozen=True, slots=True)
class LanguageDetector:
    # Turns with fewer words than this keep the previous language.
    min_words_to_decide: int
    # Devanagari words that make a turn Hindi regardless of its length.
    min_hindi_words: int
    # A turn is also Hindi when at least this share of its words is Devanagari.
    min_hindi_share: float
    # Common Hindi words in Latin letters, lower case.
    romanized_hindi_words: frozenset[str]

    def detect(self, text: str, previous: str) -> str:
        """Return the language of ``text``, or ``previous`` if it is too short to tell."""
        devanagari = _DEVANAGARI_WORD.findall(text)
        latin = [word.lower() for word in _LATIN_WORD.findall(text)]
        total = len(devanagari) + len(latin)
        if total < self.min_words_to_decide:
            return previous

        if len(devanagari) >= self.min_hindi_words:
            return HINDI
        if devanagari and len(devanagari) / total >= self.min_hindi_share:
            return HINDI

        romanized = sum(word in self.romanized_hindi_words for word in latin)
        if romanized >= self.min_hindi_words:
            return HINDI
        return ENGLISH
