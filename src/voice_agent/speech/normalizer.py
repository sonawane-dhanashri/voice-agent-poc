"""Rewrite model text into its spoken form, per language, before synthesis.

Deepgram's Hindi voice drops AM/PM, spells currency codes letter by letter and
reads digits in Hindi inside English sentences. Hindi text keeps its digits and
gets spoken times and currency names; English text has numbers, dates and times
written out in words. History and the guardrail keep the original text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from num2words import num2words

HINDI = "hi"
ENGLISH = "en"

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")

# Characters models emit that voices stumble on, mapped to plain equivalents.
_TYPOGRAPHY = str.maketrans(
    {
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": ", ",  # em dash
        " ": " ",  # no-break space
        " ": " ",  # narrow no-break space
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)

_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"

# "2 PM", "11 am", "2:30 p.m." A full stop after "PM" ends the sentence and is
# kept; only the "p.m." form consumes it.
_CLOCK_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([AaPp])(?:\.[Mm]\.|[Mm]\b)")
# "SK48213", "SK-48213", "LLP7741902": letters then a run of digits.
_REFERENCE = re.compile(r"\b([A-Z]{2,4})-?(\d{4,})\b")
# "2 December 2026", "2nd December", "2nd of December 2026"
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+({_MONTHS})(?:,?\s+(\d{{4}}))?\b"
)
# "December 2, 2026", "December 2nd"
_MONTH_DAY = re.compile(rf"\b({_MONTHS})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b")
_NUMBER_RANGE = re.compile(r"\b(\d+)\s?-\s?(\d+)\b")
_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PERCENT = re.compile(r"(?<=\d)\s?%")
_MULTIPLE_SPACES = re.compile(r" {2,}")


def detect_language(text: str) -> str:
    """Hindi if the text contains Devanagari script, otherwise English."""
    return HINDI if _DEVANAGARI.search(text) else ENGLISH


class SpeechNormalizer:
    def __init__(self, currency_names: Mapping[str, Mapping[str, str]]) -> None:
        """``currency_names`` maps code to language to spoken name, e.g.
        ``{"INR": {"en": "rupees", "hi": "रुपये"}}``.
        """
        self._currency_names = currency_names
        codes = "|".join(re.escape(code) for code in currency_names)
        # "38500 INR" and "INR 38500"; the amount may have separators.
        self._amount_then_code = (
            re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s?({codes})\b") if codes else None
        )
        self._code_then_amount = (
            re.compile(rf"\b({codes})\s?(\d[\d,]*(?:\.\d+)?)") if codes else None
        )

    def normalize(self, text: str) -> str:
        text = text.translate(_TYPOGRAPHY)
        language = detect_language(text)
        text = self._currency(text, language)
        text = _hindi(text) if language == HINDI else _english(text)
        return _MULTIPLE_SPACES.sub(" ", text)

    def _currency(self, text: str, language: str) -> str:
        if self._amount_then_code is None or self._code_then_amount is None:
            return text

        def name(code: str) -> str:
            names = self._currency_names[code]
            return names.get(language, names[ENGLISH])

        text = self._amount_then_code.sub(lambda m: f"{m.group(1)} {name(m.group(2))}", text)
        return self._code_then_amount.sub(lambda m: f"{m.group(2)} {name(m.group(1))}", text)


# --- Hindi ------------------------------------------------------------------


def _hindi(text: str) -> str:
    text = _CLOCK_TIME.sub(_hindi_time, text)
    # Spell references out so "SK48213" is not read as a five-digit number.
    return _REFERENCE.sub(lambda m: f"{' '.join(m.group(1))} {' '.join(m.group(2))}", text)


def _hindi_time(match: re.Match[str]) -> str:
    hour, minute, period = _clock_parts(match)
    spoken = f"{_hindi_day_part(_hour_24(hour, period))} {hour} बजे"
    return f"{spoken[:-4]} बजकर {minute} मिनट" if minute else spoken


def _hindi_day_part(hour_24: int) -> str:
    if 4 <= hour_24 < 12:
        return "सुबह"
    if 12 <= hour_24 < 16:
        return "दोपहर"
    if 16 <= hour_24 < 20:
        return "शाम"
    return "रात"


# --- English ----------------------------------------------------------------


def _english(text: str) -> str:
    text = _CLOCK_TIME.sub(_english_time, text)
    text = _REFERENCE.sub(_english_reference, text)
    text = _DAY_MONTH.sub(lambda m: _english_date(m.group(1), m.group(2), m.group(3)), text)
    text = _MONTH_DAY.sub(lambda m: _english_date(m.group(2), m.group(1), m.group(3)), text)
    text = _NUMBER_RANGE.sub(lambda m: f"{m.group(1)} to {m.group(2)}", text)
    text = _PERCENT.sub(" percent", text)
    text = _YEAR.sub(lambda m: _words(m.group(), to="year"), text)
    return _NUMBER.sub(lambda m: _number_words(m.group()), text)


def _english_time(match: re.Match[str]) -> str:
    hour, minute, period = _clock_parts(match)
    hour_24 = _hour_24(hour, period)
    if minute == 0 and hour_24 == 12:
        return "twelve noon"
    if minute == 0 and hour_24 == 0:
        return "midnight"

    clock = _words(hour)
    if minute:
        clock += f" {'oh ' if minute < 10 else ''}{_words(minute)}"
    return f"{clock} {_english_day_part(hour_24)}"


def _english_day_part(hour_24: int) -> str:
    if 4 <= hour_24 < 12:
        return "in the morning"
    if 12 <= hour_24 < 17:
        return "in the afternoon"
    if 17 <= hour_24 < 21:
        return "in the evening"
    return "at night"


def _english_date(day: str, month: str, year: str | None) -> str:
    spoken = f"the {_words(int(day), to='ordinal')} of {month}"
    return f"{spoken} {_words(year, to='year')}" if year else spoken


def _english_reference(match: re.Match[str]) -> str:
    letters = " ".join(match.group(1))
    digits = " ".join(_words(int(digit)) for digit in match.group(2))
    return f"{letters} {digits}"


def _number_words(number: str) -> str:
    plain = number.replace(",", "")
    value: int | float = float(plain) if "." in plain else int(plain)
    return _words(value)


def _words(value: int | float | str, to: str = "cardinal") -> str:
    # num2words writes "thirty-eight thousand, five hundred"; the comma would
    # be spoken as a pause inside the number.
    words: str = num2words(int(value) if isinstance(value, str) else value, to=to)
    return words.replace(",", "")


# --- Shared -----------------------------------------------------------------


def _clock_parts(match: re.Match[str]) -> tuple[int, int, str]:
    hour = int(match.group(1))
    minute = int(match.group(2)) if match.group(2) else 0
    return hour, minute, match.group(3).lower()


def _hour_24(hour: int, period: str) -> int:
    if period == "a":
        return 0 if hour == 12 else hour
    return hour if hour == 12 else hour + 12
