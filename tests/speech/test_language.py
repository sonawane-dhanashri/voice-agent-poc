from __future__ import annotations

import pytest

from voice_agent.config import get_settings
from voice_agent.speech.language import LanguageDetector


@pytest.fixture(scope="module")
def detector() -> LanguageDetector:
    get_settings.cache_clear()
    config = get_settings().app.language
    return LanguageDetector(
        min_words_to_decide=config.min_words_to_decide,
        min_hindi_words=config.min_hindi_words,
        min_hindi_share=config.min_hindi_share,
        romanized_hindi_words=config.romanized_hindi_words,
    )


@pytest.mark.parametrize(
    "text",
    [
        "What is your refund policy for the nonrefundable bookings?",
        "Booking reference is s k dash 4 8 2 1 3, and surname is Sharma.",
        "So at what time we can do check-in?",
        "Until when I can cancel for free?",
        "What is your name?",
        "Do sell flight tickets to London.",
    ],
)
def test_english_turns(detector: LanguageDetector, text: str) -> None:
    assert detector.detect(text, previous="hi") == "en"


@pytest.mark.parametrize(
    "text",
    [
        "मैं जल्दी check in कर सकती हूं?",
        "मुझे voucher नहीं मिला अभी.",
        "Ok so मेरा refund कितने दिन में आएगा?",
        "मेरा रिफंड कितने दिन में आएगा?",
        "check-out का time क्या है",
    ],
)
def test_hindi_turns_even_with_many_english_words(detector: LanguageDetector, text: str) -> None:
    assert detector.detect(text, previous="en") == "hi"


@pytest.mark.parametrize(
    "text",
    [
        "Mera refund kitne din me aayega?",
        "aur early check-in mil sakta hai kya?",
        "Mujhe voucher nahi mila abhi tak.",
    ],
)
def test_hindi_written_in_latin_letters(detector: LanguageDetector, text: str) -> None:
    assert detector.detect(text, previous="en") == "hi"


def test_one_misheard_hindi_word_does_not_make_an_english_turn_hindi(
    detector: LanguageDetector,
) -> None:
    """Speech recognition can transcribe "Kulkarni" as "cool करनी"."""
    assert detector.detect("Check booking for cool करनी.", previous="en") == "en"


@pytest.mark.parametrize(
    "text", ["Ok.", "Yes.", "No.", "जी", "G.", "", "123", "S k 4 8 1 2 3.", "s, 8, 4 8 1 2 3."]
)
@pytest.mark.parametrize("previous", ["en", "hi"])
def test_turn_too_short_to_tell_keeps_the_current_language(
    detector: LanguageDetector, text: str, previous: str
) -> None:
    assert detector.detect(text, previous=previous) == previous


def test_short_hindi_reply_switches_to_hindi(detector: LanguageDetector) -> None:
    assert detector.detect("ठीक है", previous="en") == "hi"
    assert detector.detect("हाँ बताइए", previous="en") == "hi"


def test_english_words_are_not_mistaken_for_romanized_hindi(detector: LanguageDetector) -> None:
    for text in ("Can you tell me the check-in time please?", "I want to cancel my booking."):
        assert detector.detect(text, previous="hi") == "en"
