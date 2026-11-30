from __future__ import annotations

import pytest

from voice_agent.speech.normalizer import SpeechNormalizer, detect_language

CURRENCIES = {
    "INR": {"en": "rupees", "hi": "रुपये"},
    "AED": {"en": "dirhams", "hi": "दिरहम"},
}


@pytest.fixture
def normalizer() -> SpeechNormalizer:
    return SpeechNormalizer(CURRENCIES)


def test_language_is_detected_from_the_script() -> None:
    assert detect_language("आपका check-in 2 दिसंबर को है") == "hi"
    assert detect_language("Your check-in is on 2 December") == "en"


# --- Hindi: digits stay, times and currency become Hindi words ---------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("9 AM से पहले आने पर charge लगता है।", "सुबह 9 बजे से पहले आने पर charge लगता है।"),
        ("Check-in 2 PM पर है।", "Check-in दोपहर 2 बजे पर है।"),
        ("Late check-out 6 PM तक है।", "Late check-out शाम 6 बजे तक है।"),
        ("10 PM के बाद बताइए।", "रात 10 बजे के बाद बताइए।"),
        ("12 AM के बाद room release होता है।", "रात 12 बजे के बाद room release होता है।"),
        ("आप 2:30 p.m. तक आ सकते हैं।", "आप दोपहर 2 बजकर 30 मिनट तक आ सकते हैं।"),
    ],
)
def test_hindi_clock_times(normalizer: SpeechNormalizer, written: str, spoken: str) -> None:
    assert normalizer.normalize(written) == spoken


def test_hindi_keeps_digits_for_the_voice_to_read_in_hindi(normalizer: SpeechNormalizer) -> None:
    text = "आपका refund 5 से 7 working days में आएगा।"
    assert normalizer.normalize(text) == text


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Total amount 38500 INR है।", "Total amount 38500 रुपये है।"),
        ("कुल INR 38,500 है।", "कुल 38,500 रुपये है।"),
        ("Total 9200 AED है।", "Total 9200 दिरहम है।"),
    ],
)
def test_hindi_currency(normalizer: SpeechNormalizer, written: str, spoken: str) -> None:
    assert normalizer.normalize(written) == spoken


def test_hindi_reference_is_spelled_out(normalizer: SpeechNormalizer) -> None:
    assert normalizer.normalize("आपका reference SK-48213 है।") == "आपका reference S K 4 8 2 1 3 है।"


# --- English: everything numeric becomes English words -----------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Check-in is at 2 PM.", "Check-in is at two in the afternoon."),
        ("Check-out is at 11 AM.", "Check-out is at eleven in the morning."),
        ("Until 6 PM.", "Until six in the evening."),
        ("After 10 PM.", "After ten at night."),
        ("At 12 PM.", "At twelve noon."),
        ("After 12 AM.", "After midnight."),
        ("By 2:30 p.m. today.", "By two thirty in the afternoon today."),
        ("At 9:05 AM.", "At nine oh five in the morning."),
    ],
)
def test_english_clock_times(normalizer: SpeechNormalizer, written: str, spoken: str) -> None:
    assert normalizer.normalize(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Check-in is on 2 December.", "Check-in is on the second of December."),
        ("On 2 December 2026.", "On the second of December twenty twenty-six."),
        ("On 30th November.", "On the thirtieth of November."),
        ("On December 4, 2026.", "On the fourth of December twenty twenty-six."),
        ("On 2nd of December.", "On the second of December."),
    ],
)
def test_english_dates(normalizer: SpeechNormalizer, written: str, spoken: str) -> None:
    assert normalizer.normalize(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("The total is 38500 INR.", "The total is thirty-eight thousand five hundred rupees."),
        ("The total is INR 38,500.", "The total is thirty-eight thousand five hundred rupees."),
        ("It is 9200 AED.", "It is nine thousand two hundred dirhams."),
        ("Refunds take 5 to 7 working days.", "Refunds take five to seven working days."),
        ("Refunds take 5-7 working days.", "Refunds take five to seven working days."),
        ("Charged 50% of the amount.", "Charged fifty percent of the amount."),
        ("You have 2 nights for 2 guests.", "You have two nights for two guests."),
        ("Since 2024 we have changed.", "Since twenty twenty-four we have changed."),
    ],
)
def test_english_numbers(normalizer: SpeechNormalizer, written: str, spoken: str) -> None:
    assert normalizer.normalize(written) == spoken


def test_english_reference_is_read_character_by_character(normalizer: SpeechNormalizer) -> None:
    assert (
        normalizer.normalize("Your reference is SK-48213.")
        == "Your reference is S K four eight two one three."
    )
    assert normalizer.normalize("Confirmation LLP7741902.") == (
        "Confirmation L L P seven seven four one nine zero two."
    )


# --- Both --------------------------------------------------------------------


def test_special_hyphens_and_spaces_are_made_plain(normalizer: SpeechNormalizer) -> None:
    assert normalizer.normalize("check‑in is early") == "check-in is early"


def test_text_without_numbers_is_unchanged(normalizer: SpeechNormalizer) -> None:
    for text in ("How can I help you today?", "मैं आपकी क्या मदद कर सकती हूँ?"):
        assert normalizer.normalize(text) == text


def test_unknown_currency_code_is_left_alone() -> None:
    assert SpeechNormalizer({}).normalize("Total 50 XYZ.") == "Total fifty XYZ."
