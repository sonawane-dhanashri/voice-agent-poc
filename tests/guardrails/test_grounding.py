from __future__ import annotations

import pytest

from voice_agent.guardrails.grounding import GroundingLedger, extract_numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("38,500.00 INR", {"38500"}),
        ("1,25,000 rupees", {"125000"}),  # Indian digit grouping
        ("३८५०० रुपये", {"38500"}),  # Devanagari digits
        ("SK-48213", {"48213"}),
        ("S K 4 8 2 1 3.", {"48213"}),  # reference read back digit by digit
        ("4-8-2-1-3 hai", {"48213"}),
        ("5-7 working days", {"5", "7"}),  # a range is two numbers, not 57
        ("refund in 5 to 7 days, 2 nights", {"5", "7", "2"}),
        ("30th November 2026 at 2:30 PM", {"30", "2026", "2"}),
        ("2026-11-30", {"2026", "11", "30"}),
        ("0.50 and 007", {"0.5", "7"}),
        ("no numbers here", set()),
    ],
)
def test_extract_numbers(text: str, expected: set[str]) -> None:
    assert extract_numbers(text) == expected


def test_same_amount_in_different_forms_is_one_number() -> None:
    forms = ["38500", "38,500", "38,500.00", "३८५००", "38500.0"]
    assert len({frozenset(extract_numbers(form)) for form in forms}) == 1


def test_ledger_accepts_only_numbers_from_its_sources() -> None:
    ledger = GroundingLedger()
    ledger.add_source('{"check_in": "30 November 2026", "nights": 2}')

    assert ledger.unsupported_numbers("Your check-in is on 30 November 2026.") == set()
    assert ledger.unsupported_numbers("Your check-in is on 29 November 2026.") == {"29"}


def test_ledger_accepts_a_number_spoken_in_another_form() -> None:
    ledger = GroundingLedger()
    ledger.add_source('{"total_amount": "38500 INR"}')

    assert ledger.unsupported_numbers("कुल राशि ३८,५०० रुपये है।") == set()


def test_ledger_accepts_a_reference_read_back_digit_by_digit() -> None:
    ledger = GroundingLedger()
    ledger.add_source("my reference is SK 48213")

    assert ledger.unsupported_numbers("I heard S K 4 8 2 1 3, is that right?") == set()
    assert ledger.unsupported_numbers("I heard S K 4 8 2 3 1, is that right?") == {"48231"}


def test_sentence_without_numbers_is_always_supported() -> None:
    assert GroundingLedger().unsupported_numbers("How can I help you today?") == set()


def test_sources_accumulate() -> None:
    ledger = GroundingLedger()
    ledger.add_source("2 days")
    ledger.add_source("5 to 7 working days")

    assert ledger.unsupported_numbers("2, 5 and 7") == set()
    assert len(ledger) == 3
