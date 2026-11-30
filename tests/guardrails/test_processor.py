"""The grounding stage, driven with the frames a language model would emit."""

from __future__ import annotations

from collections.abc import Sequence

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.tests.utils import run_test

from voice_agent.guardrails.grounding import GroundingLedger
from voice_agent.guardrails.processor import NumericGroundingProcessor, detect_language

FALLBACKS = {"en": "FALLBACK-EN", "hi": "FALLBACK-HI"}
BOOKING = '{"check_in": "30 November 2026", "nights": 2, "total_amount": "38500 INR"}'


async def _run(
    tokens: Sequence[str], sources: Sequence[str] = (BOOKING,)
) -> tuple[str, list[tuple[str, set[str]]]]:
    """Stream ``tokens`` as one model reply; return the text passed on and violations."""
    ledger = GroundingLedger()
    for source in sources:
        ledger.add_source(source)
    violations: list[tuple[str, set[str]]] = []
    processor = NumericGroundingProcessor(
        ledger=ledger,
        fallback_messages=FALLBACKS,
        default_language="en",
        on_violation=lambda sentence, numbers: violations.append((sentence, numbers)),
    )
    frames: list[Frame] = [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(token) for token in tokens),
        LLMFullResponseEndFrame(),
    ]

    downstream, _ = await run_test(processor, frames_to_send=frames)

    text = "".join(frame.text for frame in downstream if isinstance(frame, LLMTextFrame))
    return text, violations


async def test_supported_reply_passes_through_unchanged() -> None:
    tokens = ["Your check-in ", "is on 30 ", "November 2026. ", "You have 2 nights."]

    text, violations = await _run(tokens)

    assert text == "".join(tokens)
    assert violations == []


async def test_wrong_date_is_replaced_with_the_fallback() -> None:
    text, violations = await _run(["Your check-in is on 29 November 2026."])

    assert text == "FALLBACK-EN"
    assert violations == [("Your check-in is on 29 November 2026.", {"29"})]


async def test_everything_after_a_blocked_sentence_is_dropped() -> None:
    tokens = [
        "Let me check. ",
        "Your total is 99999 rupees. ",
        "Check-in is on 30 November 2026.",
    ]

    text, violations = await _run(tokens)

    assert text == "Let me check. FALLBACK-EN"
    assert "30 November" not in text
    assert len(violations) == 1


async def test_reply_without_final_punctuation_is_still_checked() -> None:
    text, violations = await _run(["Your stay is 7 nights"])

    assert text == "FALLBACK-EN"
    assert violations[0][1] == {"7"}


async def test_number_split_across_tokens_is_checked_as_one_number() -> None:
    text, _ = await _run(["The total is 38", "500 rupees."])
    assert text == "The total is 38500 rupees."

    text, _ = await _run(["The total is 38", "501 rupees."])
    assert text == "FALLBACK-EN"


async def test_hindi_reply_gets_the_hindi_fallback() -> None:
    text, violations = await _run(["आपका चेक-इन 29 नवंबर को है।"])

    assert text == "FALLBACK-HI"
    assert violations[0][1] == {"29"}


async def test_supported_hindi_reply_with_devanagari_digits_passes() -> None:
    tokens = ["आपका चेक-इन ३० नवंबर को है।"]
    text, violations = await _run(tokens)

    assert text == tokens[0]
    assert violations == []


async def test_each_reply_starts_clean_after_a_blocked_one() -> None:
    ledger = GroundingLedger()
    ledger.add_source(BOOKING)
    processor = NumericGroundingProcessor(
        ledger=ledger, fallback_messages=FALLBACKS, default_language="en"
    )
    frames: list[Frame] = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("It costs 123 rupees."),
        LLMFullResponseEndFrame(),
        LLMFullResponseStartFrame(),
        LLMTextFrame("You have 2 nights."),
        LLMFullResponseEndFrame(),
    ]

    downstream, _ = await run_test(processor, frames_to_send=frames)

    texts = [frame.text for frame in downstream if isinstance(frame, LLMTextFrame)]
    assert texts == ["FALLBACK-EN", "You have 2 nights."]


async def test_other_frames_pass_through_untouched() -> None:
    processor = NumericGroundingProcessor(
        ledger=GroundingLedger(), fallback_messages=FALLBACKS, default_language="en"
    )
    greeting = TTSSpeakFrame("Hello, you have 5 new offers.")

    downstream, _ = await run_test(processor, frames_to_send=[greeting])

    assert [type(frame) for frame in downstream] == [TTSSpeakFrame]


def test_detect_language() -> None:
    assert detect_language("आपका refund", default="en") == "hi"
    assert detect_language("Your refund", default="en") == "en"
