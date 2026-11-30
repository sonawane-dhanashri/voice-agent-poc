from __future__ import annotations

from typing import Any

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from voice_agent.agent.reply_language import DIRECTIVE_ROLE, ReplyLanguageDirector
from voice_agent.speech.language import LanguageDetector

DIRECTIVES = {"en": "REPLY-IN-ENGLISH", "hi": "REPLY-IN-HINDI"}


def _director(detected: list[str] | None = None) -> ReplyLanguageDirector:
    return ReplyLanguageDirector(
        detector=LanguageDetector(
            min_words_to_decide=2,
            min_hindi_words=2,
            min_hindi_share=0.5,
            romanized_hindi_words=frozenset({"kya", "hai", "mera"}),
        ),
        directives=DIRECTIVES,
        default_language="en",
        on_language=detected.append if detected is not None else None,
    )


async def _send(director: ReplyLanguageDirector, context: LLMContext) -> list[Any]:
    await run_test(director, frames_to_send=[LLMContextFrame(context=context)])
    return context.get_messages()


def _user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


async def test_english_turn_gets_the_english_instruction_last() -> None:
    context = LLMContext(messages=[_user("What time is check-in today?")])

    messages = await _send(_director(), context)

    assert messages[-1] == {"role": DIRECTIVE_ROLE, "content": "REPLY-IN-ENGLISH"}
    assert messages[0] == _user("What time is check-in today?")


async def test_language_follows_the_caller_turn_by_turn() -> None:
    director, detected = _director(detected := []), detected
    context = LLMContext(messages=[_user("मेरा refund कब आएगा बताइए")])

    await _send(director, context)
    context.add_message({"role": "assistant", "content": "5 से 7 working days में।"})
    context.add_message(_user("And what time is check-out?"))
    messages = await _send(director, context)

    assert detected == ["hi", "en"]
    assert messages[-1]["content"] == "REPLY-IN-ENGLISH"


async def test_only_one_instruction_is_ever_in_the_history() -> None:
    director = _director()
    context = LLMContext(messages=[_user("What time is check-in today?")])

    for text in ("मेरा refund कब आएगा बताइए", "Thanks, and the check-out time?", "ठीक है धन्यवाद"):
        await _send(director, context)
        context.add_message({"role": "assistant", "content": "..."})
        context.add_message(_user(text))
    messages = await _send(director, context)

    instructions = [m for m in messages if m.get("role") == DIRECTIVE_ROLE]
    assert instructions == [{"role": DIRECTIVE_ROLE, "content": "REPLY-IN-HINDI"}]
    assert messages[-1] == instructions[0]


async def test_request_after_a_tool_result_keeps_the_turns_language() -> None:
    director = _director()
    context = LLMContext(messages=[_user("मेरा refund कब आएगा बताइए")])
    await _send(director, context)

    # The model called a tool; the follow-up request ends with the tool result.
    context.add_message({"role": "tool", "content": '{"status": "found"}', "tool_call_id": "1"})
    messages = await _send(director, context)

    assert messages[-1]["content"] == "REPLY-IN-HINDI"


async def test_short_turn_keeps_the_conversations_language() -> None:
    director = _director()
    context = LLMContext(messages=[_user("मेरा refund कब आएगा बताइए")])
    await _send(director, context)

    context.add_message(_user("Ok."))
    messages = await _send(director, context)

    assert messages[-1]["content"] == "REPLY-IN-HINDI"


def test_default_language_must_have_an_instruction() -> None:
    with pytest.raises(ValueError, match="No reply directive"):
        ReplyLanguageDirector(
            detector=LanguageDetector(2, 2, 0.5, frozenset()),
            directives={"en": "x"},
            default_language="hi",
        )
