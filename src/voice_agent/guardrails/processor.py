"""Pipeline stage that applies the numeric grounding check before speech.

Tokens are held until a sentence is complete, then checked and released. A
sentence with an unsupported number drops the rest of the reply and a fixed
message is spoken instead, because what follows a wrong fact usually builds on it.
"""

from __future__ import annotations

from collections.abc import Callable

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.string import match_endofsentence

from voice_agent.guardrails.grounding import GroundingLedger
from voice_agent.logging_setup import get_logger

logger = get_logger(__name__)

# Called with (blocked_sentence, unsupported_numbers) when a reply is stopped.
ViolationHandler = Callable[[str, set[str]], None]

_DEVANAGARI_START = "ऀ"
_DEVANAGARI_END = "ॿ"
HINDI = "hi"


def detect_language(text: str, default: str) -> str:
    """Return ``"hi"`` if the text contains Devanagari script, else ``default``."""
    if any(_DEVANAGARI_START <= ch <= _DEVANAGARI_END for ch in text):
        return HINDI
    return default


class NumericGroundingProcessor(FrameProcessor):
    def __init__(
        self,
        *,
        ledger: GroundingLedger,
        fallback_messages: dict[str, str],
        default_language: str,
        on_violation: ViolationHandler | None = None,
    ) -> None:
        super().__init__()
        self._ledger = ledger
        self._fallback_messages = fallback_messages
        self._default_language = default_language
        self._on_violation = on_violation
        self._pending = ""  # Text received but not yet a complete sentence.
        self._spoken = ""  # Text of this reply already passed on.
        self._blocked = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._handle_text(frame.text)
            return

        if isinstance(frame, LLMFullResponseStartFrame | InterruptionFrame):
            # New reply or interruption: discard any partial sentence.
            self._reset()
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._flush()
            self._reset()

        await self.push_frame(frame, direction)

    async def _handle_text(self, text: str) -> None:
        if self._blocked:
            return
        self._pending += text

        while not self._blocked:
            end = match_endofsentence(self._pending)
            if not end:
                return
            sentence, self._pending = self._pending[:end], self._pending[end:]
            await self._release(sentence)

    async def _flush(self) -> None:
        """Check the remainder when a reply ends without final punctuation."""
        if self._pending and not self._blocked:
            remainder, self._pending = self._pending, ""
            await self._release(remainder)

    async def _release(self, sentence: str) -> None:
        unsupported = self._ledger.unsupported_numbers(sentence)
        if not unsupported:
            self._spoken += sentence
            await self.push_frame(LLMTextFrame(sentence))
            return

        self._blocked = True
        self._pending = ""
        logger.warning(
            "guardrail_blocked_sentence",
            unsupported_numbers=sorted(unsupported),
            sentence=sentence.strip(),
        )
        if self._on_violation is not None:
            self._on_violation(sentence.strip(), unsupported)

        language = detect_language(self._spoken + sentence, self._default_language)
        message = self._fallback_messages.get(
            language, self._fallback_messages[self._default_language]
        )
        # Leading space separates the message from a sentence already sent.
        await self.push_frame(LLMTextFrame(f" {message}" if self._spoken else message))

    def _reset(self) -> None:
        self._pending = ""
        self._spoken = ""
        self._blocked = False
