"""Tell the model, on every turn, which language to reply in.

A system-prompt rule alone did not hold across models. This stage detects the
language of the caller's latest turn in code and appends a one-line instruction
to the end of the conversation, replacing the previous turn's instruction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.logging_setup import get_logger
from voice_agent.speech.language import LanguageDetector

logger = get_logger(__name__)

USER_ROLE = "user"
DIRECTIVE_ROLE = "system"

LanguageListener = Callable[[str], None]


class ReplyLanguageDirector(FrameProcessor):
    def __init__(
        self,
        *,
        detector: LanguageDetector,
        directives: Mapping[str, str],
        default_language: str,
        on_language: LanguageListener | None = None,
    ) -> None:
        super().__init__()
        if default_language not in directives:
            raise ValueError(f"No reply directive configured for {default_language!r}")
        self._detector = detector
        self._directives = directives
        self._language = default_language
        self._on_language = on_language
        self._directive_texts = frozenset(directives.values())

    @property
    def language(self) -> str:
        return self._language

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._direct(frame.context)
        await self.push_frame(frame, direction)

    def _direct(self, context: LLMContext) -> None:
        messages: list[Any] = [m for m in context.get_messages() if not self._is_directive(m)]

        # Only a request ending in a caller message is a new turn; one that
        # follows a tool result keeps the language already decided.
        caller_text = _text_of_last_message_if_from_caller(messages)
        if caller_text is not None:
            detected = self._detector.detect(caller_text, previous=self._language)
            if detected != self._language:
                logger.info("reply_language_changed", previous=self._language, now=detected)
            self._language = detected
            if self._on_language is not None:
                self._on_language(detected)

        directive = self._directives.get(self._language)
        if directive is not None:
            messages.append({"role": DIRECTIVE_ROLE, "content": directive})
        context.set_messages(messages)

    def _is_directive(self, message: Any) -> bool:
        return (
            isinstance(message, dict)
            and message.get("role") == DIRECTIVE_ROLE
            and message.get("content") in self._directive_texts
        )


def _text_of_last_message_if_from_caller(messages: list[Any]) -> str | None:
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != USER_ROLE:
        return None
    content = last.get("content")
    return content if isinstance(content, str) else None
