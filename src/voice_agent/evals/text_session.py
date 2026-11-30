"""Talk to the agent in text, without audio.

A ``TextSession`` runs the same prompt, model, tools and numeric guardrail as a
voice call, with typed turns in place of speech. It uses the real services, so
it needs API keys, the booking service and Qdrant.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

from pipecat.frames.frames import (
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.agent import providers
from voice_agent.agent.bot import (
    SharedServices,
    build_call_resources,
    build_failover,
    build_reply_language_director,
)
from voice_agent.agent.prompts import render_system_prompt
from voice_agent.agent.tool_handlers import AGENT_TOOLS
from voice_agent.guardrails.processor import NumericGroundingProcessor
from voice_agent.observability.turn_log import TurnEvent, TurnLog


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    tool: str
    status: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    user_text: str
    reply: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    # Sentences the numeric guardrail stopped during this turn.
    guardrail_blocks: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def called(self, tool: str) -> bool:
        return any(call.tool == tool for call in self.tool_calls)

    def statuses(self, tool: str) -> list[str]:
        return [call.status for call in self.tool_calls if call.tool == tool]


class _ReplyCollector(FrameProcessor):
    """Gathers what the agent says in a turn and reports when the turn is over.

    One caller turn can span several model responses (filler, tool call, answer,
    a retry on another model). The turn ends when a response with text ends and
    no tool call is running; everything said is joined into one reply.
    """

    def __init__(self) -> None:
        super().__init__()
        self.replies: asyncio.Queue[str] = asyncio.Queue()
        self._spoken: list[str] = []
        self._current = ""
        self._tools_running = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, FunctionCallsStartedFrame):
            self._tools_running += len(frame.function_calls)
        elif isinstance(frame, FunctionCallResultFrame | FunctionCallCancelFrame):
            self._tools_running = max(0, self._tools_running - 1)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._current = ""
        elif isinstance(frame, LLMTextFrame):
            self._current += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame):
            said_something = bool(self._current.strip())
            if said_something:
                self._spoken.append(self._current.strip())
            self._current = ""
            # A response with no text is a tool call or a request about to be
            # retried on another model: the turn continues.
            if said_something and self._tools_running == 0:
                self.replies.put_nowait(" ".join(self._spoken))
                self._spoken = []
        await self.push_frame(frame, direction)


class TextSession:
    def __init__(
        self, shared: SharedServices, tenant_id: str, *, turn_timeout_seconds: float
    ) -> None:
        self._shared = shared
        self._tenant = shared.tenants.get(tenant_id)
        self._turn_timeout = turn_timeout_seconds
        self._events_file = Path(tempfile.mkdtemp(prefix="text-session-")) / "turns.jsonl"
        self._events_read = 0
        self._collector = _ReplyCollector()
        self._runner: WorkerRunner | None = None
        self._worker: PipelineWorker | None = None
        self._run_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> TextSession:
        app = self._shared.settings.app
        call_id = f"text-{uuid.uuid4().hex[:8]}"
        resources = build_call_resources(self._shared, self._tenant, call_id)
        # Session events go to a temporary file, apart from real call logs.
        turn_log = TurnLog(self._events_file, call_id=call_id, tenant_id=self._tenant.id)
        self._resources = replace(resources, turn_log=turn_log)

        llm = providers.build_llm(
            app.llm,
            self._shared.settings.secrets,
            render_system_prompt(app.agent.prompt_file, self._tenant, date.today()),
        )
        context = LLMContext(tools=list(AGENT_TOOLS))
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
        guardrail = NumericGroundingProcessor(
            ledger=self._resources.ledger,
            fallback_messages=app.guardrails.fallback_messages,
            default_language=app.guardrails.default_language,
            on_violation=lambda sentence, numbers: turn_log.write(
                TurnEvent.GUARDRAIL_BLOCK, sentence=sentence, unsupported_numbers=sorted(numbers)
            ),
        )

        failover = build_failover(llm, app.llm, turn_log)
        self._worker = PipelineWorker(
            Pipeline(
                [
                    user_aggregator,
                    build_reply_language_director(app.language),
                    llm,
                    guardrail,
                    self._collector,
                    assistant_aggregator,
                ]
            ),
            params=PipelineParams(enable_metrics=False),
            observers=[failover] if failover is not None else [],
            app_resources=self._resources,
            conversation_id=call_id,
            idle_timeout_secs=None,
        )
        if failover is not None:
            failover.bind(self._worker)
        self._runner = WorkerRunner(handle_sigint=False)
        await self._runner.add_workers(self._worker)
        self._run_task = asyncio.create_task(self._runner.run())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._runner is not None:
            await self._runner.cancel()
        if self._run_task is not None:
            await asyncio.gather(self._run_task, return_exceptions=True)

    async def say(self, text: str) -> TurnOutcome:
        """Send one caller turn and wait for the agent's reply."""
        if self._worker is None:
            raise RuntimeError("Use TextSession as an async context manager")

        # In a voice call the user aggregator does this when the turn ends.
        self._resources.ledger.add_source(text)
        started = time.perf_counter()
        await self._worker.queue_frames(
            [LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)]
        )
        async with asyncio.timeout(self._turn_timeout):
            reply = await self._collector.replies.get()
        seconds = time.perf_counter() - started

        events = self._new_events()
        return TurnOutcome(
            user_text=text,
            reply=reply,
            tool_calls=[
                ToolCallRecord(
                    tool=str(event["tool"]),
                    status=str(event["status"]),
                    arguments=dict(event.get("arguments") or {}),
                )
                for event in events
                if event["event"] == TurnEvent.TOOL_CALL.value
            ],
            guardrail_blocks=[
                str(event["sentence"])
                for event in events
                if event["event"] == TurnEvent.GUARDRAIL_BLOCK.value
            ],
            seconds=seconds,
        )

    def _new_events(self) -> list[dict[str, Any]]:
        if not self._events_file.is_file():
            return []
        lines = self._events_file.read_text(encoding="utf-8").splitlines()
        new, self._events_read = lines[self._events_read :], len(lines)
        return [json.loads(line) for line in new]
