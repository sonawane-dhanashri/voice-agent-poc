"""The failover controller, driven with the frame events an observer receives."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, cast

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    InterruptionWorkerFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMRunFrame,
    LLMTextFrame,
    ManuallySwitchServiceFrame,
    TTSSpeakFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.agent.failover import (
    REASON_ERROR,
    REASON_TIMEOUT,
    LLMFailoverController,
    ManualLLMSwitcher,
)

TIMEOUT = 0.05
COOLDOWN = 60.0
APOLOGY = "Sorry, please hold."


class FakeModel(FrameProcessor):
    pass


class FakeSwitcher:
    def __init__(self, models: list[FakeModel]) -> None:
        self.llms = models
        self.active_llm = models[0]


class FakeWorker:
    """Records what the controller queues and applies switches like the pipeline would."""

    def __init__(self, switcher: FakeSwitcher) -> None:
        self._switcher = switcher
        self.queued: list[Frame] = []
        self.on_interruption: Callable[[], Awaitable[None]] | None = None

    async def queue_frames(self, frames: list[Frame]) -> None:
        self.queued.extend(frames)
        for frame in frames:
            if isinstance(frame, ManuallySwitchServiceFrame):
                self._switcher.active_llm = cast(FakeModel, frame.service)
            elif isinstance(frame, InterruptionWorkerFrame) and self.on_interruption:
                # The real pipeline carries the interruption through the model.
                await self.on_interruption()


class Harness:
    def __init__(self, model_count: int = 3) -> None:
        self.models = [FakeModel(name=f"model-{i}") for i in range(model_count)]
        self.switcher = FakeSwitcher(self.models)
        self.worker = FakeWorker(self.switcher)
        self.now = 1000.0
        self.failovers: list[tuple[str, str | None, str]] = []
        self.controller = LLMFailoverController(
            cast(ManualLLMSwitcher, self.switcher),
            first_output_timeout_seconds=TIMEOUT,
            cooldown_seconds=COOLDOWN,
            all_failed_message=APOLOGY,
            on_failover=lambda failed, new, reason: self.failovers.append((failed, new, reason)),
            clock=lambda: self.now,
        )
        self.controller.bind(cast(Any, self.worker))
        self.worker.on_interruption = self._interruption_passes_through_model
        self._upstream = FrameProcessor(name="upstream")
        self._downstream = FrameProcessor(name="downstream")

    async def _push(
        self, frame: Frame, source: FrameProcessor, destination: FrameProcessor
    ) -> None:
        await self.controller.on_push_frame(
            FramePushed(
                source=source,
                destination=destination,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )

    async def _interruption_passes_through_model(self) -> None:
        await self._push(InterruptionFrame(), self.switcher.active_llm, self._downstream)

    async def ask(self, model: FakeModel) -> None:
        await self._push(LLMContextFrame(context=LLMContext()), self._upstream, model)

    async def answer(self, model: FakeModel) -> None:
        await self._push(LLMTextFrame("Hello"), model, self._downstream)
        await self._push(LLMFullResponseEndFrame(), model, self._downstream)

    async def error(self, model: FakeModel, hops: int = 1) -> None:
        frame = ErrorFrame(error="rate limited")
        frame.processor = model
        for _ in range(hops):
            await self._push(frame, model, self._upstream)

    def switches(self) -> list[str]:
        return [
            frame.service.name
            for frame in self.worker.queued
            if isinstance(frame, ManuallySwitchServiceFrame)
        ]

    def count(self, frame_type: type[Frame]) -> int:
        return sum(isinstance(frame, frame_type) for frame in self.worker.queued)


async def test_model_that_answers_in_time_is_left_alone() -> None:
    h = Harness()

    await h.ask(h.models[0])
    await h.answer(h.models[0])
    await asyncio.sleep(TIMEOUT * 3)

    assert h.worker.queued == []
    assert h.failovers == []


async def test_silent_model_is_replaced_and_the_question_is_asked_again() -> None:
    h = Harness()

    await h.ask(h.models[0])
    await asyncio.sleep(TIMEOUT * 3)

    assert h.switches() == ["model-1"]
    assert h.count(LLMRunFrame) == 1
    assert h.failovers == [("model-0", "model-1", REASON_TIMEOUT)]
    # Interrupt first, then re-ask; otherwise the caller can hear two answers or none.
    assert [type(frame) for frame in h.worker.queued] == [
        InterruptionWorkerFrame,
        ManuallySwitchServiceFrame,
        LLMRunFrame,
    ]


async def test_error_from_the_active_model_switches_immediately() -> None:
    h = Harness()

    await h.ask(h.models[0])
    await h.error(h.models[0])

    assert h.switches() == ["model-1"]
    assert h.failovers == [("model-0", "model-1", REASON_ERROR)]
    assert h.count(InterruptionWorkerFrame) == 0


async def test_one_error_seen_at_several_hops_causes_one_switch() -> None:
    """An observer sees the same frame once per hop."""
    h = Harness()

    await h.ask(h.models[0])
    await h.error(h.models[0], hops=4)

    assert h.switches() == ["model-1"]
    assert h.count(LLMRunFrame) == 1


async def test_error_after_the_deadline_already_switched_is_ignored() -> None:
    h = Harness()

    await h.ask(h.models[0])
    await asyncio.sleep(TIMEOUT * 3)  # deadline moves the call to model-1
    await h.error(h.models[0])  # the abandoned request finally fails

    assert h.switches() == ["model-1"]


async def test_a_failed_model_is_not_retried_during_its_cooldown() -> None:
    """The call must not bounce back to a model that has only now failed."""
    h = Harness()

    await h.ask(h.models[0])
    await h.error(h.models[0])
    await h.ask(h.models[1])
    await h.error(h.models[1])

    assert h.switches() == ["model-1", "model-2"]


async def test_when_no_model_is_healthy_an_apology_is_spoken_once() -> None:
    h = Harness(model_count=2)

    await h.ask(h.models[0])
    await h.error(h.models[0])
    await h.ask(h.models[1])
    await h.error(h.models[1])

    assert h.switches() == ["model-1"]
    apologies = [f for f in h.worker.queued if isinstance(f, TTSSpeakFrame)]
    assert [f.text for f in apologies] == [APOLOGY]
    assert h.failovers[-1] == ("model-1", None, REASON_ERROR)


async def test_a_model_becomes_eligible_again_after_its_cooldown() -> None:
    h = Harness(model_count=2)

    await h.ask(h.models[0])
    await h.error(h.models[0])  # now on model-1
    h.now += COOLDOWN + 1
    await h.ask(h.models[1])
    await h.error(h.models[1])

    assert h.switches() == ["model-1", "model-0"]


async def test_the_switch_is_sticky_while_the_fallback_is_healthy() -> None:
    h = Harness()

    await h.ask(h.models[0])
    await h.error(h.models[0])
    h.now += COOLDOWN + 1
    await h.ask(h.models[1])
    await h.answer(h.models[1])
    await asyncio.sleep(TIMEOUT * 3)

    assert h.switches() == ["model-1"]


async def test_unbound_controller_fails_loudly() -> None:
    models = [FakeModel(name="a"), FakeModel(name="b")]
    controller = LLMFailoverController(
        cast(ManualLLMSwitcher, FakeSwitcher(models)),
        first_output_timeout_seconds=TIMEOUT,
        cooldown_seconds=COOLDOWN,
        all_failed_message=APOLOGY,
    )
    frame = ErrorFrame(error="boom")
    frame.processor = models[0]

    with pytest.raises(RuntimeError, match="bind"):
        await controller.on_push_frame(
            FramePushed(
                source=models[0],
                destination=FrameProcessor(name="x"),
                frame=frame,
                direction=FrameDirection.UPSTREAM,
                timestamp=0,
            )
        )
