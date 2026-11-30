"""Switch to the next language model when the active one is slow or failing.

A request with no output before a deadline, or an error from the active model,
puts that model on cool-down and re-asks the first healthy candidate. The switch
is sticky. With no healthy model left, a fixed apology is spoken.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    InterruptionWorkerFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMRunFrame,
    LLMTextFrame,
    ManuallySwitchServiceFrame,
    TTSSpeakFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyManual
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor

from voice_agent.logging_setup import get_logger

logger = get_logger(__name__)

ManualLLMSwitcher = LLMSwitcher[ServiceSwitcherStrategyManual]

# Called with (failed_model, next_model, reason) on each switch; next_model is
# None when no model is left to try.
FailoverListener = Callable[[str, str | None, str], None]

REASON_TIMEOUT = "no_output_before_deadline"
REASON_ERROR = "provider_error"

# Bound on waiting for an interruption to pass through the model; normally
# a few milliseconds.
_INTERRUPTION_WAIT_SECONDS = 1.0

# Frames that show the model has started answering.
_FIRST_OUTPUT_FRAMES = (LLMTextFrame, FunctionCallsStartedFrame, FunctionCallInProgressFrame)
# Frames that end the current request without a failure.
_REQUEST_OVER_FRAMES = (LLMFullResponseEndFrame, InterruptionFrame, CancelFrame, EndFrame)


class LLMFailoverController(BaseObserver):
    def __init__(
        self,
        switcher: ManualLLMSwitcher,
        *,
        first_output_timeout_seconds: float,
        cooldown_seconds: float,
        all_failed_message: str,
        on_failover: FailoverListener | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self._switcher = switcher
        self._models: list[FrameProcessor] = list(switcher.llms)
        self._timeout = first_output_timeout_seconds
        self._cooldown = cooldown_seconds
        self._all_failed_message = all_failed_message
        self._on_failover = on_failover
        self._clock = clock
        self._worker: PipelineWorker | None = None
        self._deadline: asyncio.Task[None] | None = None
        # Per model, the time until which it must not be used.
        self._cooling_until: dict[FrameProcessor, float] = {}
        # An observer sees a frame once per hop, so errors are de-duplicated
        # by id: one error, one switch.
        self._handled_errors: set[int] = set()
        # Set when an interruption has been seen leaving a model.
        self._interruption_passed = asyncio.Event()

    def bind(self, worker: PipelineWorker) -> None:
        """Set the worker that switch commands are queued on."""
        self._worker = worker

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame

        if isinstance(frame, LLMContextFrame) and data.destination in self._models:
            self._start_deadline(data.destination)
        elif isinstance(frame, ErrorFrame) and frame.processor in self._models:
            if frame.id not in self._handled_errors:
                self._handled_errors.add(frame.id)
                await self._fail_over(frame.processor, REASON_ERROR)
        elif data.source in self._models and isinstance(frame, _FIRST_OUTPUT_FRAMES):
            self._cancel_deadline()
        elif self._is_request_over(frame, data.source):
            self._cancel_deadline()
            if isinstance(frame, InterruptionFrame) and data.source in self._models:
                self._interruption_passed.set()

    def _is_request_over(self, frame: Frame, source: FrameProcessor) -> bool:
        if isinstance(frame, LLMFullResponseEndFrame):
            return source in self._models
        return isinstance(frame, _REQUEST_OVER_FRAMES)

    def _start_deadline(self, model: FrameProcessor) -> None:
        self._cancel_deadline()
        self._deadline = asyncio.create_task(self._expire(model))

    def _cancel_deadline(self) -> None:
        if self._deadline is not None and not self._deadline.done():
            self._deadline.cancel()
        self._deadline = None

    async def _expire(self, model: FrameProcessor) -> None:
        await asyncio.sleep(self._timeout)
        self._deadline = None
        await self._fail_over(model, REASON_TIMEOUT)

    async def _fail_over(self, failed: FrameProcessor, reason: str) -> None:
        if self._worker is None:
            raise RuntimeError("LLMFailoverController.bind() was not called")
        if failed is not self._switcher.active_llm:
            # Late failure from a model the call has already left.
            return

        self._cancel_deadline()
        self._cooling_until[failed] = self._clock() + self._cooldown
        replacement = self._first_healthy()
        logger.warning(
            "llm_failover",
            failed=failed.name,
            now_using=replacement.name if replacement else None,
            reason=reason,
        )
        if self._on_failover is not None:
            self._on_failover(failed.name, replacement.name if replacement else None, reason)

        if replacement is None:
            await self._worker.queue_frames([TTSSpeakFrame(self._all_failed_message)])
            return

        if reason == REASON_TIMEOUT:
            await self._interrupt_slow_request()
        await self._worker.queue_frames(
            [ManuallySwitchServiceFrame(service=replacement), LLMRunFrame()]
        )

    async def _interrupt_slow_request(self) -> None:
        """Cancel the request that missed its deadline and wait until it is gone.

        Otherwise the late answer could be spoken as well as the new one. The
        retry must follow the interruption, which clears frames still in flight.
        """
        if self._worker is None:
            return
        self._interruption_passed.clear()
        await self._worker.queue_frames([InterruptionWorkerFrame()])
        try:
            async with asyncio.timeout(_INTERRUPTION_WAIT_SECONDS):
                await self._interruption_passed.wait()
        except TimeoutError:
            logger.warning("llm_failover_interruption_not_observed")

    def _first_healthy(self) -> FrameProcessor | None:
        """The first model in configured order that is not on cool-down."""
        now = self._clock()
        for model in self._models:
            if self._cooling_until.get(model, 0.0) <= now:
                return model
        return None
