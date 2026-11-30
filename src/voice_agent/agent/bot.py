"""The voice agent: one streaming pipeline per call.

Run with ``python -m voice_agent.agent.bot``. Stages, in order: speech to text,
turn detection and context, reply language, language model, numeric grounding
check, text to speech.
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass
from datetime import date
from functools import cache
from typing import Any

from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.observers.base_observer import BaseObserver
from pipecat.observers.user_bot_latency_observer import LatencyBreakdown, UserBotLatencyObserver
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams

from voice_agent.agent import providers
from voice_agent.agent.call import CallResources
from voice_agent.agent.failover import LLMFailoverController
from voice_agent.agent.handoff import HandoffSink, JsonlHandoffSink
from voice_agent.agent.prompts import format_spoken_date, render_greeting, render_system_prompt
from voice_agent.agent.reply_language import ReplyLanguageDirector
from voice_agent.agent.tool_handlers import AGENT_TOOLS
from voice_agent.booking.client import BookingClient, HttpBookingClient
from voice_agent.config import (
    MissingSecretError,
    Settings,
    Tenant,
    TenantRegistry,
    get_settings,
)
from voice_agent.config.settings import LanguageConfig, LLMConfig
from voice_agent.guardrails.grounding import GroundingLedger
from voice_agent.guardrails.processor import NumericGroundingProcessor
from voice_agent.knowledge.factory import build_policy_index, build_qdrant_client
from voice_agent.knowledge.retriever import PolicyRetriever
from voice_agent.logging_setup import configure_logging, get_logger
from voice_agent.observability.turn_log import TurnEvent, TurnLog
from voice_agent.speech.language import LanguageDetector
from voice_agent.speech.normalizer import SpeechNormalizer

logger = get_logger(__name__)

# Connection-request key that selects the tenant. In production the tenant
# comes from the dialled number, never from the caller.
TENANT_BODY_KEY = "tenant_id"


@dataclass(frozen=True, slots=True)
class SharedServices:
    """Objects that are expensive to create and safe to share across calls."""

    settings: Settings
    tenants: TenantRegistry
    booking_client: BookingClient
    retriever: PolicyRetriever
    handoff_sink: HandoffSink


@cache
def shared_services() -> SharedServices:
    """Build the process-wide services once, loading the embedding model before any call."""
    settings = get_settings()
    configure_logging(settings.app.logging)
    app = settings.app

    booking_client = HttpBookingClient(
        base_url=str(app.booking_api.base_url),
        api_key=settings.secrets.require("booking_api_key"),
        timeout_seconds=app.booking_api.timeout_seconds,
        max_retries=app.booking_api.max_retries,
    )
    index = build_policy_index(app.knowledge, build_qdrant_client(app.knowledge))

    return SharedServices(
        settings=settings,
        tenants=TenantRegistry.from_file(app.tenancy.tenants_file),
        booking_client=booking_client,
        retriever=PolicyRetriever(index, app.retrieval),
        handoff_sink=JsonlHandoffSink(app.handoff.log_file),
    )


def resolve_tenant(body: Any, tenants: TenantRegistry, default_tenant_id: str) -> Tenant:
    """Pick the tenant for a call. An unknown tenant id raises; it never falls back."""
    requested = body.get(TENANT_BODY_KEY) if isinstance(body, dict) else None
    return tenants.get(str(requested) if requested else default_tenant_id)


def build_call_resources(shared: SharedServices, tenant: Tenant, call_id: str) -> CallResources:
    app = shared.settings.app
    ledger = GroundingLedger()
    # Numbers the agent may say before any tool has run.
    ledger.add_source(format_spoken_date(date.today()))
    ledger.add_source(tenant.support_hours)
    ledger.add_source(tenant.booking_reference_example)

    return CallResources(
        call_id=call_id,
        tenant=tenant,
        booking_client=shared.booking_client,
        retriever=shared.retriever,
        handoff_sink=shared.handoff_sink,
        ledger=ledger,
        turn_log=TurnLog(app.observability.turn_log_file, call_id=call_id, tenant_id=tenant.id),
        tool_timeout_seconds=app.agent.tool_timeout_seconds,
    )


def build_reply_language_director(config: LanguageConfig) -> ReplyLanguageDirector:
    return ReplyLanguageDirector(
        detector=LanguageDetector(
            min_words_to_decide=config.min_words_to_decide,
            min_hindi_words=config.min_hindi_words,
            min_hindi_share=config.min_hindi_share,
            romanized_hindi_words=config.romanized_hindi_words,
        ),
        directives=config.reply_directives,
        default_language=config.default,
    )


def build_failover(
    llm: FrameProcessor, config: LLMConfig, turn_log: TurnLog
) -> LLMFailoverController | None:
    """Return a failover controller, or None when only one model is configured."""
    if not isinstance(llm, LLMSwitcher):
        return None
    return LLMFailoverController(
        llm,
        first_output_timeout_seconds=config.first_output_timeout_seconds,
        cooldown_seconds=config.failover_cooldown_seconds,
        all_failed_message=config.all_failed_message,
        on_failover=lambda failed, replacement, reason: turn_log.write(
            TurnEvent.LLM_FAILOVER, failed=failed, now_using=replacement, reason=reason
        ),
    )


async def run_call(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    shared = shared_services()
    app = shared.settings.app
    secrets = shared.settings.secrets

    tenant = resolve_tenant(runner_args.body, shared.tenants, app.tenancy.default_tenant_id)
    call_id = runner_args.session_id or str(uuid.uuid4())
    resources = build_call_resources(shared, tenant, call_id)
    turn_log = resources.turn_log
    logger.info("call_starting", call_id=call_id, tenant_id=tenant.id)

    today = date.today()
    system_prompt = render_system_prompt(app.agent.prompt_file, tenant, today)
    greeting = render_greeting(app.agent.greeting_file, tenant, today)

    stt = providers.build_stt(app.stt, secrets, tenant.stt_keyterms)
    llm = providers.build_llm(app.llm, secrets, system_prompt)
    normalizer = (
        SpeechNormalizer(app.speech.currency_names) if app.speech.normalization_enabled else None
    )
    tts = providers.build_tts(app.tts, secrets, normalizer)

    context = LLMContext(tools=list(AGENT_TOOLS))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=providers.build_vad(app.turn_handling),
            user_turn_strategies=providers.build_turn_strategies(app.turn_handling),
        ),
    )

    stages: list[FrameProcessor] = [
        transport.input(),
        stt,
        user_aggregator,
        build_reply_language_director(app.language),
        llm,
    ]
    if app.guardrails.numeric_grounding_enabled:
        stages.append(
            NumericGroundingProcessor(
                ledger=resources.ledger,
                fallback_messages=app.guardrails.fallback_messages,
                default_language=app.guardrails.default_language,
                on_violation=lambda sentence, numbers: turn_log.write(
                    TurnEvent.GUARDRAIL_BLOCK,
                    sentence=sentence,
                    unsupported_numbers=sorted(numbers),
                ),
            )
        )
    # The assistant aggregator sits after the output transport so the history
    # records what the caller heard, including replies cut short by an interruption.
    stages += [tts, transport.output(), assistant_aggregator]

    latency_observer = UserBotLatencyObserver()
    observers: list[BaseObserver] = [latency_observer]
    failover = build_failover(llm, app.llm, turn_log)
    if failover is not None:
        observers.append(failover)

    worker = PipelineWorker(
        Pipeline(stages),
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=observers,
        app_resources=resources,
        conversation_id=call_id,
    )
    if failover is not None:
        failover.bind(worker)
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi: Any) -> None:
        # Fixed greeting spoken without a model call: immediate and identical every time.
        turn_log.write(TurnEvent.CALL_STARTED)
        await worker.queue_frames([TTSSpeakFrame(greeting)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport: BaseTransport, client: Any) -> None:
        logger.info("call_ended", call_id=call_id)
        turn_log.write(TurnEvent.CALL_ENDED)
        await runner.cancel()

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(
        aggregator: Any, strategy: Any, message: UserTurnStoppedMessage
    ) -> None:
        # The caller's words are a trusted number source, so the agent can read
        # back a reference or date the caller gave.
        if message.content:
            resources.ledger.add_source(message.content)
        turn_log.write(TurnEvent.USER_TURN, text=message.content)

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(
        aggregator: Any, message: AssistantTurnStoppedMessage
    ) -> None:
        # A tool-only response has no spoken text and is already logged as a tool call.
        if message.content and message.content.strip():
            turn_log.write(
                TurnEvent.ASSISTANT_TURN, text=message.content, interrupted=message.interrupted
            )

    @latency_observer.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(observer: Any, breakdown: LatencyBreakdown) -> None:
        turn_log.write(
            TurnEvent.LATENCY,
            total_seconds=breakdown.total_secs,
            stages=[
                {
                    "key": part.key,
                    "label": part.label,
                    "owner": part.owner,
                    "seconds": part.duration_secs,
                }
                for part in breakdown.contributions
            ],
        )
        logger.info("turn_latency", total_seconds=breakdown.total_secs)

    await runner.run()


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point Pipecat's runner calls for each new connection."""
    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
            # Pipecat's eval harness: a scripted caller with a synthesised voice.
            "eval": lambda: EvalTransportParams(audio_in_enabled=True, audio_out_enabled=True),
        },
    )
    await run_call(transport, runner_args)


def main() -> None:
    # Fail on bad configuration or a missing key before the first caller connects.
    try:
        shared_services()
    except MissingSecretError as exc:
        sys.exit(f"Cannot start: {exc}")

    from pipecat.runner.run import main as run_pipecat

    run_pipecat()


if __name__ == "__main__":
    main()
