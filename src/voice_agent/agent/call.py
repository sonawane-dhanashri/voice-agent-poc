"""Per-call dependencies and state, bundled for tools and pipeline stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from voice_agent.agent.handoff import HandoffSink
from voice_agent.booking.client import BookingClient
from voice_agent.config.tenants import Tenant
from voice_agent.guardrails.grounding import GroundingLedger
from voice_agent.knowledge.retriever import PolicyRetriever
from voice_agent.observability.turn_log import TurnLog


@dataclass(slots=True)
class CallState:
    """Facts established during the call. The only mutable part of a call."""

    # Reference of the booking the caller has been verified against, if any.
    verified_booking_reference: str | None = None
    failed_lookup_attempts: int = 0


@dataclass(frozen=True, slots=True)
class CallResources:
    """Dependencies and state for one call, passed to tools through the pipeline.

    No globals: tools are tested with fakes and no call sees another's state.
    """

    call_id: str
    tenant: Tenant
    booking_client: BookingClient
    retriever: PolicyRetriever
    handoff_sink: HandoffSink
    ledger: GroundingLedger
    turn_log: TurnLog
    tool_timeout_seconds: float
    today: Callable[[], date] = date.today
    state: CallState = field(default_factory=CallState)
