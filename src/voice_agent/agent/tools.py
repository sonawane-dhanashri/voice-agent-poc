"""The agent's tools: booking lookup, policy search and human handoff.

Each tool returns a dictionary with a ``status`` field. Failures are return
values, not exceptions; nothing here raises to the pipeline. Every result is
added to the call's grounding ledger.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from voice_agent.agent.call import CallResources
from voice_agent.agent.handoff import HandoffRequest
from voice_agent.agent.prompts import format_spoken_date
from voice_agent.booking.client import BookingNotFoundError, BookingServiceError
from voice_agent.booking.models import Booking
from voice_agent.booking.reference import matches_pattern, normalize_reference
from voice_agent.logging_setup import get_logger
from voice_agent.observability.turn_log import TurnEvent

logger = get_logger(__name__)

ToolResult = dict[str, Any]


class ToolStatus(StrEnum):
    FOUND = "found"
    NOT_FOUND = "not_found"
    INVALID_REFERENCE = "invalid_reference"
    NO_RELEVANT_POLICY = "no_relevant_policy"
    UNAVAILABLE = "unavailable"
    TRANSFER_STARTED = "transfer_started"


# --- Tool logic --------------------------------------------------------------
# Plain functions of (resources, arguments) with no framework types.


async def lookup_booking(
    resources: CallResources, booking_reference: str, guest_last_name: str
) -> ToolResult:
    tenant = resources.tenant
    reference = normalize_reference(booking_reference)

    if not matches_pattern(reference, tenant.booking_reference_pattern):
        # A reference of the wrong shape was almost certainly misheard; skip a
        # lookup that cannot succeed.
        return {
            "status": ToolStatus.INVALID_REFERENCE,
            "heard": reference,
            "expected_format_example": tenant.booking_reference_example,
            "guidance": "Ask the caller to repeat the reference one character at a time.",
        }

    try:
        booking = await resources.booking_client.lookup(tenant.id, reference, guest_last_name)
    except BookingNotFoundError:
        resources.state.failed_lookup_attempts += 1
        return {
            "status": ToolStatus.NOT_FOUND,
            "failed_attempts": resources.state.failed_lookup_attempts,
            "guidance": (
                "No booking matches this reference and surname together. Do not say "
                "which one was wrong. Ask the caller to repeat both."
            ),
        }
    except BookingServiceError as exc:
        logger.error("booking_lookup_unavailable", error=str(exc))
        return _unavailable("The booking system cannot be reached right now.")

    resources.state.verified_booking_reference = booking.reference
    return {"status": ToolStatus.FOUND, "booking": _describe_booking(booking, resources)}


async def search_policies(resources: CallResources, query: str) -> ToolResult:
    result = await resources.retriever.retrieve(resources.tenant.id, query)
    if not result.is_confident:
        return {
            "status": ToolStatus.NO_RELEVANT_POLICY,
            "guidance": (
                "The policy documents do not cover this. Say you do not have that "
                "information and offer a support agent. Do not answer from memory."
            ),
        }
    return {
        "status": ToolStatus.FOUND,
        "passages": [
            {
                "document": chunk.document_title,
                "section": chunk.section_title,
                "text": chunk.text,
            }
            for chunk in result.chunks
        ],
    }


async def transfer_to_human(resources: CallResources, reason: str, summary: str) -> ToolResult:
    await resources.handoff_sink.submit(
        HandoffRequest(
            call_id=resources.call_id,
            tenant_id=resources.tenant.id,
            reason=reason,
            summary=summary,
            booking_reference=resources.state.verified_booking_reference,
        )
    )
    resources.turn_log.write(TurnEvent.HANDOFF, reason=reason, summary=summary)
    return {
        "status": ToolStatus.TRANSFER_STARTED,
        "support_hours": resources.tenant.support_hours,
        "guidance": (
            "The request and summary have been passed to the support team. Tell the "
            "caller a support agent will join the call shortly and already has the "
            "details. You do not know whether an agent has joined yet: never say one "
            "is on the line, and never speak for the agent."
        ),
    }


def _describe_booking(booking: Booking, resources: CallResources) -> ToolResult:
    """Booking facts in spoken form.

    Dates are written out ("30 November 2026") so the model repeats them as
    given; reformatting an ISO date is where day and month get swapped.
    """
    free_cancellation_until = booking.free_cancellation_until
    return {
        "reference": booking.reference,
        "guest_name": f"{booking.guest_first_name} {booking.guest_last_name}",
        "hotel": booking.hotel_name,
        "city": booking.city,
        "check_in": format_spoken_date(booking.check_in),
        "check_out": format_spoken_date(booking.check_out),
        "nights": booking.nights,
        "days_until_check_in": (booking.check_in - resources.today()).days,
        "room_type": booking.room_type,
        "guests": booking.guests,
        "status": booking.status.value.replace("_", " "),
        "rate_type": booking.rate_type.value.replace("_", " "),
        "total_amount": f"{booking.total_amount.normalize():f} {booking.currency}",
        "free_cancellation_until": (
            format_spoken_date(free_cancellation_until) if free_cancellation_until else None
        ),
        "hotel_confirmation_number": booking.hotel_confirmation_number,
    }


def _unavailable(detail: str) -> ToolResult:
    return {
        "status": ToolStatus.UNAVAILABLE,
        "detail": detail,
        "guidance": "Say you cannot check this right now and offer a support agent.",
    }


# --- Execution wrapper -------------------------------------------------------


async def run_tool(
    resources: CallResources,
    name: str,
    arguments: dict[str, Any],
    operation: Callable[[], Awaitable[ToolResult]],
) -> ToolResult:
    """Run a tool with a time limit, log it and ground its numbers.

    A timeout or unexpected error is reported to the model as unavailable.
    """
    started = time.perf_counter()
    try:
        async with asyncio.timeout(resources.tool_timeout_seconds):
            result = await operation()
    except TimeoutError:
        logger.error("tool_timed_out", tool=name, timeout=resources.tool_timeout_seconds)
        result = _unavailable("The request took too long.")
    except Exception:
        logger.exception("tool_failed", tool=name)
        result = _unavailable("An unexpected error occurred.")

    resources.ledger.add_source(json.dumps(result, ensure_ascii=False, default=str))
    resources.turn_log.write(
        TurnEvent.TOOL_CALL,
        tool=name,
        arguments=arguments,
        status=str(result["status"]),
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    return result
