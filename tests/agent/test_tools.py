from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from tests.conftest import TENANT_A
from tests.knowledge.fakes import FakeEmbedder
from voice_agent.agent import tools
from voice_agent.agent.call import CallResources
from voice_agent.agent.handoff import HandoffRequest
from voice_agent.agent.tools import ToolStatus
from voice_agent.booking.client import BookingNotFoundError, BookingServiceError
from voice_agent.booking.models import Booking
from voice_agent.config.settings import RetrievalConfig
from voice_agent.config.tenants import Tenant
from voice_agent.guardrails.grounding import GroundingLedger
from voice_agent.knowledge.chunking import chunk_document
from voice_agent.knowledge.index import PolicyIndex
from voice_agent.knowledge.retriever import PolicyRetriever
from voice_agent.observability.turn_log import TurnLog

TODAY = date(2027, 1, 7)
POLICY = "# Refunds\n\n## Refund timelines\n\nCard refunds take 5 to 7 working days.\n"


class FakeBookingClient:
    def __init__(self, booking: Booking | None = None, error: Exception | None = None) -> None:
        self._booking = booking
        self._error = error
        self.calls: list[tuple[str, str, str]] = []
        self.delay_seconds = 0.0

    async def lookup(self, tenant_id: str, reference: str, guest_last_name: str) -> Booking:
        self.calls.append((tenant_id, reference, guest_last_name))
        await asyncio.sleep(self.delay_seconds)
        if self._error is not None:
            raise self._error
        if self._booking is None:
            raise BookingNotFoundError(reference)
        return self._booking


class RecordingHandoffSink:
    def __init__(self) -> None:
        self.requests: list[HandoffRequest] = []

    async def submit(self, request: HandoffRequest) -> None:
        self.requests.append(request)


@pytest.fixture
def tenant() -> Tenant:
    return Tenant(
        id=TENANT_A,
        display_name="Skyline Travels",
        agent_name="Asha",
        agent_gender="female",
        booking_reference_pattern="^SK[0-9]{5}$",
        booking_reference_example="SK-48213",
        support_hours="9 AM to 9 PM IST",
    )


@pytest.fixture
async def retriever() -> AsyncIterator[PolicyRetriever]:
    client = AsyncQdrantClient(location=":memory:")
    index = PolicyIndex(client, "tools_test", FakeEmbedder())
    await index.rebuild(chunk_document(POLICY, tenant_id=TENANT_A, source="r.md", max_chars=900))
    yield PolicyRetriever(index, RetrievalConfig(top_k=3, prefetch_limit=10, min_dense_score=0.2))
    await client.close()


def _resources(
    tmp_path: Path,
    tenant: Tenant,
    retriever: PolicyRetriever,
    booking_client: FakeBookingClient,
    handoff_sink: RecordingHandoffSink | None = None,
    tool_timeout_seconds: float = 2.0,
) -> CallResources:
    return CallResources(
        call_id="call-1",
        tenant=tenant,
        booking_client=booking_client,
        retriever=retriever,
        handoff_sink=handoff_sink or RecordingHandoffSink(),
        ledger=GroundingLedger(),
        turn_log=TurnLog(tmp_path / "turns.jsonl", call_id="call-1", tenant_id=tenant.id),
        tool_timeout_seconds=tool_timeout_seconds,
        today=lambda: TODAY,
    )


def _logged_events(tmp_path: Path) -> list[dict[str, object]]:
    lines = (tmp_path / "turns.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# --- lookup_booking ----------------------------------------------------------


async def test_lookup_returns_spoken_friendly_booking_facts(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever, booking: Booking
) -> None:
    client = FakeBookingClient(booking)
    resources = _resources(tmp_path, tenant, retriever, client)

    result = await tools.lookup_booking(resources, "s k 4 8 2 1 3", "Sharma")

    assert result["status"] == ToolStatus.FOUND
    assert client.calls == [(TENANT_A, "SK48213", "Sharma")]
    facts = result["booking"]
    assert facts["check_in"] == "10 January 2027"
    assert facts["check_out"] == "12 January 2027"
    assert facts["nights"] == 2
    assert facts["days_until_check_in"] == 3
    assert facts["total_amount"] == "38500 INR"
    assert facts["free_cancellation_until"] == "8 January 2027"
    assert facts["status"] == "confirmed"
    assert resources.state.verified_booking_reference == "SK48213"


async def test_reference_of_the_wrong_shape_never_reaches_the_booking_system(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever, booking: Booking
) -> None:
    client = FakeBookingClient(booking)
    resources = _resources(tmp_path, tenant, retriever, client)

    result = await tools.lookup_booking(resources, "BW-770152", "Sharma")

    assert result["status"] == ToolStatus.INVALID_REFERENCE
    assert result["expected_format_example"] == "SK-48213"
    assert client.calls == []


async def test_not_found_does_not_reveal_which_detail_was_wrong(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever
) -> None:
    resources = _resources(tmp_path, tenant, retriever, FakeBookingClient(booking=None))

    first = await tools.lookup_booking(resources, "SK-48213", "Mehta")
    second = await tools.lookup_booking(resources, "SK-48213", "Mehta")

    assert first["status"] == second["status"] == ToolStatus.NOT_FOUND
    assert (first["failed_attempts"], second["failed_attempts"]) == (1, 2)
    assert "Do not say which one was wrong" in first["guidance"]
    assert resources.state.verified_booking_reference is None


async def test_booking_system_outage_is_unavailable_not_not_found(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever
) -> None:
    client = FakeBookingClient(error=BookingServiceError("down"))
    resources = _resources(tmp_path, tenant, retriever, client)

    result = await tools.lookup_booking(resources, "SK-48213", "Sharma")

    assert result["status"] == ToolStatus.UNAVAILABLE
    assert resources.state.failed_lookup_attempts == 0


# --- search_policies ---------------------------------------------------------


async def test_policy_search_returns_passages(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever
) -> None:
    resources = _resources(tmp_path, tenant, retriever, FakeBookingClient())

    result = await tools.search_policies(resources, "card refunds working days")

    assert result["status"] == ToolStatus.FOUND
    assert result["passages"][0]["section"] == "Refund timelines"
    assert "5 to 7 working days" in result["passages"][0]["text"]


async def test_policy_search_with_nothing_relevant_returns_no_text(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever
) -> None:
    resources = _resources(tmp_path, tenant, retriever, FakeBookingClient())

    result = await tools.search_policies(resources, "helicopter parking")

    assert result["status"] == ToolStatus.NO_RELEVANT_POLICY
    assert "passages" not in result


# --- transfer_to_human -------------------------------------------------------


async def test_transfer_records_the_handoff_with_the_verified_booking(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever, booking: Booking
) -> None:
    sink = RecordingHandoffSink()
    resources = _resources(tmp_path, tenant, retriever, FakeBookingClient(booking), sink)
    await tools.lookup_booking(resources, "SK-48213", "Sharma")

    result = await tools.transfer_to_human(resources, "wants to cancel", "Refundable booking.")

    assert result["status"] == ToolStatus.TRANSFER_STARTED
    assert sink.requests == [
        HandoffRequest(
            call_id="call-1",
            tenant_id=TENANT_A,
            reason="wants to cancel",
            summary="Refundable booking.",
            booking_reference="SK48213",
        )
    ]


# --- run_tool ----------------------------------------------------------------


async def test_run_tool_grounds_the_result_and_logs_the_call(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever, booking: Booking
) -> None:
    resources = _resources(tmp_path, tenant, retriever, FakeBookingClient(booking))

    await tools.run_tool(
        resources,
        "lookup_booking",
        {"booking_reference": "SK-48213"},
        lambda: tools.lookup_booking(resources, "SK-48213", "Sharma"),
    )

    assert resources.ledger.unsupported_numbers("Check-in is 10 January 2027.") == set()
    assert resources.ledger.unsupported_numbers("Check-in is 11 January 2027.") == {"11"}
    event = _logged_events(tmp_path)[-1]
    assert (event["event"], event["tool"], event["status"]) == (
        "tool_call",
        "lookup_booking",
        "found",
    )
    assert "Sharma" not in json.dumps(event)


async def test_run_tool_reports_a_slow_tool_as_unavailable(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever, booking: Booking
) -> None:
    client = FakeBookingClient(booking)
    client.delay_seconds = 1.0
    resources = _resources(tmp_path, tenant, retriever, client, tool_timeout_seconds=0.05)

    result = await tools.run_tool(
        resources,
        "lookup_booking",
        {},
        lambda: tools.lookup_booking(resources, "SK-48213", "Sharma"),
    )

    assert result["status"] == ToolStatus.UNAVAILABLE
    assert _logged_events(tmp_path)[-1]["status"] == "unavailable"


async def test_run_tool_turns_an_unexpected_error_into_unavailable(
    tmp_path: Path, tenant: Tenant, retriever: PolicyRetriever
) -> None:
    resources = _resources(tmp_path, tenant, retriever, FakeBookingClient())

    async def broken() -> tools.ToolResult:
        raise RuntimeError("bug")

    result = await tools.run_tool(resources, "search_policies", {}, broken)

    assert result["status"] == ToolStatus.UNAVAILABLE
