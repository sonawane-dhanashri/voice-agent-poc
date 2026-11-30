"""The thin adapters between Pipecat's tool-call parameters and the tool logic."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pipecat.services.llm_service import FunctionCallParams

from voice_agent.agent import tool_handlers
from voice_agent.agent.call import CallResources
from voice_agent.agent.handoff import JsonlHandoffSink
from voice_agent.config.tenants import Tenant
from voice_agent.guardrails.grounding import GroundingLedger
from voice_agent.observability.turn_log import TurnLog


def _params(app_resources: Any, delivered: list[Any] | None = None) -> FunctionCallParams:
    async def result_callback(result: Any, **_: Any) -> None:
        if delivered is not None:
            delivered.append(result)

    return cast(
        FunctionCallParams,
        SimpleNamespace(app_resources=app_resources, result_callback=result_callback),
    )


async def test_handler_refuses_to_run_without_call_resources() -> None:
    with pytest.raises(TypeError, match="CallResources"):
        await tool_handlers.search_policies(_params(None), query="refunds")


def test_every_handler_takes_params_first() -> None:
    """Pipecat requires the first parameter of a direct function to be ``params``."""
    for handler in tool_handlers.AGENT_TOOLS:
        first_parameter = next(iter(handler.__annotations__))
        assert first_parameter == "params", handler.__name__


@pytest.mark.parametrize(
    ("handler_name", "arguments"),
    [
        ("lookup_booking", {"booking_reference": "not-a-reference", "guest_last_name": "Sharma"}),
        ("transfer_to_human", {"reason": "asked for a person", "summary": "Wants to cancel."}),
    ],
)
async def test_handler_delivers_its_result_through_the_callback(
    tmp_path: Path, handler_name: str, arguments: dict[str, str]
) -> None:
    """Pipecat ignores a returned result; without the callback the call stalls."""
    resources = CallResources(
        call_id="call-1",
        tenant=Tenant(
            id="skyline-travels",
            display_name="Skyline Travels",
            agent_name="Asha",
            agent_gender="female",
            booking_reference_pattern="^SK[0-9]{5}$",
            booking_reference_example="SK-48213",
            support_hours="9 AM to 9 PM IST",
        ),
        booking_client=cast(Any, None),
        retriever=cast(Any, None),
        handoff_sink=JsonlHandoffSink(tmp_path / "handoffs.jsonl"),
        ledger=GroundingLedger(),
        turn_log=TurnLog(tmp_path / "turns.jsonl", call_id="call-1", tenant_id="skyline-travels"),
        tool_timeout_seconds=2.0,
    )
    delivered: list[Any] = []

    await getattr(tool_handlers, handler_name)(_params(resources, delivered), **arguments)

    assert len(delivered) == 1
    assert "status" in delivered[0]
