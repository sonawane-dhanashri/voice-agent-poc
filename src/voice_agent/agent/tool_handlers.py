"""Tool definitions as the language model sees them.

Pipecat builds each tool's schema from the signature and docstring, so the
docstrings are prompt text. Logic lives in ``tools.py``. A handler must call
``params.result_callback``: Pipecat ignores the return value, and without the
callback the model waits and the caller hears silence.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pipecat.services.llm_service import FunctionCallParams

from voice_agent.agent import tools
from voice_agent.agent.call import CallResources


def _resources(params: FunctionCallParams) -> CallResources:
    resources = params.app_resources
    if not isinstance(resources, CallResources):
        raise TypeError("The pipeline was started without CallResources as app_resources")
    return resources


async def lookup_booking(
    params: FunctionCallParams, booking_reference: str, guest_last_name: str
) -> None:
    """Look up a hotel booking in the booking system.

    Call this only when you have both the booking reference and the guest's
    surname. This is the only source of booking facts.

    Args:
        booking_reference: The booking reference exactly as the caller gave it,
            for example "SK-48213".
        guest_last_name: The surname of the lead guest, in Latin letters.
    """
    resources = _resources(params)
    result = await tools.run_tool(
        resources,
        "lookup_booking",
        # The surname is personal data and is deliberately left out of the log.
        {"booking_reference": booking_reference},
        lambda: tools.lookup_booking(resources, booking_reference, guest_last_name),
    )
    await params.result_callback(result)


async def search_policies(params: FunctionCallParams, query: str) -> None:
    """Search the company's policy documents.

    Use this for any question about rules: cancellation, refunds, changes,
    check-in and check-out, no-shows, payments, vouchers and special requests.

    Args:
        query: A short search query in English describing what the caller wants
            to know, for example "refund timeline for card payments".
    """
    resources = _resources(params)
    result = await tools.run_tool(
        resources,
        "search_policies",
        {"query": query},
        lambda: tools.search_policies(resources, query),
    )
    await params.result_callback(result)


async def transfer_to_human(params: FunctionCallParams, reason: str, summary: str) -> None:
    """Hand the call over to a human support agent.

    Args:
        reason: Why the caller needs a person, in a few words.
        summary: What the caller wants and what has been established so far, so
            the support agent does not have to ask again.
    """
    resources = _resources(params)
    result = await tools.run_tool(
        resources,
        "transfer_to_human",
        {"reason": reason},
        lambda: tools.transfer_to_human(resources, reason, summary),
    )
    await params.result_callback(result)


ToolHandler = Callable[..., Awaitable[None]]

# Order is the order the model sees the tools in.
AGENT_TOOLS: tuple[ToolHandler, ...] = (lookup_booking, search_policies, transfer_to_human)
