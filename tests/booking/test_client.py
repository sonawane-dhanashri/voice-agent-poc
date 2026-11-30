from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from tests.conftest import API_KEY, TENANT_A, TENANT_B
from voice_agent.booking.client import (
    BookingNotFoundError,
    BookingServiceError,
    HttpBookingClient,
)
from voice_agent.booking.models import Booking
from voice_agent.booking.service.app import create_app
from voice_agent.booking.service.repository import BookingRepository

BASE_URL = "http://booking.test"

Handler = Callable[[httpx.Request], httpx.Response]


def _client(transport: httpx.AsyncBaseTransport, max_retries: int = 1) -> HttpBookingClient:
    return HttpBookingClient(
        base_url=BASE_URL,
        api_key=API_KEY,
        timeout_seconds=1.0,
        max_retries=max_retries,
        transport=transport,
    )


@pytest.fixture
async def service_client(repository: BookingRepository) -> AsyncIterator[HttpBookingClient]:
    """Client wired to the real service app in-process, with no network."""
    app = create_app(repository, api_key=API_KEY)
    client = _client(httpx.ASGITransport(app=app))
    yield client
    await client.aclose()


async def test_lookup_round_trips_through_the_real_service(
    service_client: HttpBookingClient, booking: Booking
) -> None:
    found = await service_client.lookup(TENANT_A, "sk 48213", "sharma")
    assert found == booking


async def test_unknown_booking_raises_not_found(service_client: HttpBookingClient) -> None:
    with pytest.raises(BookingNotFoundError):
        await service_client.lookup(TENANT_A, "SK-00000", "Sharma")


async def test_other_tenant_raises_not_found(service_client: HttpBookingClient) -> None:
    with pytest.raises(BookingNotFoundError):
        await service_client.lookup(TENANT_B, "SK-48213", "Sharma")


async def test_server_error_is_retried_then_succeeds(booking: Booking) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=booking.model_dump(mode="json"))

    client = _client(httpx.MockTransport(handler), max_retries=1)

    assert await client.lookup(TENANT_A, "SK48213", "Sharma") == booking
    assert calls == 2


async def test_persistent_server_error_is_a_service_error_not_not_found() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    client = _client(httpx.MockTransport(handler), max_retries=1)

    with pytest.raises(BookingServiceError):
        await client.lookup(TENANT_A, "SK48213", "Sharma")
    assert calls == 2


async def test_timeout_is_retried_then_reported_as_service_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    client = _client(httpx.MockTransport(handler), max_retries=2)

    with pytest.raises(BookingServiceError, match="unreachable"):
        await client.lookup(TENANT_A, "SK48213", "Sharma")
    assert calls == 3


async def test_not_found_is_never_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, json={"detail": "not found"})

    client = _client(httpx.MockTransport(handler), max_retries=3)

    with pytest.raises(BookingNotFoundError):
        await client.lookup(TENANT_A, "SK48213", "Sharma")
    assert calls == 1


async def test_authentication_failure_is_a_service_error() -> None:
    client = _client(httpx.MockTransport(lambda request: httpx.Response(401)))

    with pytest.raises(BookingServiceError, match="401"):
        await client.lookup(TENANT_A, "SK48213", "Sharma")


async def test_malformed_booking_is_a_service_error() -> None:
    client = _client(httpx.MockTransport(lambda request: httpx.Response(200, json={"x": 1})))

    with pytest.raises(BookingServiceError, match="invalid booking"):
        await client.lookup(TENANT_A, "SK48213", "Sharma")


async def test_booking_for_another_tenant_is_refused(booking: Booking) -> None:
    """Even if the upstream system leaks, the client does not pass it on."""
    leaked = booking.model_copy(update={"tenant_id": TENANT_B}).model_dump(mode="json")
    client = _client(httpx.MockTransport(lambda request: httpx.Response(200, json=leaked)))

    with pytest.raises(BookingServiceError, match="another tenant"):
        await client.lookup(TENANT_A, "SK48213", "Sharma")


async def test_request_carries_tenant_and_api_key_headers(booking: Booking) -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json=booking.model_dump(mode="json"))

    client = _client(httpx.MockTransport(handler))
    await client.lookup(TENANT_A, "SK48213", "Sharma")

    assert seen["x-tenant-id"] == TENANT_A
    assert seen["x-api-key"] == API_KEY
