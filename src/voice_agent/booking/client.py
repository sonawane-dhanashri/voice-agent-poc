"""Client the agent uses to read bookings from a tenant's booking system."""

from __future__ import annotations

from typing import Protocol

import httpx
from pydantic import ValidationError

from voice_agent.booking.contract import API_KEY_HEADER, LOOKUP_PATH, TENANT_HEADER
from voice_agent.booking.models import Booking, BookingLookupRequest
from voice_agent.logging_setup import get_logger

logger = get_logger(__name__)


class BookingNotFoundError(LookupError):
    """No booking matches the reference and surname for this tenant."""


class BookingServiceError(RuntimeError):
    """The booking system was unreachable or returned an unusable answer.

    This means "unknown", never "not found".
    """


class BookingClient(Protocol):
    async def lookup(self, tenant_id: str, reference: str, guest_last_name: str) -> Booking: ...


class HttpBookingClient:
    """HTTP ``BookingClient``. Owns one connection pool; ``aclose`` releases it."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout_seconds,
            headers={API_KEY_HEADER: api_key},
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def lookup(self, tenant_id: str, reference: str, guest_last_name: str) -> Booking:
        payload = BookingLookupRequest(reference=reference, guest_last_name=guest_last_name)
        response = await self._post_with_retry(tenant_id, payload)

        if response.status_code == httpx.codes.NOT_FOUND:
            raise BookingNotFoundError(reference)
        if response.is_error:
            raise BookingServiceError(f"Booking system returned HTTP {response.status_code}")

        try:
            booking = Booking.model_validate(response.json())
        except (ValidationError, ValueError) as exc:
            raise BookingServiceError("Booking system returned an invalid booking") from exc

        if booking.tenant_id != tenant_id:
            # Never pass on another tenant's booking, even if upstream returns one.
            logger.error("booking_tenant_mismatch", expected=tenant_id, got=booking.tenant_id)
            raise BookingServiceError("Booking system returned a booking for another tenant")
        return booking

    async def _post_with_retry(
        self, tenant_id: str, payload: BookingLookupRequest
    ) -> httpx.Response:
        """POST the lookup, retrying transport failures and 5xx responses only.

        The lookup is read-only, so retries are safe. They are immediate because
        the caller is waiting in silence.
        """
        attempts = self._max_retries + 1
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                response = await self._http.post(
                    LOOKUP_PATH,
                    json=payload.model_dump(),
                    headers={TENANT_HEADER: tenant_id},
                )
            except httpx.TransportError as exc:
                last_error = exc
                logger.warning(
                    "booking_lookup_transport_error",
                    attempt=attempt,
                    attempts=attempts,
                    error=type(exc).__name__,
                )
                continue

            if response.is_server_error and attempt < attempts:
                logger.warning(
                    "booking_lookup_server_error",
                    attempt=attempt,
                    attempts=attempts,
                    status_code=response.status_code,
                )
                continue
            return response

        raise BookingServiceError("Booking system is unreachable") from last_error
