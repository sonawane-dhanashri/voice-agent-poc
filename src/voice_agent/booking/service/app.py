"""Mock of a travel company's booking system.

Runs as a separate process so the agent reaches bookings across a real network
boundary, with real timeouts and failures.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status

from voice_agent.booking.contract import API_KEY_HEADER, HEALTH_PATH, LOOKUP_PATH, TENANT_HEADER
from voice_agent.booking.models import Booking, BookingLookupRequest
from voice_agent.booking.service.repository import BookingRepository


def create_app(repository: BookingRepository, api_key: str) -> FastAPI:
    app = FastAPI(title="Mock booking system", version="1.0.0")

    def authenticate(
        presented_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None,
    ) -> None:
        # Constant-time comparison: response timing must not leak the key.
        if presented_key is None or not secrets.compare_digest(presented_key, api_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")

    @app.get(HEALTH_PATH)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(LOOKUP_PATH, dependencies=[Depends(authenticate)])
    def lookup_booking(
        request: BookingLookupRequest,
        tenant_id: Annotated[str, Header(alias=TENANT_HEADER)],
    ) -> Booking:
        booking = repository.find(tenant_id, request.reference, request.guest_last_name)
        if booking is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                "No booking matches this reference and surname",
            )
        return booking

    return app
