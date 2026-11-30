"""In-memory booking store for the mock booking service.

Seed dates are offsets from today (``check_in_in_days``), resolved at startup,
so the seeded trips are always upcoming.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from voice_agent.booking.models import Booking, BookingStatus, RateType
from voice_agent.booking.reference import normalize_name, normalize_reference


class _SeedBooking(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: str
    tenant_id: str
    guest_first_name: str
    guest_last_name: str
    hotel_name: str
    city: str
    check_in_in_days: int
    nights: int = Field(ge=1)
    room_type: str
    guests: int = Field(ge=1)
    status: BookingStatus
    rate_type: RateType
    total_amount: Decimal
    currency: str
    free_cancellation_days_before_check_in: int | None = Field(default=None, ge=0)
    hotel_confirmation_number: str | None = None

    def resolve(self, today: date) -> Booking:
        check_in = today + timedelta(days=self.check_in_in_days)
        free_cancellation_until = (
            None
            if self.free_cancellation_days_before_check_in is None
            else check_in - timedelta(days=self.free_cancellation_days_before_check_in)
        )
        return Booking(
            reference=normalize_reference(self.reference),
            tenant_id=self.tenant_id,
            guest_first_name=self.guest_first_name,
            guest_last_name=self.guest_last_name,
            hotel_name=self.hotel_name,
            city=self.city,
            check_in=check_in,
            check_out=check_in + timedelta(days=self.nights),
            room_type=self.room_type,
            guests=self.guests,
            status=self.status,
            rate_type=self.rate_type,
            total_amount=self.total_amount,
            currency=self.currency,
            free_cancellation_until=free_cancellation_until,
            hotel_confirmation_number=self.hotel_confirmation_number,
        )


class BookingRepository:
    def __init__(self, bookings: list[Booking]) -> None:
        self._by_key: dict[tuple[str, str], Booking] = {}
        for booking in bookings:
            key = (booking.tenant_id, booking.reference)
            if key in self._by_key:
                raise ValueError(f"Duplicate booking {booking.reference} for {booking.tenant_id}")
            self._by_key[key] = booking

    @classmethod
    def from_seed_file(
        cls, path: Path, today: Callable[[], date] = date.today
    ) -> BookingRepository:
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)
        current_date = today()
        return cls([_SeedBooking.model_validate(item).resolve(current_date) for item in raw])

    def find(self, tenant_id: str, reference: str, guest_last_name: str) -> Booking | None:
        """Return the booking only if tenant, reference and surname all match.

        A wrong surname looks the same as a missing booking, so an unverified
        caller cannot learn that a reference exists.
        """
        booking = self._by_key.get((tenant_id, normalize_reference(reference)))
        if booking is None:
            return None
        if normalize_name(booking.guest_last_name) != normalize_name(guest_last_name):
            return None
        return booking

    def __len__(self) -> int:
        return len(self._by_key)
