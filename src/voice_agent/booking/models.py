"""Booking domain model shared by the booking service, its client and the agent."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BookingStatus(StrEnum):
    CONFIRMED = "confirmed"
    # The hotel has not yet confirmed; nothing may be promised to the traveller.
    ON_REQUEST = "on_request"
    CANCELLED = "cancelled"


class RateType(StrEnum):
    REFUNDABLE = "refundable"
    NON_REFUNDABLE = "non_refundable"


class Booking(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reference: str
    tenant_id: str
    guest_first_name: str
    guest_last_name: str
    hotel_name: str
    city: str
    check_in: date
    check_out: date
    room_type: str
    guests: int = Field(ge=1)
    status: BookingStatus
    rate_type: RateType
    total_amount: Decimal = Field(ge=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    free_cancellation_until: date | None
    hotel_confirmation_number: str | None

    @model_validator(mode="after")
    def _dates_are_consistent(self) -> Booking:
        if self.check_out <= self.check_in:
            raise ValueError("check_out must be after check_in")
        if self.free_cancellation_until and self.free_cancellation_until > self.check_in:
            raise ValueError("free_cancellation_until must not be after check_in")
        return self

    @property
    def nights(self) -> int:
        return (self.check_out - self.check_in).days


class BookingLookupRequest(BaseModel):
    """Body of a booking lookup. The surname is the caller-verification factor."""

    model_config = ConfigDict(extra="forbid")

    reference: str = Field(min_length=1, max_length=64)
    guest_last_name: str = Field(min_length=1, max_length=128)
