"""Fixtures shared across the test suite."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from voice_agent.booking.models import Booking, BookingStatus, RateType
from voice_agent.booking.service.repository import BookingRepository

TENANT_A = "skyline-travels"
TENANT_B = "bluewave-holidays"
API_KEY = "test-api-key"


@pytest.fixture
def booking() -> Booking:
    return Booking(
        reference="SK48213",
        tenant_id=TENANT_A,
        guest_first_name="Priya",
        guest_last_name="Sharma",
        hotel_name="The Leela Palace",
        city="Udaipur",
        check_in=date(2027, 1, 10),
        check_out=date(2027, 1, 12),
        room_type="Lake View Deluxe",
        guests=2,
        status=BookingStatus.CONFIRMED,
        rate_type=RateType.REFUNDABLE,
        total_amount=Decimal("38500.00"),
        currency="INR",
        free_cancellation_until=date(2027, 1, 8),
        hotel_confirmation_number="LLP7741902",
    )


@pytest.fixture
def repository(booking: Booking) -> BookingRepository:
    return BookingRepository([booking])
