from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from tests.conftest import TENANT_A, TENANT_B
from voice_agent.booking.models import Booking
from voice_agent.booking.service.repository import BookingRepository

TODAY = date(2027, 1, 1)


def _write_seed(tmp_path: Path, **overrides: object) -> Path:
    entry = {
        "reference": "SK-48213",
        "tenant_id": TENANT_A,
        "guest_first_name": "Priya",
        "guest_last_name": "Sharma",
        "hotel_name": "The Leela Palace",
        "city": "Udaipur",
        "check_in_in_days": 3,
        "nights": 2,
        "room_type": "Lake View Deluxe",
        "guests": 2,
        "status": "confirmed",
        "rate_type": "refundable",
        "total_amount": "38500.00",
        "currency": "INR",
        "free_cancellation_days_before_check_in": 2,
        **overrides,
    }
    path = tmp_path / "bookings.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def test_seed_dates_are_resolved_relative_to_today(tmp_path: Path) -> None:
    repository = BookingRepository.from_seed_file(_write_seed(tmp_path), today=lambda: TODAY)

    found = repository.find(TENANT_A, "SK48213", "Sharma")

    assert found is not None
    assert found.check_in == date(2027, 1, 4)
    assert found.check_out == date(2027, 1, 6)
    assert found.free_cancellation_until == date(2027, 1, 2)
    assert found.nights == 2


def test_non_refundable_seed_has_no_free_cancellation_date(tmp_path: Path) -> None:
    seed = _write_seed(
        tmp_path, rate_type="non_refundable", free_cancellation_days_before_check_in=None
    )
    repository = BookingRepository.from_seed_file(seed, today=lambda: TODAY)

    found = repository.find(TENANT_A, "SK48213", "Sharma")

    assert found is not None
    assert found.free_cancellation_until is None


def test_find_accepts_spoken_reference_and_name_variants(repository: BookingRepository) -> None:
    assert repository.find(TENANT_A, "s k 4 8 2 1 3", " SHARMA ") is not None


def test_wrong_surname_looks_the_same_as_not_found(repository: BookingRepository) -> None:
    assert repository.find(TENANT_A, "SK48213", "Mehta") is None
    assert repository.find(TENANT_A, "SK00000", "Sharma") is None


def test_booking_is_invisible_to_another_tenant(repository: BookingRepository) -> None:
    assert repository.find(TENANT_B, "SK48213", "Sharma") is None


def test_duplicate_reference_within_a_tenant_is_rejected(booking: Booking) -> None:
    with pytest.raises(ValueError, match="Duplicate booking"):
        BookingRepository([booking, booking])


def test_shipped_seed_file_is_valid() -> None:
    repository = BookingRepository.from_seed_file(Path("data/bookings.json"))
    assert len(repository) > 0
