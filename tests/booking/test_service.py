from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.conftest import API_KEY, TENANT_A, TENANT_B
from voice_agent.booking.contract import API_KEY_HEADER, HEALTH_PATH, LOOKUP_PATH, TENANT_HEADER
from voice_agent.booking.service.app import create_app
from voice_agent.booking.service.repository import BookingRepository

VALID_BODY = {"reference": "SK-48213", "guest_last_name": "Sharma"}


@pytest.fixture
def client(repository: BookingRepository) -> TestClient:
    return TestClient(create_app(repository, api_key=API_KEY))


def _headers(tenant_id: str = TENANT_A, api_key: str | None = API_KEY) -> dict[str, str]:
    headers = {TENANT_HEADER: tenant_id}
    if api_key is not None:
        headers[API_KEY_HEADER] = api_key
    return headers


def test_health_needs_no_authentication(client: TestClient) -> None:
    response = client.get(HEALTH_PATH)
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_lookup_returns_the_booking(client: TestClient) -> None:
    response = client.post(LOOKUP_PATH, json=VALID_BODY, headers=_headers())

    assert response.status_code == 200
    body = response.json()
    assert body["reference"] == "SK48213"
    assert body["check_in"] == "2027-01-10"
    assert body["status"] == "confirmed"


@pytest.mark.parametrize("api_key", [None, "wrong-key", ""])
def test_lookup_rejects_missing_or_wrong_api_key(client: TestClient, api_key: str | None) -> None:
    response = client.post(LOOKUP_PATH, json=VALID_BODY, headers=_headers(api_key=api_key))
    assert response.status_code == 401


def test_wrong_surname_and_unknown_reference_give_the_same_answer(client: TestClient) -> None:
    wrong_surname = client.post(
        LOOKUP_PATH,
        json={"reference": "SK-48213", "guest_last_name": "Mehta"},
        headers=_headers(),
    )
    unknown_reference = client.post(
        LOOKUP_PATH,
        json={"reference": "SK-00000", "guest_last_name": "Sharma"},
        headers=_headers(),
    )

    assert wrong_surname.status_code == unknown_reference.status_code == 404
    assert wrong_surname.json() == unknown_reference.json()


def test_another_tenant_cannot_read_the_booking(client: TestClient) -> None:
    response = client.post(LOOKUP_PATH, json=VALID_BODY, headers=_headers(tenant_id=TENANT_B))
    assert response.status_code == 404


def test_missing_tenant_header_is_a_client_error(client: TestClient) -> None:
    response = client.post(LOOKUP_PATH, json=VALID_BODY, headers={API_KEY_HEADER: API_KEY})
    assert response.status_code == 422


def test_unexpected_fields_are_rejected(client: TestClient) -> None:
    response = client.post(
        LOOKUP_PATH, json={**VALID_BODY, "unexpected": "value"}, headers=_headers()
    )
    assert response.status_code == 422
