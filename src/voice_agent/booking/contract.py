"""HTTP contract of the booking lookup, shared by the service and its client.

A separate module so the client does not import the service, and FastAPI with it.
"""

from __future__ import annotations

TENANT_HEADER = "X-Tenant-ID"
API_KEY_HEADER = "X-API-Key"
LOOKUP_PATH = "/v1/bookings/lookup"
HEALTH_PATH = "/healthz"
