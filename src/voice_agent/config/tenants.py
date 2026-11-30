"""Tenant registry: the travel companies this deployment serves."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Tenant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    display_name: str
    agent_name: str
    # Decides the verb forms the agent uses for itself in Hindi.
    agent_gender: Literal["female", "male"]
    booking_reference_pattern: str
    booking_reference_example: str
    support_hours: str
    stt_keyterms: tuple[str, ...] = ()

    @field_validator("booking_reference_pattern")
    @classmethod
    def _pattern_compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"invalid regular expression: {exc}") from exc
        return value


class UnknownTenantError(LookupError):
    def __init__(self, tenant_id: str) -> None:
        self.tenant_id = tenant_id
        super().__init__(f"Unknown tenant: {tenant_id!r}")


class _TenantsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenants: list[Tenant] = Field(min_length=1)


class TenantRegistry:
    def __init__(self, tenants: list[Tenant]) -> None:
        self._by_id = {tenant.id: tenant for tenant in tenants}
        if len(self._by_id) != len(tenants):
            raise ValueError("Tenant ids must be unique")

    @classmethod
    def from_file(cls, path: Path) -> TenantRegistry:
        with path.open(encoding="utf-8") as handle:
            parsed = _TenantsFile.model_validate(yaml.safe_load(handle))
        return cls(parsed.tenants)

    def get(self, tenant_id: str) -> Tenant:
        try:
            return self._by_id[tenant_id]
        except KeyError:
            raise UnknownTenantError(tenant_id) from None

    def ids(self) -> list[str]:
        return sorted(self._by_id)
