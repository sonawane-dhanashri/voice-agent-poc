from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_agent.config.settings import (
    CONFIG_FILE_ENV_VAR,
    AppConfig,
    GuardrailsConfig,
    MissingSecretError,
    RetrievalConfig,
    Secrets,
    get_settings,
)
from voice_agent.config.tenants import Tenant, TenantRegistry, UnknownTenantError


@pytest.fixture(autouse=True)
def _fresh_settings() -> None:
    get_settings.cache_clear()


def test_shipped_config_file_is_valid() -> None:
    config = AppConfig()  # type: ignore[call-arg]
    assert config.llm.candidates, "at least one LLM candidate is required"
    assert config.tenancy.tenants_file.is_file()
    assert config.agent.prompt_file.is_file()
    assert config.agent.greeting_file.is_file()


def test_environment_variable_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP__RETRIEVAL__TOP_K", "7")
    assert AppConfig().retrieval.top_k == 7  # type: ignore[call-arg]


def test_missing_config_file_fails_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(CONFIG_FILE_ENV_VAR, str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        get_settings()


def test_unknown_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP__STT__PROVIDER", "not-a-provider")
    with pytest.raises(ValidationError):
        AppConfig()  # type: ignore[call-arg]


def test_prefetch_limit_must_cover_top_k() -> None:
    with pytest.raises(ValidationError, match="prefetch_limit"):
        RetrievalConfig(top_k=5, prefetch_limit=3, min_dense_score=0.3)


def test_guardrail_default_language_must_have_a_message() -> None:
    with pytest.raises(ValidationError, match="default_language"):
        GuardrailsConfig(
            numeric_grounding_enabled=True,
            fallback_messages={"en": "Sorry."},
            default_language="hi",
        )


def test_at_least_one_llm_candidate_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP__LLM__CANDIDATES", "[]")
    with pytest.raises(ValidationError):
        AppConfig()  # type: ignore[call-arg]


def test_require_names_the_missing_environment_variable() -> None:
    secrets = Secrets(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(MissingSecretError, match="DEEPGRAM_API_KEY"):
        secrets.require("deepgram_api_key")


def test_require_returns_the_secret_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-secret")
    secrets = Secrets(_env_file=None)  # type: ignore[call-arg]

    assert secrets.require("deepgram_api_key") == "dg-secret"
    assert "dg-secret" not in repr(secrets)


def test_shipped_tenants_file_is_valid() -> None:
    config = AppConfig()  # type: ignore[call-arg]
    registry = TenantRegistry.from_file(config.tenancy.tenants_file)

    assert config.tenancy.default_tenant_id in registry.ids()
    with pytest.raises(UnknownTenantError):
        registry.get("no-such-tenant")


def test_tenant_rejects_an_invalid_reference_pattern() -> None:
    with pytest.raises(ValidationError, match="invalid regular expression"):
        Tenant(
            id="acme",
            display_name="Acme",
            agent_name="Asha",
            agent_gender="female",
            booking_reference_pattern="^(unclosed",
            booking_reference_example="AC-1",
            support_hours="always",
        )
