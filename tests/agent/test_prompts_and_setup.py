from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pipecat.adapters.llm.schemas.direct_function import DirectFunctionWrapper
from pipecat.pipeline.llm_switcher import LLMSwitcher

from voice_agent.agent import providers
from voice_agent.agent.bot import TENANT_BODY_KEY, resolve_tenant
from voice_agent.agent.prompts import format_spoken_date, render_greeting, render_system_prompt
from voice_agent.agent.tool_handlers import AGENT_TOOLS
from voice_agent.config import MissingSecretError, TenantRegistry, UnknownTenantError, get_settings
from voice_agent.config.settings import KokoroTTSConfig, SarvamTTSConfig, Secrets

TODAY = date(2027, 1, 7)


@pytest.fixture
def registry() -> TenantRegistry:
    get_settings.cache_clear()
    return TenantRegistry.from_file(get_settings().app.tenancy.tenants_file)


def _secrets(**overrides: str) -> Secrets:
    values = {
        "deepgram_api_key": "x",
        "google_api_key": "x",
        "groq_api_key": "x",
        "azure_speech_key": "x",
        "azure_speech_region": "centralindia",
        "sarvam_api_key": "x",
        **overrides,
    }
    return Secrets(_env_file=None, **values)  # type: ignore[arg-type]


# --- Prompts -----------------------------------------------------------------


def test_spoken_date_has_no_leading_zero_and_names_the_month() -> None:
    assert format_spoken_date(date(2027, 1, 7)) == "7 January 2027"


def test_shipped_prompt_renders_for_every_tenant(registry: TenantRegistry) -> None:
    agent = get_settings().app.agent
    for tenant_id in registry.ids():
        tenant = registry.get(tenant_id)

        prompt = render_system_prompt(agent.prompt_file, tenant, TODAY)
        greeting = render_greeting(agent.greeting_file, tenant, TODAY)

        assert tenant.display_name in prompt and tenant.agent_name in prompt
        assert tenant.booking_reference_example in prompt
        assert "7 January 2027" in prompt
        assert "$" not in prompt, "an unfilled placeholder would be read to the model"
        assert tenant.agent_name in greeting and "$" not in greeting


def test_unknown_placeholder_fails_instead_of_reaching_a_caller(
    tmp_path: Path, registry: TenantRegistry
) -> None:
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("Hello from $compnay_name", encoding="utf-8")

    with pytest.raises(KeyError):
        render_system_prompt(prompt_file, registry.get("skyline-travels"), TODAY)


# --- Tenant resolution -------------------------------------------------------


def test_tenant_defaults_when_the_request_names_none(registry: TenantRegistry) -> None:
    assert resolve_tenant(None, registry, "skyline-travels").id == "skyline-travels"
    assert resolve_tenant({}, registry, "skyline-travels").id == "skyline-travels"


def test_tenant_comes_from_the_request_when_given(registry: TenantRegistry) -> None:
    body = {TENANT_BODY_KEY: "bluewave-holidays"}
    assert resolve_tenant(body, registry, "skyline-travels").id == "bluewave-holidays"


def test_unknown_tenant_is_an_error_not_a_silent_default(registry: TenantRegistry) -> None:
    with pytest.raises(UnknownTenantError):
        resolve_tenant({TENANT_BODY_KEY: "evil-corp"}, registry, "skyline-travels")


# --- Tools as the model sees them --------------------------------------------


def test_tool_schemas_expose_exactly_the_intended_arguments() -> None:
    schemas = {
        schema.name: schema
        for schema in (DirectFunctionWrapper(tool).to_function_schema() for tool in AGENT_TOOLS)
    }

    assert set(schemas) == {"lookup_booking", "search_policies", "transfer_to_human"}
    assert schemas["lookup_booking"].required == ["booking_reference", "guest_last_name"]
    assert schemas["search_policies"].required == ["query"]
    assert schemas["transfer_to_human"].required == ["reason", "summary"]
    for schema in schemas.values():
        assert schema.description
        assert all(prop.get("description") for prop in schema.properties.values())


# --- Providers ---------------------------------------------------------------


def test_shipped_config_builds_every_service() -> None:
    get_settings.cache_clear()
    app = get_settings().app
    secrets = _secrets()

    assert providers.build_stt(app.stt, secrets, ("Skyline Travels",)) is not None
    assert providers.build_tts(app.tts, secrets) is not None
    assert providers.build_vad(app.turn_handling) is not None
    assert providers.build_turn_strategies(app.turn_handling).stop

    llm = providers.build_llm(app.llm, secrets, "system prompt")
    assert len(app.llm.candidates) > 1, "the shipped config should demonstrate failover"
    assert isinstance(llm, LLMSwitcher)
    assert len(llm.llms) == len(app.llm.candidates)


def test_single_llm_candidate_is_used_without_a_switcher() -> None:
    get_settings.cache_clear()
    llm_config = get_settings().app.llm
    single = llm_config.model_copy(update={"candidates": llm_config.candidates[:1]})

    llm = providers.build_llm(single, _secrets(), "system prompt")

    assert not isinstance(llm, LLMSwitcher)


def test_alternative_voice_provider_builds() -> None:
    config = SarvamTTSConfig(provider="sarvam", model="bulbul:v3", language="hi-IN", speaker=None)
    assert providers.build_tts(config, _secrets()) is not None


def test_missing_key_for_a_selected_provider_names_the_variable() -> None:
    get_settings.cache_clear()
    app = get_settings().app
    secrets = Secrets(_env_file=None)  # type: ignore[call-arg]

    with pytest.raises(MissingSecretError, match="DEEPGRAM_API_KEY"):
        providers.build_stt(app.stt, secrets, ())


def test_default_voice_uses_the_speech_to_text_key() -> None:
    """The shipped voice needs no account beyond the one speech to text uses."""
    get_settings.cache_clear()
    app = get_settings().app
    secrets = Secrets(_env_file=None, deepgram_api_key="x")  # type: ignore[call-arg, arg-type]

    assert app.tts.provider == "deepgram"
    assert providers.build_tts(app.tts, secrets) is not None


def test_local_voice_reports_a_missing_model_file(tmp_path: Path) -> None:
    config = KokoroTTSConfig(
        provider="kokoro",
        voice="hf_alpha",
        language="hi",
        model_file=tmp_path / "missing.onnx",
        voices_file=tmp_path / "missing.bin",
    )

    with pytest.raises(FileNotFoundError, match="make kokoro-models"):
        providers.build_tts(config, _secrets())
