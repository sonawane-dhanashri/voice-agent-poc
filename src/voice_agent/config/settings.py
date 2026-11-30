"""Typed configuration, validated at startup.

``AppConfig`` holds non-secret settings from ``config/app.yaml``, overridable with
``APP__SECTION__KEY`` environment variables. ``Secrets`` holds API keys from the
environment or ``.env``. Fields have no in-code defaults; the YAML file sets behaviour.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

CONFIG_FILE_ENV_VAR = "APP_CONFIG_FILE"
DEFAULT_CONFIG_FILE = Path("config/app.yaml")
ENV_FILE = Path(".env")


class _Section(BaseModel):
    """Config section base: immutable, unknown keys rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --- General ----------------------------------------------------------------


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class LoggingConfig(_Section):
    level: LogLevel
    format: Literal["console", "json"]
    library_level: LogLevel


class TenancyConfig(_Section):
    tenants_file: Path
    default_tenant_id: str


class AgentConfig(_Section):
    prompt_file: Path
    greeting_file: Path
    # A tool running longer than this is abandoned and reported as failed.
    tool_timeout_seconds: float = Field(gt=0)


# --- Speech pipeline providers ----------------------------------------------
# One model per provider keeps provider-specific options typed; ``provider`` is
# the discriminator.


class DeepgramSTTConfig(_Section):
    provider: Literal["deepgram"]
    model: str
    language: str
    # Spoken numbers are transcribed as digits; booking references and the
    # numeric guardrail both depend on it.
    numerals: bool
    keyterms: tuple[str, ...] = ()


# A new provider needs a model here and a branch in agent/providers.py.
STTConfig = Annotated[DeepgramSTTConfig, Field(discriminator="provider")]


class GoogleLLMConfig(_Section):
    provider: Literal["google"]
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    # Lower is faster to first token. None leaves the provider default.
    thinking_level: Literal["minimal", "low", "medium", "high"] | None


class GroqLLMConfig(_Section):
    provider: Literal["groq"]
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    # Reasoning models only. None leaves the provider default.
    reasoning_effort: Literal["low", "medium", "high"] | None


LLMCandidateConfig = Annotated[GoogleLLMConfig | GroqLLMConfig, Field(discriminator="provider")]


class LLMConfig(_Section):
    candidates: tuple[LLMCandidateConfig, ...] = Field(min_length=1)
    # Cap on one spoken reply; also bounds cost and a runaway generation.
    max_output_tokens: int = Field(ge=1)
    # No output from the active model within this time moves the turn to the
    # next candidate.
    first_output_timeout_seconds: float = Field(gt=0)
    # How long a slow or failed model is skipped before it may be used again.
    failover_cooldown_seconds: float = Field(gt=0)
    # Spoken when every candidate is on cool-down.
    all_failed_message: str = Field(min_length=1)


class AzureTTSConfig(_Section):
    provider: Literal["azure"]
    voice: str
    language: str


class SarvamTTSConfig(_Section):
    provider: Literal["sarvam"]
    model: str
    language: str
    speaker: str | None


class DeepgramTTSConfig(_Section):
    provider: Literal["deepgram"]
    # Flux voice id, ``flux-<name>-<language>``, e.g. flux-anjali-hi.
    voice: str


class KokoroTTSConfig(_Section):
    """Local voice model: no account, key or network."""

    provider: Literal["kokoro"]
    voice: str
    language: str
    model_file: Path
    voices_file: Path


TTSConfig = Annotated[
    DeepgramTTSConfig | AzureTTSConfig | SarvamTTSConfig | KokoroTTSConfig,
    Field(discriminator="provider"),
]


class VadConfig(_Section):
    """Voice activity detection thresholds."""

    confidence: float = Field(gt=0, le=1)
    start_seconds: float = Field(gt=0)
    stop_seconds: float = Field(gt=0)
    min_volume: float = Field(ge=0, le=1)


class SmartTurnConfig(_Section):
    """End-of-turn model settings."""

    # Silence after which the turn ends even if the model expects more speech.
    max_silence_seconds: float = Field(gt=0)
    pre_speech_ms: float = Field(ge=0)
    max_duration_seconds: float = Field(gt=0)


class TurnHandlingConfig(_Section):
    vad: VadConfig
    smart_turn: SmartTurnConfig


# --- Knowledge base ---------------------------------------------------------


class QdrantConfig(_Section):
    url: HttpUrl
    collection: str
    timeout_seconds: float = Field(gt=0)


class EmbeddingConfig(_Section):
    dense_model: str
    sparse_model: str
    cache_dir: Path


class ChunkingConfig(_Section):
    max_chars: int = Field(gt=0)


class KnowledgeConfig(_Section):
    policies_dir: Path
    qdrant: QdrantConfig
    embedding: EmbeddingConfig
    chunking: ChunkingConfig


class RetrievalConfig(_Section):
    top_k: int = Field(ge=1)
    prefetch_limit: int = Field(ge=1)
    min_dense_score: float = Field(ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def _prefetch_covers_top_k(self) -> RetrievalConfig:
        if self.prefetch_limit < self.top_k:
            raise ValueError("prefetch_limit must be at least top_k")
        return self


# --- Booking system and handoff ---------------------------------------------


class BookingApiConfig(_Section):
    base_url: HttpUrl
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)


class BookingServiceConfig(_Section):
    host: str
    port: int = Field(ge=1, le=65535)
    seed_file: Path


class HandoffConfig(_Section):
    log_file: Path


class GuardrailsConfig(_Section):
    # Replaces a sentence whose number no tool result, prompt or caller
    # utterance supports, before it reaches text to speech.
    numeric_grounding_enabled: bool
    # Spoken in place of a blocked sentence, keyed by language code.
    fallback_messages: dict[str, str] = Field(min_length=1)
    default_language: str

    @model_validator(mode="after")
    def _default_language_has_a_message(self) -> GuardrailsConfig:
        if self.default_language not in self.fallback_messages:
            raise ValueError("default_language must be a key of fallback_messages")
        return self


class LanguageConfig(_Section):
    """Per-turn detection of the caller's language and the reply instruction for each."""

    # Assumed until the caller has said enough to tell.
    default: str
    # Per-language instruction appended to the conversation on every turn.
    reply_directives: dict[str, str] = Field(min_length=1)
    min_words_to_decide: int = Field(ge=1)
    min_hindi_words: int = Field(ge=1)
    min_hindi_share: float = Field(gt=0, le=1)
    romanized_hindi_words: frozenset[str]

    @model_validator(mode="after")
    def _default_has_a_directive(self) -> LanguageConfig:
        if self.default not in self.reply_directives:
            raise ValueError("language.default must be a key of reply_directives")
        return self


class SpeechConfig(_Section):
    # Rewrites numbers, dates, times and currency into spoken form before synthesis.
    normalization_enabled: bool
    # Spoken currency names per code and language; "en" is the required fallback.
    currency_names: dict[str, dict[str, str]]

    @model_validator(mode="after")
    def _every_currency_has_an_english_name(self) -> SpeechConfig:
        missing = sorted(code for code, names in self.currency_names.items() if "en" not in names)
        if missing:
            raise ValueError(f"currency_names entries without an 'en' name: {missing}")
        return self


class EvalsConfig(_Section):
    # Voice that speaks the scripted caller's lines in spoken tests.
    caller_voice: KokoroTTSConfig


class ObservabilityConfig(_Section):
    # One JSON line per turn: latency breakdown, tool calls, guardrail events.
    turn_log_file: Path
    # Entries above this are excluded from the report: when a caller turn gets
    # no reply, the next measurement spans both turns and the silence between.
    latency_report_max_seconds: float = Field(gt=0)


# --- Root objects -----------------------------------------------------------


def _config_file() -> Path:
    return Path(os.environ.get(CONFIG_FILE_ENV_VAR, str(DEFAULT_CONFIG_FILE)))


class AppConfig(BaseSettings):
    """Non-secret settings: YAML file, overridden by ``APP__*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="APP__",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )

    logging: LoggingConfig
    tenancy: TenancyConfig
    agent: AgentConfig
    stt: STTConfig
    llm: LLMConfig
    tts: TTSConfig
    turn_handling: TurnHandlingConfig
    knowledge: KnowledgeConfig
    retrieval: RetrievalConfig
    booking_api: BookingApiConfig
    booking_service: BookingServiceConfig
    handoff: HandoffConfig
    guardrails: GuardrailsConfig
    language: LanguageConfig
    speech: SpeechConfig
    evals: EvalsConfig
    observability: ObservabilityConfig

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Earlier sources win: explicit arguments, then environment, then YAML.
        yaml_source = YamlConfigSettingsSource(settings_cls, yaml_file=_config_file())
        return (init_settings, env_settings, yaml_source)


class Secrets(BaseSettings):
    """API keys. All optional; ``require`` enforces the ones a run needs."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore", frozen=True)

    deepgram_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    azure_speech_key: SecretStr | None = None
    azure_speech_region: str | None = None
    sarvam_api_key: SecretStr | None = None
    booking_api_key: SecretStr | None = None

    def require(self, name: str) -> str:
        """Return the secret ``name`` or raise ``MissingSecretError``."""
        value = getattr(self, name)
        if value is None or value == "":
            raise MissingSecretError(name)
        if isinstance(value, SecretStr):
            revealed = value.get_secret_value()
            if not revealed:
                raise MissingSecretError(name)
            return revealed
        return str(value)


class MissingSecretError(RuntimeError):
    """A provider selected in the config needs a key that is not set."""

    def __init__(self, name: str) -> None:
        self.variable = name.upper()
        super().__init__(
            f"{self.variable} is not set. Add it to {ENV_FILE} (see .env.example); "
            "it is required by a provider selected in the app config."
        )


@dataclass(frozen=True, slots=True)
class Settings:
    app: AppConfig
    secrets: Secrets


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate configuration, cached for the process."""
    config_file = _config_file()
    if not config_file.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_file.resolve()}. Run from the project root "
            f"or set {CONFIG_FILE_ENV_VAR}."
        )
    return Settings(app=AppConfig(), secrets=Secrets())
