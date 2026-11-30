"""Build the speech and language services from configuration.

The only module that names a provider's class. Changing provider touches the
YAML file and, for a new provider, one branch here.
"""

from __future__ import annotations

from typing import Any, assert_never

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyManual
from pipecat.services.azure.tts import AzureTTSService
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from voice_agent.config.settings import (
    AzureTTSConfig,
    DeepgramSTTConfig,
    DeepgramTTSConfig,
    GoogleLLMConfig,
    GroqLLMConfig,
    KokoroTTSConfig,
    LLMConfig,
    SarvamTTSConfig,
    Secrets,
    STTConfig,
    TTSConfig,
    TurnHandlingConfig,
)
from voice_agent.speech.normalizer import SpeechNormalizer


def build_stt(config: STTConfig, secrets: Secrets, extra_keyterms: tuple[str, ...]) -> STTService:
    match config:
        case DeepgramSTTConfig():
            return DeepgramSTTService(
                api_key=secrets.require("deepgram_api_key"),
                settings=DeepgramSTTService.Settings(
                    model=config.model,
                    language=config.language,
                    numerals=config.numerals,
                    # Biases recognition towards the company name and domain terms.
                    keyterm=[*config.keyterms, *extra_keyterms],
                ),
            )
        case _:
            assert_never(config)


# Manual strategy: agent/failover.py decides when to switch, on slow
# responses as well as errors.
SwitchableLLM = LLMSwitcher[ServiceSwitcherStrategyManual]


class FailFastGroqLLMService(GroqLLMService):
    """Groq service with SDK retries off.

    The SDK's backoff on a rate limit is silence on a call. Without it the error
    surfaces at once and the failover controller moves to the next model.
    """

    def create_client(self, *args: Any, **kwargs: Any) -> Any:
        client = super().create_client(*args, **kwargs)  # type: ignore[no-untyped-call]
        return client.with_options(max_retries=0)


def build_llm(
    config: LLMConfig, secrets: Secrets, system_prompt: str
) -> LLMService[Any] | SwitchableLLM:
    """Build the language model; several candidates are wrapped in a switcher.

    Candidates share the prompt and token cap, so a failover changes only the provider.
    """
    candidates = [
        _build_llm_candidate(candidate, config.max_output_tokens, secrets, system_prompt)
        for candidate in config.candidates
    ]
    if len(candidates) == 1:
        return candidates[0]
    return SwitchableLLM(llms=candidates, strategy_type=ServiceSwitcherStrategyManual)


def _build_llm_candidate(
    candidate: GoogleLLMConfig | GroqLLMConfig,
    max_output_tokens: int,
    secrets: Secrets,
    system_prompt: str,
) -> LLMService[Any]:
    match candidate:
        case GoogleLLMConfig():
            thinking = (
                GoogleLLMService.ThinkingConfig(thinking_level=candidate.thinking_level)
                if candidate.thinking_level is not None
                else None
            )
            return GoogleLLMService(
                api_key=secrets.require("google_api_key"),
                settings=GoogleLLMService.Settings(
                    model=candidate.model,
                    system_instruction=system_prompt,
                    temperature=candidate.temperature,
                    max_tokens=max_output_tokens,
                    thinking=thinking,
                ),
            )
        case GroqLLMConfig():
            return FailFastGroqLLMService(
                api_key=secrets.require("groq_api_key"),
                settings=GroqLLMService.Settings(
                    model=candidate.model,
                    system_instruction=system_prompt,
                    temperature=candidate.temperature,
                    max_completion_tokens=max_output_tokens,
                    **(
                        {"reasoning_effort": candidate.reasoning_effort}
                        if candidate.reasoning_effort is not None
                        else {}
                    ),
                ),
            )
        case _:
            assert_never(candidate)


def build_tts(
    config: TTSConfig, secrets: Secrets, normalizer: SpeechNormalizer | None = None
) -> TTSService:
    """Build the voice, optionally rewriting text into its spoken form first."""
    tts = _build_tts_service(config, secrets)
    if normalizer is not None:

        async def to_spoken_form(text: str, text_type: object) -> str:
            return normalizer.normalize(text)

        # Applies to synthesis only; the history keeps the model's original text.
        tts.add_text_transformer(to_spoken_form)
    return tts


def _build_tts_service(config: TTSConfig, secrets: Secrets) -> TTSService:
    match config:
        case DeepgramTTSConfig():
            return DeepgramFluxTTSService(
                api_key=secrets.require("deepgram_api_key"),
                # Whole sentences: the normaliser must see "2 PM" together. The
                # grounding stage already releases sentences, so no added delay.
                text_aggregation_mode=TextAggregationMode.SENTENCE,
                settings=DeepgramFluxTTSService.Settings(voice=config.voice),
            )
        case KokoroTTSConfig():
            return _build_kokoro_tts(config)
        case AzureTTSConfig():
            return AzureTTSService(
                api_key=secrets.require("azure_speech_key"),
                region=secrets.require("azure_speech_region"),
                settings=AzureTTSService.Settings(voice=config.voice, language=config.language),
            )
        case SarvamTTSConfig():
            return SarvamTTSService(
                api_key=secrets.require("sarvam_api_key"),
                settings=SarvamTTSService.Settings(
                    model=config.model, voice=config.speaker, language=config.language
                ),
            )
        case _:
            assert_never(config)


def _build_kokoro_tts(config: KokoroTTSConfig) -> TTSService:
    # Imported lazily: Kokoro is an optional install and loads a large model.
    from pipecat.services.kokoro.tts import KokoroTTSService

    for path in (config.model_file, config.voices_file):
        if not path.is_file():
            raise FileNotFoundError(
                f"Kokoro model file not found: {path}. Run `make kokoro-models` to download it."
            )
    return KokoroTTSService(
        model_path=str(config.model_file),
        voices_path=str(config.voices_file),
        settings=KokoroTTSService.Settings(voice=config.voice, language=config.language),
    )


def build_vad(config: TurnHandlingConfig) -> SileroVADAnalyzer:
    return SileroVADAnalyzer(
        params=VADParams(
            confidence=config.vad.confidence,
            start_secs=config.vad.start_seconds,
            stop_secs=config.vad.stop_seconds,
            min_volume=config.vad.min_volume,
        )
    )


def build_turn_strategies(config: TurnHandlingConfig) -> UserTurnStrategies:
    """End-of-turn detection by the smart-turn model, not by silence alone."""
    analyzer = LocalSmartTurnAnalyzerV3(
        params=SmartTurnParams(
            stop_secs=config.smart_turn.max_silence_seconds,
            pre_speech_ms=config.smart_turn.pre_speech_ms,
            max_duration_secs=config.smart_turn.max_duration_seconds,
        )
    )
    return UserTurnStrategies(stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)])
