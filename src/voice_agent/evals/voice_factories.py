"""Service factories for Pipecat's eval harness.

A scenario file names one of these under ``user.speech.factory`` to choose the
voice that speaks the scripted caller's lines.
"""

from __future__ import annotations

from typing import Any

from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.tts_service import TTSService

from voice_agent.config import get_settings

KOKORO = "kokoro"
DEEPGRAM = "deepgram"


def caller_voice(config: dict[str, Any]) -> TTSService:
    """Build the scripted caller's voice from a scenario's ``speech:`` block.

    Keys: ``provider`` (``kokoro`` by default, local; ``deepgram`` is clearer
    for Hindi), ``voice`` and, for Kokoro, ``language``.
    """
    settings = get_settings()
    provider = config.get("provider", KOKORO)

    if provider == DEEPGRAM:
        return DeepgramFluxTTSService(
            api_key=settings.secrets.require("deepgram_api_key"),
            settings=DeepgramFluxTTSService.Settings(voice=config["voice"]),
        )
    if provider == KOKORO:
        files = settings.app.evals.caller_voice
        return KokoroTTSService(
            model_path=str(files.model_file),
            voices_path=str(files.voices_file),
            settings=KokoroTTSService.Settings(
                voice=config.get("voice", files.voice),
                language=config.get("language", files.language),
            ),
        )
    raise ValueError(f"Unknown caller voice provider: {provider!r}")
