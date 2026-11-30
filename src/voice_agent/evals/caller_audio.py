"""Synthesise the scripted caller's lines to WAV files.

Run with ``python -m voice_agent.evals.caller_audio evals/voice/caller_lines.yaml``.

English lines use the local Kokoro voice. Hindi lines use a Deepgram voice,
because the local Hindi voice is not clear enough for the recogniser. The files
are committed, so a spoken test needs no synthesis step.

Known issue: Pipecat's single-processor test harness sometimes stalls on
shutdown with the Deepgram voice. Re-running overwrites lines already written.
"""

from __future__ import annotations

import asyncio
import sys
import wave
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from kokoro_onnx import Kokoro
from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.tests.utils import run_test
from pydantic import BaseModel, ConfigDict

from voice_agent.config import get_settings

SAMPLE_WIDTH_BYTES = 2
ATTEMPTS = 3
ATTEMPT_TIMEOUT_SECONDS = 25.0


class CallerLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    text: str
    provider: Literal["kokoro", "deepgram"]
    voice: str
    language: str = "en-us"


class CallerLines(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lines: list[CallerLine]


def _write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)


def _kokoro(line: CallerLine, engine: Kokoro) -> tuple[bytes, int]:
    samples, sample_rate = engine.create(line.text, voice=line.voice, lang=line.language)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    return pcm, int(sample_rate)


async def _deepgram(line: CallerLine, api_key: str) -> tuple[bytes, int]:
    last_error: Exception | None = None
    for _ in range(ATTEMPTS):
        service = DeepgramFluxTTSService(
            api_key=api_key, settings=DeepgramFluxTTSService.Settings(voice=line.voice)
        )
        try:
            async with asyncio.timeout(ATTEMPT_TIMEOUT_SECONDS):
                frames, _ = await run_test(service, frames_to_send=[TTSSpeakFrame(line.text)])
        except TimeoutError as exc:
            last_error = exc
            continue
        audio = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
        if audio:
            return b"".join(frame.audio for frame in audio), audio[0].sample_rate
    raise RuntimeError(f"No audio for {line.file!r} after {ATTEMPTS} attempts") from last_error


async def synthesise(spec: CallerLines, base_dir: Path) -> None:
    settings = get_settings()
    kokoro_files = settings.app.evals.caller_voice
    kokoro: Kokoro | None = None

    for line in spec.lines:
        target = base_dir / line.file
        if line.provider == "kokoro":
            kokoro = kokoro or Kokoro(str(kokoro_files.model_file), str(kokoro_files.voices_file))
            pcm, sample_rate = _kokoro(line, kokoro)
        else:
            pcm, sample_rate = await _deepgram(line, settings.secrets.require("deepgram_api_key"))
        _write_wav(target, pcm, sample_rate)
        seconds = len(pcm) / SAMPLE_WIDTH_BYTES / sample_rate
        sys.stdout.write(f"{target}  {seconds:.1f}s  {line.text}\n")
        sys.stdout.flush()


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m voice_agent.evals.caller_audio <caller_lines.yaml>")
    spec_file = Path(sys.argv[1])
    spec = CallerLines.model_validate(yaml.safe_load(spec_file.read_text(encoding="utf-8")))
    asyncio.run(synthesise(spec, spec_file.parent))


if __name__ == "__main__":
    main()
