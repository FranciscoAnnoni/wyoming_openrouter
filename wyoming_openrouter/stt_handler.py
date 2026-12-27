"""Wyoming event handler for one OpenRouter speech-to-text task."""

import asyncio
import io
import logging
import re
import wave
from typing import Optional

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler

from . import __version__, openrouter, recorder
from .config import TaskConfig
from .endpoint import SpeechEndDetector
from .ha_metrics import Metrics, push_to_supervisor

_ATTRIBUTION = Attribution(name="OpenRouter", url="https://openrouter.ai")

_WORD = re.compile(r"\w+")
_WAKE_PREFIX = re.compile(r"^\s*(?:echo|eco|ecco|eko)\b[\s,.:;!?\u00a1\u00bf-]*", re.IGNORECASE)

# The wake word said again to repeat the request: "Do this. Echo, do this."
_WAKE_INNER = re.compile(r"(?<=[.!?\u2026])\s+(?:echo|eco|ecco|eko)\b[\s,.:;!?\u00a1\u00bf-]*", re.IGNORECASE)


def strip_wake_word(text: str) -> str:
    """Drop a leading "Echo," the transcription kept from the wake word."""
    rest = _WAKE_PREFIX.sub("", text, count=1)
    return rest if rest.strip() else text


def clean_transcript(text: str) -> str:
    """Transcript as a command: without the wake word and without repeats."""
    return collapse_repeats(_WAKE_INNER.sub(" ", strip_wake_word(text)).strip())


def collapse_repeats(text: str) -> str:
    """Return one copy of a transcript that is the same phrase said 2 to 4 times.

    Transcription models sometimes echo a short command ("blanco Blanco",
    "Volver. Volver."), which then no longer matches a fixed command. Words are
    compared without case or punctuation; anything else is returned unchanged.
    """
    matches = list(_WORD.finditer(text))
    words = [m.group().lower() for m in matches]
    for copies in (2, 3, 4):
        if not words or len(words) % copies:
            continue
        size = len(words) // copies
        unit = words[:size]
        if all(words[i * size:(i + 1) * size] == unit for i in range(copies)):
            end = matches[size - 1].end()
            # Keep the punctuation that closes the first copy ("Volver." not "Volver").
            while end < len(text) and not text[end].isspace() and not text[end].isalnum():
                end += 1
            return text[:end].strip()
    return text


def get_stt_wyoming_info(task: TaskConfig) -> Info:
    """Create Wyoming info describing this task's single dedicated STT model."""
    return Info(
        asr=[
            AsrProgram(
                # HA's wyoming integration uses this as both the entity's
                # display name (WyomingSttProvider._attr_name) and the
                # config-entry title when added manually (WyomingService.
                # get_name()) -- must include the task name, or every task
                # looks identical ("openrouter") in HA.
                name=f"OpenRouter ({task.name})",
                attribution=_ATTRIBUTION,
                installed=True,
                description=f"OpenRouter speech-to-text: {task.name}",
                version=__version__,
                models=[
                    AsrModel(
                        name=task.model,
                        attribution=_ATTRIBUTION,
                        installed=True,
                        description=f"OpenRouter STT model: {task.model}",
                        version=None,
                        languages=task.languages,
                    )
                ],
            )
        ]
    )


def _build_wav(pcm_bytes: bytes, rate: int, width: int, channels: int) -> bytes:
    """Wrap raw PCM bytes in a WAV container for OpenRouter's input_audio format=wav."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(width)
        wav_file.setframerate(rate)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


class OpenRouterSttEventHandler(AsyncEventHandler):
    """Handle Wyoming ASR events for one task by proxying audio to OpenRouter."""

    def __init__(
        self,
        wyoming_info: Info,
        task: TaskConfig,
        metrics: Metrics,
        *args,
        **kwargs,
    ) -> None:
        """Initialize handler."""
        super().__init__(*args, **kwargs)
        self.wyoming_info = wyoming_info
        self.task = task
        self.metrics = metrics
        self._logger = logging.getLogger(f"wyoming_openrouter.task.{task.slug}")

        self._audio_chunks: list[bytes] = []
        self._audio_rate = 16000
        self._audio_width = 2
        self._audio_channels = 1
        self._requested_language: Optional[str] = None
        self._detector: Optional[SpeechEndDetector] = None
        # The command already ended and was answered; the rest is ignored.
        self._answered = False

    async def handle_event(self, event: Event) -> bool:
        """Handle Wyoming events."""
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info.event())
            self._logger.debug("Sent info in response to describe")
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            # Home Assistant always sets .language from the Assist pipeline's
            # STT language; pass it straight through. Only fall back to the
            # configured default_language hint when a client omits it
            # entirely -- otherwise leave it unset and let the model
            # auto-detect.
            self._requested_language = transcribe.language or self.task.default_language
            self._audio_chunks = []
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            self._audio_rate = audio_start.rate
            self._audio_width = audio_start.width
            self._audio_channels = audio_start.channels
            self._audio_chunks = []
            self._answered = False
            self._detector = (
                SpeechEndDetector(audio_start.rate)
                if audio_start.width == 2 and audio_start.channels == 1
                else None
            )
            return True

        if AudioChunk.is_type(event.type):
            if self._answered:
                return True
            chunk = AudioChunk.from_event(event)
            self._audio_chunks.append(chunk.audio)
            if self._detector is not None:
                keep = self._detector.process(chunk.audio)
                if keep is not None:
                    # Home Assistant takes a transcript that arrives before it
                    # stopped sending audio as the end of the command.
                    self._answered = True
                    self._logger.info(
                        "Speech ended: voice %.0f dB, background %.0f dB",
                        self._detector.voice_db,
                        self._detector.rest_db,
                    )
                    self._audio_chunks = [b"".join(self._audio_chunks)[:keep]]
                    await self._finish_transcription()
            return True

        if AudioStop.is_type(event.type):
            if self._answered:
                return True
            await self._finish_transcription()
            return True

        return True

    async def _finish_transcription(self) -> None:
        """Send accumulated audio to OpenRouter and write back a Transcript."""
        pcm_bytes = b"".join(self._audio_chunks)
        self._audio_chunks = []

        if not pcm_bytes:
            await self.write_event(Transcript(text="").event())
            return

        wav_bytes = _build_wav(
            pcm_bytes, self._audio_rate, self._audio_width, self._audio_channels
        )
        audio_seconds = len(pcm_bytes) / (
            self._audio_width * self._audio_channels * self._audio_rate
        )

        try:
            result = await asyncio.to_thread(
                openrouter.transcribe,
                self.task.api_key,
                self.task.model,
                wav_bytes,
                self._requested_language,
                self.task.temperature,
                self.task.provider,
                self.task.timeout,
                self.task.keyterms,
            )
        except Exception:
            # Log and still return a clean (if unhelpful) response rather than
            # dropping the connection -- a single transient OpenRouter failure
            # shouldn't surface as a hard ERROR result in Home Assistant.
            self._logger.exception("OpenRouter transcription request failed")
            await self.write_event(Transcript(text="").event())
            return

        await self.write_event(
            Transcript(
                text=clean_transcript(result.text), language=self._requested_language
            ).event()
        )

        if self.task.record_dir:
            await asyncio.to_thread(
                recorder.save, self.task.record_dir, wav_bytes, result.text
            )

        self._logger.info(
            "Transcribe: model=%s language=%s audio=%.2fs latency=%dms cost=$%.6f",
            self.task.model,
            self._requested_language or "auto",
            audio_seconds,
            result.elapsed_ms,
            result.cost,
        )
        # Debug-only, separate from the line above: transcribed speech content
        # is more sensitive than request metadata, so it's gated behind
        # --debug rather than always logged. usage is the raw dict from
        # OpenRouter and varies by model (seconds vs. input/output/total
        # tokens) -- logged as-is rather than picking fields, so nothing is
        # silently dropped when a new model/provider returns something new.
        self._logger.debug("Transcript text=%r usage=%s", result.text, result.usage)
        self.metrics.record(result.elapsed_ms, result.cost)
        await push_to_supervisor(self.metrics)
