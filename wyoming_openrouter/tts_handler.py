"""Wyoming event handler for one OpenRouter text-to-speech task."""

import asyncio
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import AsyncIterator, Iterator, Optional

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from . import __version__, mp3_decode, openrouter
from .config import TaskConfig
from .ha_metrics import Metrics, push_to_supervisor

_ATTRIBUTION = Attribution(name="OpenRouter", url="https://openrouter.ai")

# Bounded retry budget for the async generation-cost lookup: OpenRouter's
# generation record has a real, observed seconds-scale propagation delay
# (confirmed empirically -- querying immediately after a request returns null
# fields; ~2s later it's fully populated) -- these delays comfortably clear
# that while capping the total wait to ~15s.
_COST_LOOKUP_DELAYS = (1.0, 2.0, 4.0, 8.0)

# Used only for the placeholder AudioStart/AudioStop pair on an empty-text or
# pre-AudioStart failure path, where no real format was ever negotiated.
_FALLBACK_RATE = 24000
_FALLBACK_WIDTH = 2
_FALLBACK_CHANNELS = 1

# Sentence splitting for spoken output. A sentence ends at . ! ? or an
# ellipsis followed by whitespace (so 3.5 is not split), or at a line break.
# Pieces shorter than _MIN_SENTENCE_CHARS are joined to the next one: every
# piece is one OpenRouter request, and "Sí." alone would cost a round trip.
# Text with no boundary is cut at a comma or space past _MAX_SENTENCE_CHARS.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?\u2026])[\"'\u201d\u00bb)\]]*\s+|\n+")
_MIN_SENTENCE_CHARS = 30
_MAX_SENTENCE_CHARS = 250
# Sentences requested ahead: the one playing plus the next one.
_PREFETCH_SENTENCES = 2

_DONE = object()


@dataclass
class _Fetched:
    text: str
    fmt: tuple[int, int, int]
    generation_id: Optional[str]
    chunks: asyncio.Queue
    t_start: float


def _cut_long(text: str) -> tuple[list[str], str]:
    """Cut text without a sentence boundary at a comma or a space."""
    pieces: list[str] = []
    while len(text) > _MAX_SENTENCE_CHARS:
        window = text[:_MAX_SENTENCE_CHARS]
        cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "))
        if cut <= 0:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = _MAX_SENTENCE_CHARS - 1
        pieces.append(text[: cut + 1].strip())
        text = text[cut + 1 :].lstrip()
    return pieces, text


def is_speakable(text: str) -> bool:
    """Whether text has anything to say: a letter or a digit."""
    return any(c.isalnum() for c in text)


SILENT_MARK = "\u2713"  # ✓


_SILENT_RE = re.compile(SILENT_MARK + r"[^.!?\n]*[.!?]*")


def strip_silenced(text: str) -> str:
    """Drop the parts of a reply marked as "done, stay quiet".

    The agent and the fixed voice commands answer "✓ <what was done>": that
    sentence stays in the conversation history but is not spoken. Each mark
    silences up to the end of its sentence or line, so "✓ Activé el modo
    blanco. Hace veinte grados." still says the temperature.
    """
    return " ".join(_SILENT_RE.sub(" ", text).split())


def is_silenced(text: str) -> bool:
    """Whether text carries the "stay quiet" mark."""
    return SILENT_MARK in text


def split_sentences(buffer: str, final: bool = False) -> tuple[list[str], str]:
    """Take the complete sentences out of buffer.

    Returns the sentences ready to speak and the text still waiting for its
    end. With final=True everything left is returned as sentences.
    """
    ready: list[str] = []
    pending = ""
    pos = 0
    for match in _SENTENCE_END_RE.finditer(buffer):
        pending += buffer[pos : match.start()] + " "
        pos = match.end()
        if len(pending.strip()) >= _MIN_SENTENCE_CHARS:
            ready.append(" ".join(pending.split()))
            pending = ""
    rest = pending + buffer[pos:]
    long_pieces, rest = _cut_long(rest)
    ready.extend(p for p in long_pieces if p)
    if final:
        rest = " ".join(rest.split())
        if rest:
            ready.append(rest)
        rest = ""
    return ready, rest


def get_tts_wyoming_info(task: TaskConfig) -> Info:
    """Create Wyoming info describing this task's single dedicated TTS model/voice."""
    # HA's WyomingTtsProvider only sets _attr_default_language when
    # _attr_supported_languages is non-empty (derived from voice.languages)
    # -- otherwise it never sets the attribute at all, and HA's tts entity
    # base class crashes with AttributeError the moment it's added
    # (accessing the default_language cached property), taking the whole
    # entity down. Confirmed live: an empty languages list here doesn't just
    # leave the entity unselectable (like the analogous stt case), it
    # prevents the entity from being created at all. Config validation defaults
    # TTS tasks to English, so this list can never be empty.
    return Info(
        tts=[
            TtsProgram(
                # HA's wyoming integration uses this as both the entity's
                # display name (WyomingTtsProvider._attr_name) and the
                # config-entry title when added manually (WyomingService.
                # get_name()) -- must include the task name, or every task
                # looks identical ("openrouter") in HA.
                name=f"OpenRouter ({task.name})",
                attribution=_ATTRIBUTION,
                installed=True,
                description=f"OpenRouter text-to-speech: {task.name}",
                version=__version__,
                voices=[
                    TtsVoice(
                        name=task.voice or "default",
                        attribution=_ATTRIBUTION,
                        installed=True,
                        description=f"OpenRouter TTS voice: {task.voice}",
                        version=None,
                        languages=task.languages,
                    )
                ],
                # Off on purpose: with streaming input Home Assistant speaks
                # the text the agent writes before a tool call ("I'll turn on
                # the light...") as it arrives. Without it, only the agent's
                # final reply is sent. Long replies are still split into
                # sentences, so the first one plays early.
                supports_synthesize_streaming=False,
            )
        ]
    )


async def _bridge_to_async(sync_iter: Iterator[bytes]) -> AsyncIterator[bytes]:
    """Read a blocking byte-chunk generator on a worker thread, yielding each
    chunk to the event loop as soon as it arrives rather than blocking the
    whole loop on the underlying (blocking) iter_content() call."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    def _pump() -> None:
        try:
            for chunk in sync_iter:
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except Exception as exc:  # forwarded to the async consumer below
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, done)

    threading.Thread(target=_pump, daemon=True).start()

    while True:
        item = await queue.get()
        if item is done:
            return
        if isinstance(item, Exception):
            raise item
        yield item


class OpenRouterTtsEventHandler(AsyncEventHandler):
    """Handle Wyoming TTS events for one task by proxying text to OpenRouter.

    Text is spoken sentence by sentence: with Home Assistant's streaming
    events (SynthesizeStart/Chunk/Stop) each sentence is sent to OpenRouter as
    soon as the conversation agent has finished writing it, so the first words
    play while the rest of the answer is still being generated. A plain
    Synthesize is split the same way, so its first sentence plays sooner too.
    The next sentence's request starts while the current one plays.
    """

    def __init__(
        self,
        wyoming_info: Info,
        task: TaskConfig,
        metrics: Metrics,
        tts_pricing: dict[str, float],
        *args,
        **kwargs,
    ) -> None:
        """Initialize handler."""
        super().__init__(*args, **kwargs)
        self.wyoming_info = wyoming_info
        self.task = task
        self.metrics = metrics
        self.tts_pricing = tts_pricing
        self._logger = logging.getLogger(f"wyoming_openrouter.task.{task.slug}")
        # Fire-and-forget cost-resolution tasks must be kept referenced
        # somewhere, or asyncio may garbage-collect them mid-flight.
        self._background_tasks: set[asyncio.Task] = set()
        self._reset_stream()

    def _reset_stream(self) -> None:
        self._stream_buffer = ""
        self._stream_sentences: Optional[asyncio.Queue] = None
        self._stream_pipeline: Optional[asyncio.Task] = None

    def _resolve_voice(self, voice: Optional[SynthesizeVoice]) -> str:
        resolved = self.task.voice
        if voice and voice.name:
            resolved = voice.name
        # config.py requires a non-empty voice for every tts-type task.
        assert resolved is not None, "tts task must have a configured voice"
        return resolved

    async def handle_event(self, event: Event) -> bool:
        """Handle Wyoming events."""
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info.event())
            self._logger.debug("Sent info in response to describe")
            return True

        if SynthesizeStart.is_type(event.type):
            start = SynthesizeStart.from_event(event)
            voice = self._resolve_voice(start.voice)
            self._reset_stream()
            self._stream_sentences = asyncio.Queue()
            self._stream_pipeline = asyncio.create_task(
                self._run_pipeline(voice, self._stream_sentences)
            )
            self._logger.info(
                "Streaming synthesis started: model=%s voice=%s",
                self.task.model,
                voice,
            )
            return True

        if SynthesizeChunk.is_type(event.type):
            if self._stream_sentences is not None:
                chunk = SynthesizeChunk.from_event(event)
                self._stream_buffer += chunk.text
                if is_silenced(self._stream_buffer):
                    # Kept whole until SynthesizeStop, which drops the marked part.
                    return True
                sentences, self._stream_buffer = split_sentences(self._stream_buffer)
                for sentence in sentences:
                    self._stream_sentences.put_nowait(sentence)
            return True

        if Synthesize.is_type(event.type):
            if self._stream_sentences is not None:
                # Home Assistant also sends the whole text as a classic
                # Synthesize during a streaming synthesis, for older servers:
                # it is already being spoken.
                self._logger.debug("Ignoring Synthesize during streaming synthesis")
                return True
            synthesize = Synthesize.from_event(event)
            voice = self._resolve_voice(synthesize.voice)
            text = (synthesize.text or "").strip()
            self._logger.info(
                "Synthesize request: model=%s voice=%s chars=%d",
                self.task.model,
                voice,
                len(text),
            )
            sentences: asyncio.Queue = asyncio.Queue()
            if is_silenced(text):
                text = strip_silenced(text)
                self._logger.info(
                    "Dropped the part marked with %s; %d char(s) left", SILENT_MARK, len(text)
                )
            parts, rest = split_sentences(text, final=True)
            for part in parts:
                sentences.put_nowait(part)
            sentences.put_nowait(None)
            await self._run_pipeline(voice, sentences)
            return True

        if SynthesizeStop.is_type(event.type):
            if self._stream_sentences is not None and self._stream_pipeline:
                parts, _ = split_sentences(
                    strip_silenced(self._stream_buffer), final=True
                )
                for part in parts:
                    self._stream_sentences.put_nowait(part)
                self._stream_sentences.put_nowait(None)
                pipeline = self._stream_pipeline
                self._reset_stream()
                await pipeline
            return True

        return True

    async def _fetch_sentence(self, text: str, voice: str) -> "_Fetched":
        """Start one sentence's OpenRouter request and buffer its audio as it
        arrives, so it is ready by the time the previous sentence ends."""
        t_start = time.monotonic()
        meta, sync_iter = await asyncio.to_thread(
            openrouter.synthesize_stream,
            self.task.api_key,
            self.task.model,
            text,
            voice,
            self.task.speed,
            self.task.provider,
            self.task.timeout,
            self.task.audio_format,
        )
        if self.task.audio_format == "mp3":
            # meta.rate/width/channels describe OpenRouter's pcm Content-Type
            # header and are meaningless for mp3: mpg123 is forced to a fixed
            # output format instead.
            fmt = (
                mp3_decode.DECODED_RATE,
                mp3_decode.DECODED_WIDTH,
                mp3_decode.DECODED_CHANNELS,
            )
            sync_iter = mp3_decode.decode_mp3_stream(sync_iter)
        else:
            fmt = (meta.rate, meta.width, meta.channels)

        chunks: asyncio.Queue = asyncio.Queue()

        async def _pump() -> None:
            try:
                async for chunk in _bridge_to_async(sync_iter):
                    chunks.put_nowait(chunk)
            except Exception as exc:
                chunks.put_nowait(exc)
            finally:
                chunks.put_nowait(_DONE)

        pump = asyncio.create_task(_pump())
        self._background_tasks.add(pump)
        pump.add_done_callback(self._background_tasks.discard)
        return _Fetched(text, fmt, meta.generation_id, chunks, t_start)

    async def _run_pipeline(self, voice: str, sentences: asyncio.Queue) -> None:
        """Speak sentences from the queue (None ends it) as one audio stream."""
        fetches: asyncio.Queue = asyncio.Queue()
        slots = asyncio.Semaphore(_PREFETCH_SENTENCES)

        async def _schedule() -> None:
            while True:
                sentence = await sentences.get()
                if sentence is None:
                    await fetches.put(None)
                    return
                if not is_speakable(sentence):
                    # A reply such as "✓" or "." means "done, stay quiet".
                    continue
                await slots.acquire()
                await fetches.put(
                    asyncio.create_task(self._fetch_sentence(sentence, voice))
                )

        scheduler = asyncio.create_task(_schedule())
        audio_format: Optional[tuple[int, int, int]] = None
        sentence_count = 0
        audio_bytes = 0
        t_start = time.monotonic()
        first_audio_ms: Optional[int] = None

        try:
            while True:
                fetch = await fetches.get()
                if fetch is None:
                    break
                try:
                    fetched = await fetch
                    if audio_format is None:
                        audio_format = fetched.fmt
                        rate, width, channels = audio_format
                        await self.write_event(
                            AudioStart(rate=rate, width=width, channels=channels).event()
                        )
                    elif fetched.fmt != audio_format:
                        self._logger.warning(
                            "Sentence audio format %s differs from %s; skipped",
                            fetched.fmt,
                            audio_format,
                        )
                        continue
                    rate, width, channels = audio_format
                    sentence_bytes = 0
                    while True:
                        chunk = await fetched.chunks.get()
                        if chunk is _DONE:
                            break
                        if isinstance(chunk, Exception):
                            raise chunk
                        if first_audio_ms is None:
                            first_audio_ms = int((time.monotonic() - t_start) * 1000)
                        await self.write_event(
                            AudioChunk(
                                audio=chunk, rate=rate, width=width, channels=channels
                            ).event()
                        )
                        sentence_bytes += len(chunk)
                    sentence_count += 1
                    audio_bytes += sentence_bytes
                    elapsed_ms = int((time.monotonic() - fetched.t_start) * 1000)
                    cost_task = asyncio.create_task(
                        self._resolve_cost(fetched.generation_id, fetched.text, elapsed_ms)
                    )
                    self._background_tasks.add(cost_task)
                    cost_task.add_done_callback(self._background_tasks.discard)
                except Exception:
                    self._logger.exception("OpenRouter speech request failed")
                finally:
                    slots.release()
        finally:
            scheduler.cancel()
            if audio_format is None:
                await self.write_event(
                    AudioStart(
                        rate=_FALLBACK_RATE,
                        width=_FALLBACK_WIDTH,
                        channels=_FALLBACK_CHANNELS,
                    ).event()
                )
                # Nothing to say ("✓"): a tenth of a second of silence, because
                # Home Assistant cannot convert an answer with no audio at all
                # (ffmpeg: "invalid start code in RIFF header") and the speaker
                # then fails to play it.
                await self.write_event(
                    AudioChunk(
                        audio=bytes(
                            _FALLBACK_RATE // 10 * _FALLBACK_WIDTH * _FALLBACK_CHANNELS
                        ),
                        rate=_FALLBACK_RATE,
                        width=_FALLBACK_WIDTH,
                        channels=_FALLBACK_CHANNELS,
                    ).event()
                )
            await self.write_event(AudioStop().event())
            # Home Assistant's streaming client reads until SynthesizeStopped
            # (it never checks for AudioStop), so this is always sent.
            await self.write_event(SynthesizeStopped().event())

        self._logger.info(
            "Synthesized %d byte(s) of audio from %d sentence(s), first audio %s ms, %d ms total",
            audio_bytes,
            sentence_count,
            first_audio_ms if first_audio_ms is not None else "-",
            int((time.monotonic() - t_start) * 1000),
        )

    async def _resolve_cost(
        self, generation_id: Optional[str], text: str, elapsed_ms: int
    ) -> None:
        """Fire-and-forget: resolve real cost, then log + record metrics.

        Runs entirely after AudioStop/SynthesizeStopped have already been
        sent, so a slow or failed cost lookup never delays audio delivery.
        """
        cost: Optional[float] = None
        if generation_id:
            for delay in _COST_LOOKUP_DELAYS:
                await asyncio.sleep(delay)
                cost = await asyncio.to_thread(
                    openrouter.get_generation_cost,
                    self.task.api_key,
                    generation_id,
                    self.task.timeout,
                )
                if cost is not None:
                    break

        estimated = False
        if cost is None:
            price_per_char = self.tts_pricing.get(self.task.model)
            if price_per_char is not None:
                cost = price_per_char * len(text)
                estimated = True

        if cost is not None:
            self._logger.info(
                "Synthesize cost: model=%s cost=$%.6f%s (generation_id=%s)",
                self.task.model,
                cost,
                " (estimated)" if estimated else "",
                generation_id,
            )
        else:
            self._logger.warning(
                "Could not resolve or estimate synthesis cost%s; recording as unknown",
                f" for generation_id={generation_id}" if generation_id else "",
            )

        self.metrics.record(elapsed_ms, cost)
        await push_to_supervisor(self.metrics)
