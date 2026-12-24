"""End-of-speech detection by relative loudness.

Home Assistant ends a command when its voice detector stops hearing speech. A
song with vocals or a TV is speech too, so it keeps listening until it times
out. The person talking to the device is louder than that background (the
device also lowers its own music while it listens), so this looks for the
moment the loud voice stops, whatever is left behind it.

It only ever ends a command early. When the background is about as loud as the
voice it never triggers, and Home Assistant's own detection still applies.
"""

import array
import math
import sys

FRAME_SECONDS = 0.02
# How far below the voice the rest has to be, and for how long.
# (1.4 s / 8 dB: no command cut in simulation, even with a 1 s pause inside it;
# 1.3 s answers a little sooner.)
DROP_DB = 8.0
SILENCE_SECONDS = 1.3
# Enough loud audio to be a command and not the wake sound or a cough.
MIN_VOICE_SECONDS = 0.5
MIN_TOTAL_SECONDS = 1.5
# Short loud blips (a drum, a click) allowed inside the silence.
MAX_BLIP_SECONDS = 0.12
# Below this there is no voice, only a quiet room (dBFS).
MIN_VOICE_DB = -50.0
# Audio kept after the voice stops, so the last syllable is not cut.
TAIL_SECONDS = 0.6


class SpeechEndDetector:
    """Feed 16-bit mono PCM; tells when the loud voice has stopped."""

    def __init__(self, rate: int = 16000) -> None:
        """Start a new command."""
        self._frame_bytes = int(rate * FRAME_SECONDS) * 2
        self._pending = b""
        self._levels: list[float] = []
        self._previous = 0
        self.voice_db: float | None = None
        self.rest_db: float | None = None

    def process(self, pcm: bytes) -> int | None:
        """Add audio. Returns the bytes worth keeping once the command ended."""
        self._pending += pcm
        while len(self._pending) >= self._frame_bytes:
            frame = self._pending[: self._frame_bytes]
            self._pending = self._pending[self._frame_bytes :]
            self._levels.append(self._level(frame))
            keep = self._ended()
            if keep is not None:
                return keep * self._frame_bytes
        return None

    def _level(self, frame: bytes) -> float:
        """Loudness in dBFS, with the bass (music more than voice) reduced."""
        samples = array.array("h", frame)
        if sys.byteorder == "big":
            samples.byteswap()
        total = 0.0
        previous = self._previous
        for sample in samples:
            value = sample - 0.9 * previous
            previous = sample
            total += value * value
        self._previous = previous
        rms = math.sqrt(total / len(samples)) / 32768
        return 20 * math.log10(max(rms, 1e-6))

    def _ended(self) -> int | None:
        """Index of the frame to keep up to, or None to keep listening."""
        silence = round(SILENCE_SECONDS / FRAME_SECONDS)
        count = len(self._levels)
        # Every 100 ms is often enough.
        if count % 5 or count * FRAME_SECONDS < MIN_TOTAL_SECONDS:
            return None

        before, tail = self._levels[:-silence], self._levels[-silence:]
        voiced = round(MIN_VOICE_SECONDS / FRAME_SECONDS)
        if len(before) < voiced:
            return None
        # The voice level: what the loudest half second reaches.
        voice = sorted(before, reverse=True)[voiced - 1]
        if voice < MIN_VOICE_DB:
            return None
        limit = voice - DROP_DB
        loud = sum(1 for level in tail if level > limit)
        if loud * FRAME_SECONDS > MAX_BLIP_SECONDS:
            return None

        self.voice_db = voice
        self.rest_db = sorted(tail)[len(tail) // 2]
        return len(before) + round(TAIL_SECONDS / FRAME_SECONDS)
