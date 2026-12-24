"""Tests for the end-of-speech detection by relative loudness."""

import array
import random

from wyoming_openrouter.endpoint import SpeechEndDetector

RATE = 16000


def _noise(seconds: float, level: int) -> bytes:
    rng = random.Random(1)
    samples = (int(rng.gauss(0, level)) for _ in range(int(seconds * RATE)))
    return array.array("h", samples).tobytes()


def _run(pcm: bytes) -> tuple[float, float] | None:
    """Return (when it ended, how much it kept) in seconds."""
    detector = SpeechEndDetector(RATE)
    for start in range(0, len(pcm), 1024):
        keep = detector.process(pcm[start : start + 1024])
        if keep is not None:
            return (start + 1024) / 2 / RATE, keep / 2 / RATE
    return None


def test_ends_when_the_voice_stops_over_background():
    result = _run(_noise(0.5, 200) + _noise(2, 2000) + _noise(8, 200))
    assert result is not None
    ended, kept = result
    assert 3.8 < ended < 4.2
    assert 2.9 < kept < 3.3


def test_pause_inside_the_command_does_not_end_it():
    speech = _noise(1.5, 2000)
    result = _run(speech + _noise(1.0, 200) + speech + _noise(4, 200))
    assert result is not None
    assert result[0] > 5


def test_background_as_loud_as_the_voice_is_left_to_home_assistant():
    assert _run(_noise(2, 2000) + _noise(8, 1500)) is None


def test_wake_sound_alone_does_not_end_the_command():
    assert _run(_noise(0.3, 2000) + _noise(5, 100)) is None


def test_quiet_room_never_ends():
    assert _run(_noise(8, 5)) is None
