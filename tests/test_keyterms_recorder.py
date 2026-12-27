"""Expected vocabulary parsing and saved recordings."""

import time

import pytest

from wyoming_openrouter import recorder
from wyoming_openrouter.config import ConfigError, plan_tasks


def _plan(**extra):
    task = {"name": "a", "api_key": "k", "type": "stt", "port": 10300, "model": "m"}
    return plan_tasks({"tasks": [{**task, "languages": ["es"], **extra}]})[0]


def test_keyterms_list_string_and_default():
    assert _plan().keyterms == []
    assert _plan(keyterms=["negro", " negro ", "", "next"]).keyterms == ["negro", "next"]
    assert _plan(keyterms="negro, voy a leer").keyterms == ["negro", "voy a leer"]


@pytest.mark.parametrize("bad", [5, {"a": 1}, ["negro", 3]])
def test_keyterms_invalid(bad):
    with pytest.raises(ConfigError):
        _plan(keyterms=bad)


def test_recorder_saves_and_keeps_only_the_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "MAX_RECORDINGS", 2)
    (tmp_path / "mine.wav").write_bytes(b"keep")
    for text in ("uno", "dos", "tres"):
        recorder.save(str(tmp_path), b"wav", text)
        time.sleep(0.03)  # file names come from the clock, coarse on Windows
    texts = [p.read_text().strip() for p in sorted(tmp_path.glob("*.txt"))]
    assert texts == ["dos", "tres"]
    assert (tmp_path / "mine.wav").exists()


def test_recorder_missing_folder_does_not_raise(tmp_path):
    recorder.save(str(tmp_path / "missing"), b"wav", "x")
