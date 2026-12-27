"""Keep the latest voice commands on disk to check what the model understood."""

import logging
from datetime import datetime
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

# Older recordings are deleted: this is for checking recent commands, not an archive.
MAX_RECORDINGS = 100


def save(folder: str, wav_bytes: bytes, text: str) -> None:
    """Write <time>.wav and <time>.txt. Never raises: it must not break a command."""
    try:
        path = Path(folder)
        stem = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        (path / f"{stem}.wav").write_bytes(wav_bytes)
        (path / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")
        for old in sorted(path.glob("????????-??????-??????.wav"))[:-MAX_RECORDINGS]:
            old.unlink(missing_ok=True)
            old.with_suffix(".txt").unlink(missing_ok=True)
    except OSError as exc:
        _LOGGER.warning("Could not save the recording: %s", exc)
