"""Hearing: Whisper writes down what is said, and a small speaker model tells whether two voices match."""

import re
from functools import lru_cache

import numpy as np

from . import models

RATE = 16000


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel

    # The processor is plenty for this small model, and it leaves the graphics card free for the video.
    return WhisperModel(str(models.need("whisper")), device="cpu", compute_type="int8")


def words(x: np.ndarray, language: str = "en", hint: str = "") -> list:
    """[(word, start, end), ...] for 16 kHz mono sound."""
    if len(x) < RATE // 10:
        return []
    found, _ = _whisper().transcribe(
        np.asarray(x, np.float32),
        language=language,
        beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False,
        initial_prompt=hint or None,
    )
    return whole([(w.word.strip(), float(w.start), float(w.end)) for part in found for w in part.words or []])


def whole(heard: list) -> list:
    """Whisper cuts "1,299" into "1" and ",299", and "50%" into "50" and "%". Put such pieces back together."""
    out = []
    for word, start, end in heard:
        if out and re.match(r"[,.]\d|%|-\w", word):
            out[-1] = (out[-1][0] + word, out[-1][1], end)
        elif word:
            out.append((word, start, end))
    return out


@lru_cache(maxsize=1)
def _speaker():
    import sherpa_onnx

    return sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(models.need("speaker")), num_threads=2)
    )


def voiceprint(x: np.ndarray, rate: int = RATE) -> np.ndarray:
    stream = _speaker().create_stream()
    stream.accept_waveform(rate, np.asarray(x, np.float32))
    stream.input_finished()
    v = np.array(_speaker().compute(stream))
    return v / (np.linalg.norm(v) + 1e-9)


def match(a: np.ndarray, b: np.ndarray) -> float:
    """1.0 is the same recording; above about 0.6 is clearly the same person."""
    return float(a @ b)


def speech_edges(x: np.ndarray, rate: int, floor_db: float = -42) -> tuple:
    """Where the voice starts and stops, in seconds, ignoring clicks shorter than 30 ms."""
    hop = rate // 100
    level = np.sqrt(np.convolve(np.asarray(x, np.float64) ** 2, np.ones(hop) / hop, "same")[::hop] + 1e-12)
    loud = level > max(level.max() * 10 ** (floor_db / 20), 10 ** (-60 / 20))
    loud = np.convolve(loud, np.ones(3), "same") >= 3
    at = np.flatnonzero(loud)
    return (max(0, at[0] - 1) / 100, min(len(x) / rate, (at[-1] + 2) / 100)) if len(at) else (0.0, len(x) / rate)
