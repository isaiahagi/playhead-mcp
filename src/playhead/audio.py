"""The soundtrack: speech transcribed as playback reaches it, plus loud moments."""

from __future__ import annotations

import importlib.util
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np

from .video import open_container, stream_origin

RATE = 16_000
SLICE = RATE // 4  # loudness is measured in quarter seconds

_model: Any = None
_model_lock = threading.Lock()


@dataclass(frozen=True)
class Line:
    start: float
    end: float
    text: str


def speech_enabled() -> bool:
    if os.environ.get("PLAYHEAD_SPEECH", "1").strip().lower() in {"0", "false", "off", "no"}:
        return False
    return importlib.util.find_spec("faster_whisper") is not None


def _whisper() -> Any:
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            _model = WhisperModel(
                os.environ.get("PLAYHEAD_WHISPER_MODEL", "base"),
                device=os.environ.get("PLAYHEAD_WHISPER_DEVICE", "cpu"),
                compute_type=os.environ.get("PLAYHEAD_WHISPER_COMPUTE", "int8"),
            )
        return _model


def decode(path: Path) -> np.ndarray | None:
    """Mono 16 kHz samples aligned so that index 0 is the first video frame."""
    with open_container(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        video_start = stream_origin(container.streams.video[0])
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        chunks: list[np.ndarray] = []
        first: float | None = None
        for frame in container.decode(stream):
            if first is None:
                first = frame.time if frame.time is not None else video_start
            chunks.extend(out.to_ndarray().ravel() for out in resampler.resample(frame))
        chunks.extend(out.to_ndarray().ravel() for out in resampler.resample(None))
    if not chunks:
        return None
    samples = np.concatenate(chunks)
    shift = round(((first or 0.0) - video_start) * RATE)
    if shift > 0:
        return np.concatenate([np.zeros(shift, dtype=np.float32), samples])
    return samples[-shift:]


class Soundtrack:
    """Lazy per video audio state. Nothing is decoded until first asked."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._loaded = False
        self._samples: np.ndarray | None = None
        self._levels = np.empty(0)
        self._segments: Iterator[Any] | None = None
        self._lines: list[Line] = []
        self._heard_to = 0.0
        self.language: str | None = None

    def _load(self) -> None:
        if self._loaded:
            return
        self._samples = decode(self._path)
        self._loaded = True
        if self._samples is None or len(self._samples) < SLICE:
            return
        usable = len(self._samples) // SLICE * SLICE
        power = np.square(self._samples[:usable].reshape(-1, SLICE)).mean(axis=1)
        self._levels = 10 * np.log10(power + 1e-10)

    def sound(self, start: float, end: float) -> tuple[bool, list[float]]:
        """(is the window silent, times of moments much louder than the rest)."""
        self._load()
        first = int(start * RATE // SLICE)
        window = self._levels[first : int(np.ceil(end * RATE / SLICE))]
        if not len(window) or window.max() < -55:
            return True, []
        floor = max(float(np.median(self._levels)) + 10, -30.0)
        peaks: list[float] = []
        for offset, level in enumerate(window):
            time = (first + offset) * SLICE / RATE
            if level >= floor and (not peaks or time - peaks[-1] >= 1.0):
                peaks.append(max(start, time))
        return False, peaks[:8]

    def speech(self, start: float, end: float) -> list[Line]:
        """Transcript lines overlapping [start, end), transcribing only as far as needed."""
        self._load()
        if self._samples is None or not len(self._samples):
            return []
        if self._segments is None:
            segments, info = _whisper().transcribe(
                self._samples,
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            self._segments = iter(segments)
            self.language = info.language
        while self._heard_to < end:
            try:
                segment = next(self._segments, None)
            except Exception:
                # A generator that raised is finished for good. Start over next
                # time rather than report the rest of the video as speechless.
                self._segments, self._lines, self._heard_to = None, [], 0.0
                raise
            if segment is None:
                self._heard_to = float("inf")
                break
            text = segment.text.strip()
            if text:
                self._lines.append(Line(segment.start, segment.end, text))
            self._heard_to = segment.start
        return [line for line in self._lines if line.start < end and line.end > start]
