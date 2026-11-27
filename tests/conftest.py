"""Synthetic test videos, generated on the fly so the repo holds no media."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

FPS = 24
Painter = Callable[[float, np.ndarray], None]


def make_video(
    path: Path,
    seconds: float,
    paint: Painter,
    size: tuple[int, int] = (640, 360),
    audio: np.ndarray | None = None,
) -> Path:
    width, height = size
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"g": str(FPS * 2)}
        sound = container.add_stream("aac", rate=16_000, layout="mono") if audio is not None else None
        for index in range(round(seconds * FPS)):
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            paint(index / FPS, canvas)
            frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
        if sound is not None and audio is not None:
            for offset in range(0, len(audio), 1024):
                chunk = audio[offset : offset + 1024].astype(np.float32).reshape(1, -1)
                frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
                frame.sample_rate = 16_000
                frame.pts = offset
                frame.time_base = Fraction(1, 16_000)
                container.mux(sound.encode(frame))
            container.mux(sound.encode(None))
    return path


def paint_scenes(time: float, canvas: np.ndarray) -> None:
    """Red for 4s, then green for 4s, then blue with a square sliding across."""
    if time < 4:
        canvas[:] = (200, 30, 30)
    elif time < 8:
        canvas[:] = (30, 170, 40)
    else:
        canvas[:] = (30, 40, 200)
        x = int((time - 8) / 4 * 500)
        canvas[130:230, x : x + 100] = (255, 255, 255)


@pytest.fixture(scope="session")
def media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def scenes(media: Path) -> Path:
    return make_video(media / "scenes.mp4", 12, paint_scenes)


@pytest.fixture(scope="session")
def still(media: Path) -> Path:
    def paint(_: float, canvas: np.ndarray) -> None:
        canvas[:] = (90, 90, 90)
        canvas[50:90, 40:400] = (240, 240, 240)

    return make_video(media / "still.mp4", 25, paint)


@pytest.fixture(scope="session")
def beep(media: Path) -> Path:
    """Quiet for 6 seconds apart from a loud tone from 3.0s to 3.5s."""
    audio = np.random.default_rng(0).normal(0, 0.001, 16_000 * 6)
    tone = np.sin(2 * np.pi * 880 * np.arange(8_000) / 16_000) * 0.8
    audio[48_000:56_000] = tone
    return make_video(media / "beep.mp4", 6, paint_scenes, audio=audio)
