"""Speech is transcribed only as far as playback has reached (stand-in model)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import make_video, paint_scenes
from playhead import audio, player


class FakeWhisper:
    def __init__(self) -> None:
        self.produced = 0
        self.runs = 0

    def transcribe(self, samples: object, **_: object) -> tuple[Iterator[object], object]:
        self.runs += 1

        def segments() -> Iterator[object]:
            for start, end, text in ((0.5, 1.5, "one"), (1.8, 2.6, "two"), (4.0, 5.0, "three")):
                self.produced += 1
                yield SimpleNamespace(start=start, end=end, text=f" {text}")

        return segments(), SimpleNamespace(language="en")


@pytest.fixture(scope="module")
def noisy(media: Path) -> Path:
    """Six seconds of audible hiss, so no window counts as silent."""
    audio_track = np.random.default_rng(2).normal(0, 0.05, 16_000 * 6)
    return make_video(media / "noisy.mp4", 6, paint_scenes, audio=audio_track)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeWhisper:
    model = FakeWhisper()
    monkeypatch.setattr(audio, "_whisper", lambda: model)
    monkeypatch.setattr(player, "speech_enabled", lambda: True)
    return model


def test_speech_follows_the_playhead(noisy: Path, fake: FakeWhisper) -> None:
    _, session = player.Library().open(str(noisy))

    first = session.watch(seconds=2).text
    assert "[0:00.5] one" in first and "[0:01.8] two" in first and "three" not in first
    assert fake.produced == 3  # reads one segment ahead to know the window is covered

    second = session.watch(seconds=2).text
    assert "[0:01.8] (continued) two" in second and "one" not in second

    third = session.watch(seconds=2).text
    assert "[0:04.0] three" in third
    assert fake.runs == 1


def test_audio_failure_keeps_the_picture(beep: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise RuntimeError("model missing")

    monkeypatch.setattr(audio, "_whisper", broken)
    monkeypatch.setattr(player, "speech_enabled", lambda: True)
    _, session = player.Library().open(str(beep))
    reply = session.watch(seconds=6)
    assert reply.image is not None
    assert "Audio unavailable: RuntimeError: model missing" in reply.text


def test_speech_recovers_after_a_mid_file_error(noisy: Path, fake: FakeWhisper, monkeypatch: pytest.MonkeyPatch) -> None:
    good = fake.transcribe

    def flaky(samples: object, **kwargs: object) -> tuple[Iterator[object], object]:
        segments, info = good(samples, **kwargs)

        def cut_off() -> Iterator[object]:
            yield next(segments)
            raise RuntimeError("out of memory")

        return (cut_off() if fake.runs == 1 else segments), info

    monkeypatch.setattr(fake, "transcribe", flaky)
    _, session = player.Library().open(str(noisy))
    assert "out of memory" in session.watch(seconds=6).text
    again = session.watch(seconds=6, start=0).text
    assert "one" in again and "three" in again
