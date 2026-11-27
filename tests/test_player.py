from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import make_video
from playhead import changes, filmstrip, video
from playhead.player import Library
from playhead.video import VideoError


@pytest.fixture(autouse=True)
def no_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLAYHEAD_SPEECH", "0")


def picture(data: bytes | None) -> Image.Image:
    assert data is not None
    return Image.open(io.BytesIO(data)).convert("RGB")


def test_open_reports_metadata(scenes: Path) -> None:
    _, session = Library().open(str(scenes))
    info = session.info
    assert (info.width, info.height, info.codec) == (640, 360, "h264")
    assert info.duration == pytest.approx(12, abs=0.1)
    assert not info.has_audio


def test_watch_plays_forward_and_ends(scenes: Path) -> None:
    _, session = Library().open(str(scenes))
    first = session.watch(seconds=6)
    assert "PLAYED 0:00.0 -> 0:06.0" in first.text
    assert "Cuts or big jumps near: 0:04" in first.text
    assert first.image is not None
    assert session.position == 6
    second = session.watch(seconds=6)
    assert "PLAYED 0:06.0 -> 0:12.0" in second.text
    assert "END of video." in second.text
    assert session.watch().text.startswith("END.")


def test_still_screen_sends_one_image_then_none(still: Path) -> None:
    _, session = Library().open(str(still))
    first = session.watch(seconds=10)
    assert "1 moment(s) picked" in first.text
    second = session.watch(seconds=10)
    assert second.image is None
    assert "No visible change since the frame at 0:00.0" in second.text


def test_jumping_shows_the_picture_again(still: Path) -> None:
    _, session = Library().open(str(still))
    session.watch(seconds=5)
    assert session.watch(seconds=5, start=15).image is not None


def test_reopening_rewinds(scenes: Path) -> None:
    library = Library()
    video_id, session = library.open(str(scenes))
    session.watch(seconds=5)
    again_id, again = library.open(str(scenes))
    assert again_id == video_id and again is session
    assert again.position == 0 and again.watch(seconds=2).image is not None


def test_detail_levels_limit_moments(scenes: Path) -> None:
    for detail, limit in (("low", 4), ("normal", 9), ("high", 16)):
        _, session = Library().open(str(scenes))
        reply = session.watch(seconds=12, detail=detail)
        count = int(reply.text.split("Filmstrip: ")[1].split()[0])
        assert 2 <= count <= limit
        sheet = picture(reply.image)
        assert max(sheet.size) <= 1920


def test_look_seeks_accurately_and_zooms(scenes: Path) -> None:
    _, session = Library().open(str(scenes))
    for time, channel in ((1.0, 0), (5.5, 1), (11.0, 2)):
        reply = session.look(time)
        pixel = picture(reply.image).getpixel((20, 20))
        assert int(np.argmax(pixel)) == channel, (time, pixel)
    assert session.position == 0
    zoomed = picture(session.look(1.0, region=[0, 0, 0.25, 0.25]).image)
    assert zoomed.size == (640, 360)  # 160x90 source pixels enlarged 4x


def test_look_past_the_end_returns_last_frame(scenes: Path) -> None:
    _, session = Library().open(str(scenes))
    assert "Frame at 0:11.9" in session.look(999).text


def test_skim_covers_the_whole_video(scenes: Path) -> None:
    _, session = Library().open(str(scenes))
    reply = session.skim(frames=6)
    assert "6 glances about 2.0s apart" in reply.text
    assert reply.image is not None


def test_loud_moment_is_reported(beep: Path) -> None:
    _, session = Library().open(str(beep))
    assert "Loud moments: 0:03.0" in session.watch(seconds=6).text


def test_silence_before_the_tone(beep: Path) -> None:
    _, session = Library().open(str(beep))
    assert "Audio: silent." in session.watch(seconds=2).text


@pytest.mark.parametrize(
    "bad",
    ["", "https://example.com/a.mp4", r"\\server\share\a.mp4", "//server/share/a.mp4", "notes.txt", "missing.mp4"],
)
def test_bad_paths_are_rejected(bad: str) -> None:
    with pytest.raises(VideoError):
        video.resolve_path(bad)


def test_playlist_disguised_as_mp4_is_not_followed(tmp_path: Path, scenes: Path) -> None:
    trick = tmp_path / "trick.mp4"
    trick.write_text(f"ffconcat version 1.0\nfile '{scenes.as_posix()}'\n")
    with pytest.raises(VideoError):
        Library().open(str(trick))


def test_corrupt_file_gives_a_readable_error(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"\x00" * 4096)
    with pytest.raises(VideoError):
        Library().open(str(junk))


def test_roots_restriction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenes: Path) -> None:
    monkeypatch.setenv("PLAYHEAD_ROOTS", str(tmp_path))
    with pytest.raises(VideoError, match="outside"):
        video.resolve_path(str(scenes))
    monkeypatch.setenv("PLAYHEAD_ROOTS", str(scenes.parent))
    assert video.resolve_path(str(scenes)) == scenes.resolve()


@pytest.mark.parametrize("bad", [[0.1, 0.1], [2, 0, 1, 1], [0, 0, 0, 1], [float("nan"), 0, 1, 1]])
def test_bad_region_is_rejected(scenes: Path, bad: list[float]) -> None:
    _, session = Library().open(str(scenes))
    with pytest.raises(VideoError):
        session.look(1, region=bad)


def test_bad_numbers_are_rejected(scenes: Path) -> None:
    _, session = Library().open(str(scenes))
    with pytest.raises(VideoError):
        session.watch(seconds=float("inf"))
    with pytest.raises(VideoError):
        session.skim(start=5, end=1)


def test_unknown_id() -> None:
    with pytest.raises(VideoError, match="open_video"):
        Library().get("v00000000")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
@pytest.mark.parametrize("angle", [90, -90, 180])
def test_rotation_matches_ffmpeg(tmp_path: Path, angle: int) -> None:
    def paint(_: float, canvas: np.ndarray) -> None:
        canvas[:180, :320] = (255, 0, 0)  # a single marked corner
        canvas[180:, 320:] = (0, 0, 255)

    flat = make_video(tmp_path / "flat.mp4", 1, paint)
    turned, expected = tmp_path / "turned.mp4", tmp_path / "expected.png"
    run = ["ffmpeg", "-v", "error", "-y"]
    subprocess.run([*run, "-display_rotation", str(angle), "-i", str(flat), "-c", "copy", str(turned)], check=True)
    subprocess.run([*run, "-i", str(turned), "-frames:v", "1", str(expected)], check=True)

    _, session = Library().open(str(turned))
    got = picture(session.look(0).image)
    want = Image.open(expected).convert("RGB")
    assert got.size == want.size
    assert np.abs(np.asarray(got, float) - np.asarray(want, float)).mean() < 6


def test_small_screen_change_is_noticed() -> None:
    blank = Image.new("RGB", (1920, 1080), (30, 30, 30))
    typed = blank.copy()
    typed.paste((230, 230, 230), (400, 500, 640, 530))  # one short line of text
    a, b = changes.thumbnail(blank), changes.thumbnail(typed)
    assert changes.select([a, a, b, b], None, 9, 4.0) == [0, 2]


def test_noise_is_ignored() -> None:
    rng = np.random.default_rng(1)
    base = np.full((96, 96), 100, np.float32)
    noisy = [base + rng.normal(0, 1.5, base.shape).astype(np.float32) for _ in range(20)]
    assert changes.select(noisy, None, 9, 4.0) == [0]


@pytest.mark.parametrize("limit", [1, 2, 4, 9])
def test_thinning_returns_exact_count_in_order(limit: int) -> None:
    thumbs = [np.full((96, 96), (i * 37) % 255, np.float32) for i in range(50)]
    picked = changes.select(thumbs, None, limit, 4.0)
    assert len(picked) == limit == len(set(picked))
    assert picked == sorted(picked)


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (3840, 1080), (320, 240)])
@pytest.mark.parametrize("count", [1, 2, 5, 9, 16])
def test_layout_fits_the_canvas(size: tuple[int, int], count: int) -> None:
    canvas = filmstrip.Canvas(1568, 1_150_000)
    columns, rows, w, h = filmstrip.layout(count, *size, canvas)
    assert columns * rows >= count
    assert columns * w + filmstrip.GAP * (columns - 1) <= 1568
    assert rows * h + filmstrip.GAP * (rows - 1) <= 1568
    assert columns * w * rows * h <= 1_150_000 * 1.01
    assert w <= size[0]


@pytest.mark.parametrize(
    ("seconds", "text"), [(0, "0:00.0"), (59.96, "0:59.9"), (125.4, "2:05.4"), (3661, "1:01:01.0")]
)
def test_clock(seconds: float, text: str) -> None:
    assert filmstrip.clock(seconds) == text
