"""Safe, on-demand video decoding. Nothing here writes to disk."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image

# The demuxer is forced from the extension so that a playlist or concat script
# renamed to ".mp4" cannot make FFmpeg open other files or URLs.
DEMUXERS = {
    ".mp4": "mov",
    ".m4v": "mov",
    ".mov": "mov",
    ".mkv": "matroska",
    ".webm": "matroska",
    ".avi": "avi",
}


class VideoError(Exception):
    """A problem the calling agent can read and act on."""


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    codec: str
    has_audio: bool


def resolve_path(raw: str) -> Path:
    """Turn a user supplied string into a checked local video path."""
    text = raw.strip().strip('"').strip("'")
    if not text:
        raise VideoError("Path is empty.")
    # Checked before touching the filesystem: merely probing a UNC path makes
    # Windows authenticate to the remote host.
    if text.startswith(("\\\\", "//")):
        raise VideoError("Network (UNC) paths are not allowed. Copy the file locally first.")
    if "://" in text:
        raise VideoError("URLs are not supported. Give the path of a local video file.")

    path = Path(text).expanduser().resolve()
    if str(path).startswith("\\\\"):
        raise VideoError("Network (UNC) paths are not allowed. Copy the file locally first.")
    if path.suffix.lower() not in DEMUXERS:
        raise VideoError(
            f"Unsupported file type '{path.suffix}'. Supported: {', '.join(sorted(DEMUXERS))}."
        )

    roots = [r for r in os.environ.get("PLAYHEAD_ROOTS", "").split(os.pathsep) if r.strip()]
    if roots and not any(path.is_relative_to(Path(r).expanduser().resolve()) for r in roots):
        raise VideoError("That file is outside the folders allowed by PLAYHEAD_ROOTS.")
    if not path.is_file():
        raise VideoError(f"No such file: {path}")
    return path


def open_container(path: Path) -> av.container.InputContainer:
    try:
        return av.open(str(path), format=DEMUXERS[path.suffix.lower()])
    except (av.FFmpegError, OSError) as exc:
        raise VideoError(f"Could not open {path.name}: {exc}") from exc


def _video_stream(container: av.container.InputContainer) -> av.video.stream.VideoStream:
    for stream in container.streams.video:
        # Cover art is stored as a one-frame "video" stream; skip it.
        if not stream.disposition & av.stream.Disposition.attached_pic:
            return stream
    raise VideoError("This file has no video track.")


def stream_origin(stream: av.stream.Stream) -> float:
    if stream.start_time is None or stream.time_base is None:
        return 0.0
    return float(stream.start_time * stream.time_base)


def display_size(frame: av.VideoFrame, sar: float) -> tuple[int, int]:
    """Frame size as a player would show it (pixel aspect and rotation applied)."""
    width, height = max(1, round(frame.width * sar)), frame.height
    if round(frame.rotation / 90) % 2:
        width, height = height, width
    return width, height


def to_image(frame: av.VideoFrame, long_edge: int, sar: float = 1.0) -> Image.Image:
    """Convert a frame to an upright RGB image no larger than long_edge."""
    quarter_turns = round(frame.rotation / 90) % 4
    width, height = max(1, round(frame.width * sar)), frame.height
    scale = min(1.0, long_edge / max(width, height))
    width = max(2, round(width * scale))
    height = max(2, round(height * scale))
    rgb = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
    if quarter_turns:
        rgb = np.rot90(rgb, k=quarter_turns)
    return Image.fromarray(np.ascontiguousarray(rgb))


def probe(path: Path) -> VideoInfo:
    with open_container(path) as container:
        stream = _video_stream(container)
        try:
            frame = next(container.decode(stream))
        except StopIteration:
            raise VideoError("The video track contains no frames.") from None
        except av.FFmpegError as exc:
            raise VideoError(f"Could not decode {path.name}: {exc}") from exc

        duration = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        if duration <= 0 and container.duration is not None:
            duration = container.duration / av.time_base
        if duration <= 0:
            raise VideoError("The file does not report a duration (it may still be recording).")

        width, height = display_size(frame, sample_aspect(stream))
        return VideoInfo(
            path=path,
            duration=duration,
            width=width,
            height=height,
            fps=float(stream.average_rate or 0),
            codec=stream.codec_context.name,
            has_audio=len(container.streams.audio) > 0,
        )


def sample_aspect(stream: av.video.stream.VideoStream) -> float:
    ratio = stream.sample_aspect_ratio
    return float(ratio) if ratio else 1.0


class Reader:
    """One open file that can be played from any point."""

    def __init__(self, path: Path) -> None:
        self._container = open_container(path)
        self._stream = _video_stream(self._container)
        self._stream.thread_type = "AUTO"
        self._origin = stream_origin(self._stream)
        self.sar = sample_aspect(self._stream)

    def __enter__(self) -> Reader:
        return self

    def __exit__(self, *exc: object) -> None:
        self._container.close()

    def frames(self, start: float) -> Iterator[tuple[float, av.VideoFrame]]:
        """Yield (seconds, frame) from the keyframe at or before `start`."""
        time_base = self._stream.time_base
        assert time_base is not None
        try:
            self._container.seek(
                int((max(0.0, start) + self._origin) / time_base),
                stream=self._stream,
                backward=True,
            )
            for frame in self._container.decode(self._stream):
                if frame.pts is not None:
                    yield float(frame.pts * time_base) - self._origin, frame
        except av.FFmpegError as exc:
            raise VideoError(f"Decoding failed near {start:.1f}s: {exc}") from exc

    def play(self, start: float, end: float, rate: float) -> Iterator[tuple[float, av.VideoFrame]]:
        """Yield about `rate` frames per second in [start, end), plus the final frame."""
        step = 1.0 / rate
        due = start
        last: tuple[float, av.VideoFrame] | None = None
        emitted = -1.0
        for time, frame in self.frames(start):
            if time < start - 1e-3:
                continue
            if time >= end - 1e-3:
                break
            last = (time, frame)
            if time >= due - 1e-3:
                emitted = time
                yield time, frame
                while due <= time + 1e-3:
                    due += step
        if last is not None and last[0] != emitted:
            yield last

    def frame_at(self, time: float) -> tuple[float, av.VideoFrame]:
        """The frame on screen at `time` (the last one starting at or before it)."""
        held: tuple[float, av.VideoFrame] | None = None
        for stamp, frame in self.frames(time):
            if stamp > time + 1e-3:
                return held or (stamp, frame)
            held = (stamp, frame)
        if held is None:
            # Asked for a moment past the last frame: back up and take the tail.
            for stamp, frame in self.frames(max(0.0, time - 5.0)):
                held = (stamp, frame)
        if held is None:
            raise VideoError(f"No frame found at {time:.1f}s.")
        return held
