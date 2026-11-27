"""Decide which moments are worth showing: send changes, not footage."""

from __future__ import annotations

import numpy as np
from PIL import Image

SIDE = 96
BLOCK = 8
# A change confined to one block counts for this fraction of its strength, so a
# new line of text or a moving cursor registers even on a still screen.
LOCAL_WEIGHT = 0.35
# Average frame-to-frame change above this is treated as a hard cut or big jump.
JUMP = 40.0


def thumbnail(image: Image.Image) -> np.ndarray:
    small = image.resize((SIDE, SIDE), Image.Resampling.BOX).convert("RGB")
    return np.asarray(small, dtype=np.float32)


def difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pixel change, taking the strongest colour channel.

    Greyscale alone would miss a red light turning green.
    """
    diff = np.abs(a - b)
    return diff.max(axis=2) if diff.ndim == 3 else diff


def change(a: np.ndarray, b: np.ndarray) -> float:
    """How different two thumbnails look, on a 0-255 scale."""
    diff = difference(a, b)
    cells = SIDE // BLOCK
    blocks = diff.reshape(cells, BLOCK, cells, BLOCK).mean(axis=(1, 3))
    return float(max(diff.mean(), blocks.max() * LOCAL_WEIGHT))


def select(
    thumbs: list[np.ndarray],
    previous: np.ndarray | None,
    max_frames: int,
    threshold: float,
) -> list[int]:
    """Indices of the samples to show.

    `previous` is the last image the agent has already seen. If the screen never
    moves away from it, nothing is returned.
    """
    kept: list[int] = []
    reference = previous
    for index, thumb in enumerate(thumbs):
        if reference is None or change(thumb, reference) >= threshold:
            kept.append(index)
            reference = thumb

    # Show where the window ended up, even if the last step was a subtle one.
    last = len(thumbs) - 1
    if kept and kept[-1] != last and reference is not None:
        if change(thumbs[last], reference) >= threshold / 2:
            kept.append(last)

    if len(kept) <= max_frames:
        return kept
    return _thin(thumbs, kept, max_frames)


def _thin(thumbs: list[np.ndarray], kept: list[int], max_frames: int) -> list[int]:
    """Cut down to max_frames, spending them by both elapsed time and amount of change."""
    if max_frames <= 1:
        return [kept[-1]]
    steps = np.array([change(thumbs[b], thumbs[a]) for a, b in zip(kept, kept[1:])])
    gaps = np.diff(np.array(kept, dtype=np.float64))
    weight = 0.5 * steps / steps.sum() + 0.5 * gaps / gaps.sum()
    position = np.concatenate([[0.0], np.cumsum(weight)])

    chosen: list[int] = []
    for slot, target in enumerate(np.linspace(0.0, position[-1], max_frames)):
        # Leave enough candidates behind for the remaining slots.
        low = chosen[-1] + 1 if chosen else 0
        high = len(kept) - (max_frames - slot)
        nearest = int(np.argmin(np.abs(position - target)))
        chosen.append(min(max(nearest, low), high))
    return [kept[i] for i in chosen]


def activity(thumbs: list[np.ndarray]) -> tuple[str, list[int]]:
    """A one word motion level, and the samples that follow a big visual jump."""
    if len(thumbs) < 2:
        return "still", []
    steps = [change(b, a) for a, b in zip(thumbs, thumbs[1:])]
    jumps = [
        i + 1
        for i, (a, b) in enumerate(zip(thumbs, thumbs[1:]))
        if float(difference(a, b).mean()) >= JUMP
    ]
    typical = float(np.median(steps))
    if max(steps) < 3.0:
        level = "still"
    elif typical < 3.0:
        level = "mostly still"
    elif typical < 14.0:
        level = "moving"
    else:
        level = "fast"
    return level, jumps
