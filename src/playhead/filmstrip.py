"""Lay timestamped frames out on one image, which costs far fewer tokens than many."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

GAP = 4


@dataclass(frozen=True)
class Canvas:
    long_edge: int
    pixels: int


def clock(seconds: float) -> str:
    # Truncated like a video player, with slack for floating point error.
    tenths = max(0, int(seconds * 10 + 0.001))
    minutes, tenths = divmod(tenths, 600)
    hours, minutes = divmod(minutes, 60)
    secs = f"{tenths // 10:02d}.{tenths % 10}"
    return f"{hours}:{minutes:02d}:{secs}" if hours else f"{minutes}:{secs}"


def layout(count: int, width: int, height: int, canvas: Canvas) -> tuple[int, int, int, int]:
    """Pick (columns, rows, tile_width, tile_height) giving the largest tiles that fit."""
    aspect = width / height
    best: tuple[float, int, int] | None = None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        tile = min(
            (canvas.long_edge - GAP * (columns - 1)) / columns,
            (canvas.long_edge - GAP * (rows - 1)) / rows * aspect,
            math.sqrt(canvas.pixels * aspect / (columns * rows)),
            float(width),
        )
        if best is None or tile > best[0] + 0.5:
            best = (tile, columns, rows)
    assert best is not None
    tile, columns, rows = best
    tile_width = max(2, int(tile))
    return columns, rows, tile_width, max(2, int(tile_width / aspect))


def render(frames: list[tuple[float, Image.Image]], canvas: Canvas) -> bytes:
    """JPEG of the frames in reading order, each stamped with its time."""
    first = frames[0][1]
    columns, rows, tile_w, tile_h = layout(len(frames), first.width, first.height, canvas)
    sheet = Image.new(
        "RGB",
        (columns * tile_w + GAP * (columns - 1), rows * tile_h + GAP * (rows - 1)),
        (255, 90, 20),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=max(11, min(22, tile_w // 20)))

    for index, (time, image) in enumerate(frames):
        row, column = divmod(index, columns)
        x, y = column * (tile_w + GAP), row * (tile_h + GAP)
        sheet.paste(image.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y))
        label = clock(time)
        left, top, right, bottom = draw.textbbox((x + 5, y + 3), label, font=font)
        draw.rectangle((left - 4, top - 3, right + 4, bottom + 3), fill=(0, 0, 0))
        draw.text((x + 5, y + 3), label, font=font, fill=(255, 255, 255))

    # Unused cells in the last row are black, not separator colour.
    for index in range(len(frames), columns * rows):
        row, column = divmod(index, columns)
        x, y = column * (tile_w + GAP), row * (tile_h + GAP)
        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), fill=(0, 0, 0))
    return jpeg(sheet)


def jpeg(image: Image.Image, quality: int = 82) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()
