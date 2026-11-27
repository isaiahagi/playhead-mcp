"""Rebuild the PNG and ICO files from assets/icon.svg.

Run with:  uv run --with resvg-py --with pillow python scripts/render_icon.py
"""

from __future__ import annotations

import io
from pathlib import Path

import resvg_py
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "assets" / "icon.svg"


def render(size: int) -> Image.Image:
    svg = SOURCE.read_text(encoding="utf-8")
    data = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size))
    return Image.open(io.BytesIO(data)).convert("RGBA")


def main() -> None:
    render(512).save(ROOT / "assets" / "icon.png", optimize=True)
    packaged = ROOT / "src" / "playhead" / "assets"
    packaged.mkdir(exist_ok=True)
    render(128).save(packaged / "icon-128.png", optimize=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    images = [render(size) for size in sizes]
    images[-1].save(
        ROOT / "assets" / "icon.ico",
        sizes=[(s, s) for s in sizes],
        append_images=images[:-1],
    )


if __name__ == "__main__":
    main()
