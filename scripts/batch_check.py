"""Play every video in a folder from start to end and report speed, cost and errors.

    python scripts/batch_check.py FOLDER --out REPORT_DIR

The report folder holds filmstrips and transcripts of your videos. Keep it private.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import traceback
from pathlib import Path

from PIL import Image

from playhead.player import Library
from playhead.video import DEMUXERS

SKIP = {"node_modules", ".venv", "venv", "site-packages"}


def check(path: Path, out: Path, number: int, window: float) -> dict:
    row: dict = {"number": number, "file": str(path), "mb": round(path.stat().st_size / 1e6, 1)}
    started = time.perf_counter()
    try:
        video_id, session = Library().open(str(path))
        info = session.info
        row.update(seconds=round(info.duration, 1), size=f"{info.width}x{info.height}",
                   fps=round(info.fps, 1), codec=info.codec, audio=info.has_audio)
        row.update(calls=0, images=0, tokens=0, slowest=0.0, speech_lines=0, problems=[])
        transcript: list[str] = []
        while session.position < info.duration - 0.05:
            before = time.perf_counter()
            position = session.position
            reply = session.watch(seconds=window)
            row["slowest"] = max(row["slowest"], round(time.perf_counter() - before, 2))
            row["calls"] += 1
            transcript.append(reply.text)
            if "Audio unavailable" in reply.text or "no frames in this stretch" in reply.text:
                row["problems"].append(reply.text)
            row["speech_lines"] += sum(1 for line in reply.text.splitlines() if line.startswith("  ["))
            if reply.image:
                width, height = Image.open(io.BytesIO(reply.image)).size
                row["images"] += 1
                row["tokens"] += width * height // 750
                (out / f"{number:03d}_{int(position):05d}.jpg").write_bytes(reply.image)
            if session.position <= position:
                raise RuntimeError("playhead did not move")
        session.look(info.duration / 2)
        (out / f"{number:03d}_skim.jpg").write_bytes(session.skim().image or b"")
        (out / f"{number:03d}.txt").write_text("\n\n".join(transcript), encoding="utf-8")
    except Exception:
        row["error"] = traceback.format_exc(limit=4)
    row["took"] = round(time.perf_counter() - started, 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=float, default=10.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted(
        (p for p in args.folder.rglob("*")
         if p.suffix.lower() in DEMUXERS and p.is_file() and not SKIP & set(p.parts)),
        key=lambda p: p.stat().st_size,
    )
    rows = []
    for number, path in enumerate(files, 1):
        row = check(path, args.out, number, args.window)
        rows.append(row)
        (args.out / "report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        status = "ERROR" if "error" in row else "problem" if row.get("problems") else "ok"
        print(f"{number:3}/{len(files)} {status:7} video={row.get('seconds', '?')}s "
              f"took={row['took']}s images={row.get('images', '?')}", flush=True)

    good = [r for r in rows if "error" not in r]
    length = sum(r["seconds"] for r in good)
    took = sum(r["took"] for r in good)
    calls = sum(r["calls"] for r in good)
    print(f"\n{len(good)}/{len(rows)} played to the end, "
          f"{sum(bool(r['problems']) for r in good)} with problems")
    if good:
        print(f"{length / 60:.1f} min of video in {took / 60:.1f} min ({length / took:.1f}x real time)")
        print(f"{calls} watch calls, {sum(r['images'] for r in good)} images, "
              f"~{sum(r['tokens'] for r in good) / max(1, calls):.0f} image tokens per call, "
              f"slowest call {max(r['slowest'] for r in good)}s")


if __name__ == "__main__":
    main()
