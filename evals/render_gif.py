"""Turns evals/out/demo/frames.jsonl (recorded by demo.py) into a GIF.

Each cell is drawn from its text and colours; the half and full blocks of the mascot are drawn
as rectangles, so the pixel art stays sharp. Long waits are shortened so the GIF stays short.

    python evals/render_gif.py evals/out/demo/frames.jsonl assets/demo.gif
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL_W, CELL_H = 10, 21
BG = "#14161b"          # a dark terminal background
FG = "#c9d1d9"
PAD = 18
MAX_HOLD = 1.8          # a screen that does not change for longer is shown this long (time to read)
SPEED = 1.8             # typing and "Thinking…" frames play this much faster than real time
FIRST_HOLD, LAST_HOLD = 2.0, 4.0
FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Menlo.ttc"]
BOLD_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]


def _font(paths: list[str], size: int):
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT = _font(FONT_PATHS, 16)
BOLD = _font(BOLD_PATHS + FONT_PATHS, 16)


# Box-drawing characters are drawn as lines: font glyphs leave gaps between cells.
LINES = {"─": "lr", "━": "lr", "│": "tb", "┃": "tb", "╭": "rb", "╮": "lb", "╰": "rt", "╯": "lt",
         "┌": "rb", "┐": "lb", "└": "rt", "┘": "lt", "├": "tbr", "┤": "tbl", "┬": "lrb", "┴": "lrt"}


def _line(d: ImageDraw.ImageDraw, ch: str, left: int, top: int, color: str) -> None:
    cx, cy = left + CELL_W // 2, top + CELL_H // 2
    ends = {"l": (left, cy), "r": (left + CELL_W, cy), "t": (cx, top), "b": (cx, top + CELL_H)}
    for side in LINES[ch]:
        d.line((cx, cy) + ends[side], fill=color, width=1)


def draw_frame(frame: dict) -> Image.Image:
    w, h = frame["w"], frame["h"]
    img = Image.new("RGB", (w * CELL_W + 2 * PAD, h * CELL_H + 2 * PAD), BG)
    d = ImageDraw.Draw(img)
    for y, row in enumerate(frame["rows"]):
        x = 0
        for text, fg, bg, bold, underline in row:
            for ch in text:
                left, top = PAD + x * CELL_W, PAD + y * CELL_H
                box = (left, top, left + CELL_W, top + CELL_H)
                if bg:
                    d.rectangle(box, fill=bg)
                color = fg or FG
                if ch == "█":
                    d.rectangle(box, fill=color)
                elif ch == "▀":
                    d.rectangle((left, top, left + CELL_W, top + CELL_H // 2), fill=color)
                elif ch == "▄":
                    d.rectangle((left, top + CELL_H // 2, left + CELL_W, top + CELL_H), fill=color)
                elif ch in LINES:
                    _line(d, ch, left, top, color)
                elif ch != " ":
                    d.text((left, top + 2), ch, font=BOLD if bold else FONT, fill=color)
                if underline and ch != " ":
                    d.line((left, top + CELL_H - 3, left + CELL_W, top + CELL_H - 3), fill=color)
                x += 1
    return img


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    frames = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    tmp = Path(tempfile.mkdtemp())
    lines = []
    for i, frame in enumerate(frames):
        draw_frame(frame).save(tmp / f"{i:05d}.png")
        if i == 0:
            hold = FIRST_HOLD
        elif i == len(frames) - 1:
            hold = LAST_HOLD
        else:
            gap = frames[i + 1]["t"] - frame["t"]
            hold = MAX_HOLD if gap >= 1.0 else max(0.04, gap / SPEED)
        lines += [f"file '{tmp / f'{i:05d}.png'}'", f"duration {hold:.2f}"]
    lines.append(f"file '{tmp / f'{len(frames) - 1:05d}.png'}'")
    (tmp / "list.txt").write_text("\n".join(lines) + "\n")
    dst.parent.mkdir(parents=True, exist_ok=True)
    scale = "scale=880:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"),
                    "-vf", f"{scale},split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                           "[b][p]paletteuse=dither=none:diff_mode=rectangle", "-vsync", "vfr", str(dst)], check=True)
    shutil.rmtree(tmp)
    print(f"{len(frames)} frames -> {dst} ({dst.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
