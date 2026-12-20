"""Records a short demo of liftmite for the README.

Runs the real UI with the real model, types three requests and records the screen as frames
(text and colours of every cell, not pixels) in evals/out/demo/frames.jsonl. evals/render_gif.py
turns the frames into a GIF.

Run it with evals/run_demo.command (double-click in Finder), or:
    cd evals/sandbox && ../../.venv/bin/python ../demo.py
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.segment import Segment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from liftmite.config import load_config  # noqa: E402

import autopilot  # noqa: E402
import fixtures  # noqa: E402
from autopilot import SANDBOX, Autopilot  # noqa: E402
from scenarios import Scenario  # noqa: E402

PROMPTS = [
    "Read todo.txt and tell me what is most urgent.",
    "Create a file shopping.txt with milk, eggs and bread, one per line.",
    "Search the web: what is the latest stable version of Python?",
]
FRAME_EVERY = 0.2   # seconds between captures; unchanged screens are not stored again


def _hex(color, foreground: bool):
    if color is None or color.is_default:
        return None
    return color.get_truecolor(foreground=foreground).hex


class Demo(Autopilot):
    def __init__(self, config, out: Path) -> None:
        super().__init__(config, [], out)
        self.frames = open(out / "frames.jsonl", "w", encoding="utf-8")
        self.last = ""
        self.started = time.monotonic()

    def capture(self) -> None:
        width, height = self.size
        console = Console(width=width, height=height, file=io.StringIO(), force_terminal=True,
                          color_system="truecolor", record=True, legacy_windows=False, safe_box=False)
        console.print(self.screen._compositor.render_update(full=True, screen_stack=self._background_screens))
        rows = []
        for line in Segment.split_and_crop_lines(console._record_buffer, width, pad=True):
            row = []
            for seg in line:
                if seg.control or not seg.text:
                    continue
                style = seg.style
                fg = _hex(style.color, True) if style else None
                bg = _hex(style.bgcolor, False) if style else None
                if style and style.reverse:
                    fg, bg = bg, fg
                row.append([seg.text, fg, bg, bool(style and style.bold), bool(style and style.underline)])
            rows.append(row)
        key = json.dumps(rows)
        if key != self.last:
            self.last = key
            self.frames.write(json.dumps({"t": round(time.monotonic() - self.started, 2),
                                          "w": width, "h": height, "rows": rows}) + "\n")
            self.frames.flush()

    async def drive(self) -> None:
        fixtures.build(SANDBOX)
        self.set_interval(FRAME_EVERY, self.capture)
        for _ in range(100):
            if self.server_online is not None:
                break
            await asyncio.sleep(0.3)
        await asyncio.sleep(2.5)  # the banner
        scenario = Scenario("demo", "demo", PROMPTS, lambda r: (True, ""), timeout=300)
        self.rec = {"answers": [], "turns": [], "calls": [], "cards": [], "questions": 0}
        deadline = time.monotonic() + scenario.timeout
        for prompt in PROMPTS:
            await self.type_and_send(prompt)
            await self.wait_until_done(scenario, deadline)
            await asyncio.sleep(2.5)  # time to read the answer
        await asyncio.sleep(1.5)
        self.capture()
        self.frames.close()
        (self.out / "progress.txt").write_text("done\n")
        self.exit()


def main() -> None:
    if Path.cwd().resolve() != SANDBOX.resolve():
        sys.exit(f"Run this from {SANDBOX}.")
    autopilot.TYPE_DELAY = 0.04   # slower typing, so it reads like a person typing
    autopilot.PAUSE = 2.0         # the risk card stays on screen a little longer
    out = HERE / "out" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    Demo(load_config(), out).run()


if __name__ == "__main__":
    main()
