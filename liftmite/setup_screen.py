"""First-run setup: looks at the computer, offers models that fit, downloads one and starts the server.

It opens by itself when liftmite finds no model or no llama-server, and with /setup or
`liftmite setup` at any time. Steps: pick a model → llama-server (installed with Homebrew if
the user agrees) → download → save model_file in config.toml → start the server.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional

from rich.text import Text
from textual import events, work
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from . import models
from . import server as model_server
from . import theme as C
from .config import Config, models_folder, set_config_value
from .hardware import GB, Hardware, detect
from .llm import server_info

BAR_WIDTH = 32


class SetupScreen(Screen):
    CSS = f"""
    SetupScreen {{ background: ansi_default; }}
    #setupscroll {{ height: 1fr; padding: 1 3; scrollbar-size: 0 0; }}
    #setup {{ height: auto; }}
    """

    def __init__(self, config: Config, first_run: bool, on_close: Callable[[str], None]) -> None:
        super().__init__()
        self.config = config
        self.first_run = first_run
        self.on_close = on_close
        self.hw: Optional[Hardware] = None
        self.options: list[models.Option] = []
        self.cursor = 0
        self.step = "pick"           # pick · own · install · working · done
        self.lines: list[Text] = []  # finished steps, shown under the choice
        self.live = Text()           # the step in progress
        self.question = Text()       # a Y/n question, when one waits
        self.footer = Text()
        self.result = "skipped"
        self.stop = threading.Event()
        self.chosen: Optional[models.ModelChoice] = None

    def compose(self):
        with VerticalScroll(id="setupscroll"):
            yield Static(id="setup")

    def on_mount(self) -> None:
        self.hw = detect(models_folder(self.config))
        self.options = models.options(self.hw)
        self.cursor = next((i for i, o in enumerate(self.options) if o.recommended), 0)
        self.render_view()

    # --- drawing

    def render_view(self) -> None:
        out = Text()
        out.append_text(C.pill("liftmite setup", C.AGENT_PILL, self.config.pill_caps))
        out.append("\n\n")
        if self.first_run:
            out.append("No model is set up yet. Pick one that fits this computer and liftmite downloads it.\n\n",
                       style=C.STRONG)
        out.append("This computer  ", style=C.GRAY)
        out.append(self.hw.summary() if self.hw else "…", style=C.STRONG)
        out.append("\n")
        if self.hw:
            out.append("For a model   ", style=C.GRAY)
            out.append(f"about {self.hw.model_memory() / GB:.0f} GB, leaving the rest for the system and apps\n",
                       style=C.GRAY)
        out.append("\n")
        if self.step in ("pick", "own"):
            out.append_text(self._list())
        else:
            name = self.chosen.name if self.chosen else "your own model"
            out.append("Model  ", style=C.GRAY)
            out.append(name, style=f"bold {C.STRONG}")
            out.append("\n\n")
            for line in self.lines:
                out.append_text(line)
                out.append("\n")
            if self.live.plain:
                out.append_text(self.live)
                out.append("\n")
            if self.question.plain:
                out.append("\n")
                out.append_text(self.question)
                out.append("\n")
        if self.step == "own":
            out.append("\n")
            out.append("Using a model you already have\n", style=f"bold {C.STRONG}")
            out.append("Set its path in ~/.liftmite/config.toml, for example:\n", style=C.GRAY)
            out.append('  model_file = "/path/to/model.gguf"\n', style=C.CODE)
            out.append("liftmite then starts llama-server with it. Any chat model in GGUF format works.\n", style=C.GRAY)
        out.append("\n")
        out.append_text(self.footer or self._keys())
        self.query_one("#setup", Static).update(out)

    def _list(self) -> Text:
        out = Text()
        out.append("Pick a model\n", style=f"bold {C.STRONG}")
        width = max(len(o.model.name) for o in self.options) + 2
        for i, option in enumerate(self.options):
            selected = i == self.cursor and self.step == "pick"
            out.append(" › " if selected else "   ", style=f"bold {C.ACCENT}")
            out.append(f"{i + 1} ", style=C.DIM)
            name_style = f"bold {C.STRONG}" if selected else (C.STRONG if option.fits else C.DIM)
            out.append(option.model.name.ljust(width), style=name_style)
            out.append(models.human(option.model.size).rjust(8) + "   ", style=C.GRAY if option.fits else C.DIM)
            if option.recommended:
                out.append_text(C.pill("recommended", C.ACCENT, self.config.pill_caps))
                out.append(" ")
            saved = models_folder(self.config) / option.model.file
            if saved.is_file() and saved.stat().st_size == option.model.size:
                out.append("downloaded · ", style=C.ACCENT)
            if option.fits:
                out.append(option.model.note, style=C.GRAY)
            else:
                out.append(f"too big here: {option.reason}", style=C.DIM)
            out.append("\n")
        own = len(self.options)
        selected = self.cursor == own and self.step in ("pick", "own")
        out.append(" › " if selected else "   ", style=f"bold {C.ACCENT}")
        out.append(f"{own + 1} ", style=C.DIM)
        out.append("I already have a model", style=f"bold {C.STRONG}" if selected else C.STRONG)
        out.append("\n")
        return out

    def _keys(self) -> Text:
        keys = {
            "pick": [("↑↓", "move"), ("enter", "download"), ("esc", "skip setup")],
            "own": [("esc", "back")],
            "install": [("y", "install"), ("n", "skip")],
            "working": [("esc", "stop")],
            "done": [("enter", "start chatting" if self.result == "ready" else "close")],
        }[self.step]
        out = Text()
        for i, (key, label) in enumerate(keys):
            if i:
                out.append("  ·  ", style=C.DIM)
            out.append(key, style=f"bold {C.ACCENT}")
            out.append(f" {label}", style=C.GRAY)
        return out

    @staticmethod
    def _bar(fraction: float) -> Text:
        filled = int(round(fraction * BAR_WIDTH))
        return Text.assemble(("█" * filled, C.TEAL), ("░" * (BAR_WIDTH - filled), C.TRACK))

    def _ok(self, text: str) -> Text:
        return Text.assemble(("✓ ", f"bold {C.ACCENT}"), (text, C.STRONG))

    def _fail(self, text: str) -> Text:
        return Text.assemble(("✕ ", f"bold {C.DANGER}"), (text, C.STRONG))

    # --- keys

    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        key = event.key
        if self.step == "pick":
            count = len(self.options) + 1
            if key in ("up", "k"):
                self.cursor = (self.cursor - 1) % count
            elif key in ("down", "j"):
                self.cursor = (self.cursor + 1) % count
            elif key.isdigit() and 1 <= int(key) <= count:
                self.cursor = int(key) - 1
            elif key == "enter":
                self.choose()
                return
            elif key == "escape":
                self.close("skipped")
                return
            self.render_view()
        elif self.step == "own":
            if key in ("escape", "enter"):
                self.step = "pick"
                self.render_view()
        elif self.step == "install":
            if key in ("y", "Y", "enter"):
                self.question = Text()
                self.step = "working"
                self.install_llama_cpp()
            elif key in ("n", "N", "escape"):
                self.question = Text()
                self.lines.append(self._fail("llama-server is not installed; install it later with: "
                                             "brew install llama.cpp"))
                self.step = "working"
                self.run_download(start_server=False)
            self.render_view()
        elif self.step == "working":
            if key == "escape":
                self.stop.set()
                self.live = Text("stopping…", style=C.DIM)
                self.render_view()
        elif self.step == "done":
            if key in ("enter", "escape"):
                self.close(self.result)

    def cancel(self) -> None:
        """ctrl+c: stop what runs, or leave the setup."""
        if self.step == "working":
            self.stop.set()
        elif self.step in ("pick", "own", "done", "install"):
            self.close(self.result)

    def close(self, result: str) -> None:
        self.stop.set()
        self.app.pop_screen()
        self.on_close(result)

    # --- steps

    def choose(self) -> None:
        if self.cursor == len(self.options):
            self.step = "own"
            self.render_view()
            return
        option = self.options[self.cursor]
        if not option.fits:
            self.footer = Text.assemble((f"{option.model.name} is too big for this computer ({option.reason}). ",
                                         C.WARN), ("Pick another one.", C.GRAY))
            self.render_view()
            self.footer = Text()
            return
        self.chosen = option.model
        self.step = "working"
        if model_server.find_llama_server() or self.config.server_command:
            self.lines.append(self._ok("llama-server is installed"))
            self.run_download(start_server=True)
        elif platform.system() == "Darwin" and shutil.which("brew"):
            self.step = "install"
            self.question = Text.assemble(("llama-server runs the model and is not installed yet. ", C.STRONG),
                                          ("Install llama.cpp with Homebrew now? ", C.STRONG),
                                          ("Y", f"bold {C.ACCENT}"), ("/n", C.GRAY))
        else:
            self.lines.append(self._fail("llama-server is not installed. Get it from "
                                         "https://github.com/ggml-org/llama.cpp (or brew install llama.cpp), "
                                         "then open liftmite again"))
            self.run_download(start_server=False)
        self.render_view()

    @work(thread=True, exclusive=True, group="setup-install")
    def install_llama_cpp(self) -> None:
        self._live(Text("installing llama.cpp with Homebrew…", style=C.DIM))
        try:
            process = subprocess.Popen(["brew", "install", "llama.cpp"], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for raw in process.stdout or []:
                line = raw.strip()
                if line:
                    self._live(Text.assemble(("installing llama.cpp · ", C.DIM), (line[:90], C.GRAY)))
                if self.stop.is_set():
                    process.terminate()
                    break
            code = process.wait()
        except OSError as error:
            code, line = 1, str(error)
        if model_server.find_llama_server():
            self._add(self._ok("llama.cpp installed with Homebrew"))
            self.app.call_from_thread(self.run_download, True)
        else:
            self._add(self._fail(f"installing llama.cpp did not work (exit code {code}). "
                                 "Try in a terminal: brew install llama.cpp"))
            self.app.call_from_thread(self.run_download, False)

    def run_download(self, start_server: bool) -> None:
        self.download_and_start(start_server)

    @work(thread=True, exclusive=True, group="setup-download")
    def download_and_start(self, start_server: bool) -> None:
        model = self.chosen
        folder = models_folder(self.config)
        name = f"{model.name} ({models.human(model.size)})"

        def progress(p: models.Progress) -> None:
            detail = f"  {models.human(p.done)} / {models.human(p.total)}"
            if p.speed:
                detail += f" · {p.speed / 1024 / 1024:.0f} MB/s · {p.eta}"
            self._live(Text.assemble(("downloading ", C.GRAY), (name, C.STRONG), "\n  ",
                                     self._bar(p.fraction), (detail, C.GRAY)))

        try:
            path = models.download(model, folder, progress, self.stop.is_set)
        except models.DownloadError as error:
            self._live(Text())
            self._add(self._fail(f"download: {error}"))
            self._finish("failed")
            return
        self._live(Text())
        self._add(self._ok(f"downloaded to {path}"))
        set_config_value("model_file", str(path))
        self.config.model_file = str(path)
        self._add(self._ok("saved as model_file in ~/.liftmite/config.toml"))
        if not start_server:
            self._finish("saved")
            return
        if self.config.backend != "llama.cpp":
            self._add(Text.assemble(("· ", C.DIM), ("liftmite is using Strata now. ", C.STRONG),
                                    ("Type /backend llama.cpp to run this model.", C.GRAY)))
            self._finish("saved")
            return
        if server_info(self.config.server_url, timeout=1).online:
            self._add(Text.assemble(("· ", C.DIM), ("A model server is already running. ", C.STRONG),
                                    ("The new model is used the next time it starts: quit the running server, "
                                     "then open liftmite again.", C.GRAY)))
            self._finish("saved")
            return
        plan = model_server.llama_plan(self.config)
        if plan.error:
            self._add(self._fail(plan.error))
            self._finish("saved")
            return
        started = time.monotonic()
        self._live(Text(f"starting the model server ({model.name})…", style=C.DIM))
        try:
            process = model_server.start(plan)
            ready, error = model_server.wait_until_ready(self.config.server_url, process, self.stop.is_set)
        except OSError as exc:
            ready, error = False, str(exc)
        if model_server.closing.is_set():
            return
        self._live(Text())
        if ready:
            self._add(self._ok(f"model server ready in {time.monotonic() - started:.0f} s · it stops when "
                               "you exit liftmite; log: ~/.liftmite/llama-server.log"))
            self._finish("ready")
        else:
            self._add(self._fail(f"the model server did not start: {error}"))
            self._finish("saved")

    # --- thread-safe updates

    def _live(self, text: Text) -> None:
        def apply() -> None:
            self.live = text
            self.render_view()
        self.app.call_from_thread(apply)

    def _add(self, line: Text) -> None:
        def apply() -> None:
            self.lines.append(line)
            self.render_view()
        self.app.call_from_thread(apply)

    def _finish(self, result: str) -> None:
        def apply() -> None:
            self.result = result
            self.step = "done"
            if result == "ready":
                self.lines.append(Text.assemble(("\nAll set. ", f"bold {C.ACCENT}"),
                                                ("Press enter and ask liftmite anything.", C.STRONG)))
            self.render_view()
        self.app.call_from_thread(apply)
