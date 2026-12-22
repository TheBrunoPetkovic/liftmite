"""/backend: choose the program that runs the model, llama.cpp or Strata."""

from __future__ import annotations

from typing import Callable, Optional

from rich.text import Text
from textual import events, work
from textual.screen import Screen
from textual.widgets import Static

from . import server as model_server
from . import strata
from . import theme as C
from .config import Config
from .llm import server_info


class BackendScreen(Screen):
    CSS = """
    BackendScreen { background: ansi_default; padding: 1 3; }
    #backends { height: auto; }
    """

    def __init__(self, config: Config, on_close: Callable[[Optional[tuple[str, str]]], None]) -> None:
        super().__init__()
        self.config = config
        self.on_close = on_close
        # (backend, Strata model, name shown, detail, problem)
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.cursor = 0

    def compose(self):
        yield Static(Text("looking…", style=C.DIM), id="backends")

    def on_mount(self) -> None:
        self.look()

    @work(thread=True, exclusive=True, group="backends")
    def look(self) -> None:
        rows = []
        llama = server_info(self.config.server_url, timeout=1)
        plan = model_server.llama_plan(self.config)
        model = llama.model_name or (plan.model.stem if plan.model else "")
        rows.append(("llama.cpp", "", "llama.cpp", f"{'running' if llama.online else 'not running'}"
                     + (f" · {model}" if model else ""), "" if llama.online else plan.error))
        running = server_info(self.config.strata_url, timeout=1)
        if running.online and running.service != "strata":
            rows.append(("strata", "", "Strata", "", f"{self.config.strata_url} is used by another program; "
                                                     "set strata_url in config.toml"))
        elif running.online:
            rows.append(("strata", "", "Strata", f"running · {running.model_name or 'model'}", ""))
            if strata.started_by_liftmite():  # one the Strata app runs is changed in the app
                rows += [("strata", m.name, "Strata", f"not running · {m.name}", "")
                         for m in strata.installed() if m.name != running.model_name]
        elif self.config.strata_command:
            rows.append(("strata", "", "Strata", "not running · strata_command from config.toml", ""))
        else:
            models = strata.installed()
            rows += [("strata", m.name, "Strata", f"not running · {m.name}", "") for m in models]
            if not models:
                rows.append(("strata", "", "Strata", "", "no installed model found; install one in the Strata app"))
        self.app.call_from_thread(self._found, rows)

    def _found(self, rows) -> None:
        self.rows = rows
        self.cursor = next((i for i, r in enumerate(rows) if r[0] == self.config.backend), 0)
        self.draw()

    def draw(self, message: str = "") -> None:
        out = Text()
        out.append_text(C.pill("choose a backend", C.AGENT_PILL, self.config.pill_caps))
        out.append("\n\n")
        for i, (backend, _, name, detail, problem) in enumerate(self.rows):
            selected = i == self.cursor
            out.append(" › " if selected else "   ", style=f"bold {C.ACCENT}")
            out.append(name.ljust(12), style=C.DIM if problem else f"bold {C.STRONG}" if selected else C.STRONG)
            if backend == self.config.backend and i == next(
                    n for n, r in enumerate(self.rows) if r[0] == backend):
                out.append("in use · ", style=C.ACCENT)
            out.append(problem or detail, style=C.DIM if problem else C.GRAY)
            out.append("\n")
        out.append("\nllama.cpp runs GGUF models (/model). Strata runs large models on small computers, and reads\n"
                   "prompts more slowly. Switching to one that is not running stops the other, to free the memory.\n", style=C.GRAY)
        if message:
            out.append(f"\n{message}\n", style=C.WARN)
        out.append("\n")
        for i, (key, label) in enumerate([("↑↓", "move"), ("enter", "use"), ("esc", "cancel")]):
            if i:
                out.append("  ·  ", style=C.DIM)
            out.append(key, style=f"bold {C.ACCENT}")
            out.append(f" {label}", style=C.GRAY)
        self.query_one("#backends", Static).update(out)

    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        if event.key == "escape":
            self.close(None)
        elif self.rows and event.key in ("up", "down", "k", "j"):
            self.cursor = (self.cursor + (-1 if event.key in ("up", "k") else 1)) % len(self.rows)
            self.draw()
        elif self.rows and event.key == "enter":
            backend, model, name, _, problem = self.rows[self.cursor]
            if problem:
                self.draw(f"{name} cannot be used: {problem}.")
            else:
                self.close((backend, model))

    def cancel(self) -> None:
        self.close(None)

    def close(self, choice: Optional[tuple[str, str]]) -> None:
        self.app.pop_screen()
        self.on_close(choice)
