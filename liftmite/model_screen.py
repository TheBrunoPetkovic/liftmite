"""/model: pick one of the models already on this computer. The model server restarts with it."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from rich.text import Text
from textual import events, work
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from . import local_models
from . import server as model_server
from . import theme as C
from .config import Config
from .hardware import GB, Hardware, detect
from .local_models import LocalModel
from .models import human


class ModelScreen(Screen):
    CSS = """
    ModelScreen { background: ansi_default; }
    #modelscroll { height: 1fr; padding: 1 3; scrollbar-size: 0 0; }
    #models { height: auto; }
    """

    def __init__(self, config: Config, current: Optional[Path],
                 on_close: Callable[[Optional[LocalModel]], None]) -> None:
        super().__init__()
        self.config = config
        self.current = current.resolve() if current else None
        self.on_close = on_close
        self.found: Optional[list[LocalModel]] = None   # None while looking
        self.hw: Optional[Hardware] = None
        self.cursor = 0
        self.message = Text()
        self.confirming: Optional[Path] = None          # a model that may not fit needs enter twice

    def compose(self):
        with VerticalScroll(id="modelscroll"):
            yield Static(id="models")

    def on_mount(self) -> None:
        self.draw()
        self.look()

    @work(thread=True, exclusive=True, group="find-models")
    def look(self) -> None:
        hw = detect()
        found = local_models.find_all(model_server.model_folders(self.config))
        self.app.call_from_thread(self._found, found, hw)

    def _found(self, found: list[LocalModel], hw: Hardware) -> None:
        self.found, self.hw = found, hw
        self.cursor = next((i for i, m in enumerate(found) if self.is_current(m)), 0)
        self.draw()

    def is_current(self, model: LocalModel) -> bool:
        return self.current is not None and model.path.resolve() == self.current

    def too_big(self, model: LocalModel) -> bool:
        return bool(self.hw and self.hw.memory and model.memory_needed > self.hw.model_memory())

    def draw(self) -> None:
        out = Text()
        out.append_text(C.pill("choose a model", C.AGENT_PILL, self.config.pill_caps))
        out.append("\n\n")
        if self.found is None:
            out.append("looking for models on this computer…\n", style=C.DIM)
        elif not self.found:
            out.append("No models found. ", style=C.STRONG)
            out.append("Type /setup to download one, or /model /path/to/model.gguf.\n", style=C.GRAY)
        else:
            width = min(48, max(len(m.name) for m in self.found)) + 2
            for i, model in enumerate(self.found):
                selected = i == self.cursor
                usable = not model.problem
                name = model.name if len(model.name) <= 48 else model.name[:47] + "…"
                out.append(" › " if selected else "   ", style=f"bold {C.ACCENT}")
                out.append(name.ljust(width), style=f"bold {C.STRONG}" if selected and usable
                           else C.STRONG if usable else C.DIM)
                out.append(human(model.size).rjust(8) + "   ", style=C.GRAY if usable else C.DIM)
                if self.is_current(model):
                    out.append("in use · ", style=C.ACCENT)
                if model.problem:
                    out.append(model.problem, style=C.DIM)
                elif self.too_big(model):
                    text = "larger than the memory: will read from disk, slower" if model.experts else \
                        f"may not fit: needs about {model.memory_needed / GB:.0f} GB"
                    out.append(text, style=C.WARN)
                    out.append(f" · {model.source}", style=C.DIM)
                else:
                    out.append(model.source, style=C.DIM)
                out.append("\n")
            out.append("\nThe model server restarts with the model you pick; this conversation stays.\n", style=C.GRAY)
        if self.message.plain:
            out.append("\n")
            out.append_text(self.message)
            out.append("\n")
        out.append("\n")
        for i, (key, label) in enumerate([("↑↓", "move"), ("enter", "use this model"), ("esc", "cancel")]):
            if i:
                out.append("  ·  ", style=C.DIM)
            out.append(key, style=f"bold {C.ACCENT}")
            out.append(f" {label}", style=C.GRAY)
        self.query_one("#models", Static).update(out)

    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        if event.key == "escape":
            self.close(None)
        elif self.found and event.key in ("up", "down", "k", "j"):
            self.cursor = (self.cursor + (-1 if event.key in ("up", "k") else 1)) % len(self.found)
            self.message, self.confirming = Text(), None
            self.draw()
            self.query_one("#modelscroll").scroll_to(y=max(0, self.cursor - 5), animate=False)
        elif self.found and event.key == "enter":
            self.pick(self.found[self.cursor])

    def pick(self, model: LocalModel) -> None:
        if model.problem:
            self.message = Text(f"{model.name} cannot be used here: {model.problem}.", style=C.WARN)
        elif self.too_big(model) and not model.experts and self.confirming != model.path:
            self.confirming = model.path
            self.message = Text.assemble(
                (f"{model.name} may not fit in this computer's memory and could make it very slow. ", C.WARN),
                ("Press enter again to use it anyway.", C.GRAY))
        else:
            self.close(None if self.is_current(model) else model)
            return
        self.draw()

    def cancel(self) -> None:
        self.close(None)

    def close(self, model: Optional[LocalModel]) -> None:
        self.app.pop_screen()
        self.on_close(model)
