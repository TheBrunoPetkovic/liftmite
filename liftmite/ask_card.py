"""The card that opens above the input when the agent asks the user something.

It shows the question and, when the model offered some, two to four answers to choose from. The input
below stays free for an answer in the user's own words.
"""

from __future__ import annotations

import re
from typing import Callable

from rich.text import Text
from textual import events
from textual.containers import Vertical
from textual.widgets import Static

from . import theme as C

class Option(Static):
    def __init__(self, number: int, text: str, on_pick: Callable[[str], None]) -> None:
        super().__init__(classes="askoption")
        self.number, self.text, self.on_pick = number, text, on_pick

    def show(self, selected: bool, typing: bool) -> None:
        # Details in brackets at the end, as in "report.pdf (12 Dec)", are drawn quieter.
        found = re.fullmatch(r"(.+?)(\s+\([^()]+\))", self.text)
        label, detail = found.groups() if found else (self.text, "")
        color = C.DIM if typing else f"bold {C.AGENT_PILL}" if selected else C.STRONG
        self.update(Text.assemble(("› " if selected and not typing else "  ", f"bold {C.ACCENT}"),
                                  (f"{self.number}  ", C.DIM if typing else C.GRAY), (label, color),
                                  (detail, C.DIM if typing else C.GRAY)))

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.on_pick(self.text)


class AskCard(Vertical):
    def __init__(self, question: str, options: list[str], caps: str, on_pick: Callable[[str], None]) -> None:
        super().__init__(id="askcard")
        self.question, self.caps = question, caps
        self.options = [Option(i, text, on_pick) for i, text in enumerate(options, 1)]
        self.selected = 0
        self.typing = False      # the user is writing their own answer
        self.digit = ""          # the number key that made the choice; it may start a typed answer
        self.hint = Static(id="askhint")

    def compose(self):
        yield Static(C.pill("question", C.AGENT_PILL, self.caps))
        yield Static(Text(self.question, style=f"bold {C.STRONG}"), id="askquestion")
        yield from self.options
        yield self.hint

    def on_mount(self) -> None:
        self.draw()

    @property
    def choice(self) -> str:
        return self.options[self.selected].text if self.options else ""

    def move(self, step: int) -> None:
        self.selected, self.digit = (self.selected + step) % len(self.options), ""
        self.draw()

    def pick(self, digit: str) -> None:
        self.selected, self.digit = int(digit) - 1, digit
        self.draw()

    def set_typing(self, typing: bool) -> None:
        if typing != self.typing:
            self.typing = typing
            self.draw()

    def draw(self) -> None:
        for i, option in enumerate(self.options):
            option.show(i == self.selected, self.typing)
        if self.options and not self.typing:
            keys = [("↑↓", "move"), (f"1-{len(self.options)}", "pick"), ("enter", "send"), ("esc", "skip")]
        else:
            keys = [("enter", "send your answer"), ("esc", "skip")]
        hint = Text()
        for i, (key, label) in enumerate(keys):
            if i:
                hint.append(" · ", style=C.DIM)
            hint.append(key, style=C.ACCENT)
            hint.append(f" {label}", style=C.GRAY)
        self.hint.update(hint)
