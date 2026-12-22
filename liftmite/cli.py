"""Full-screen terminal app. Run with: liftmite"""

from __future__ import annotations

import os
import shlex
import signal
import threading
import time
from datetime import datetime
from typing import Callable, Optional, Sequence

from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Input, Static

from . import __version__
from . import theme as C
from .banner import WIDTH as BANNER_WIDTH
from .banner import banner_text
from pathlib import Path

from .agent import ASK_DANGEROUS, PERMISSION_MODES, Agent, Outcome, Permissions
from .config import SESSIONS_DIR, TRACES_DIR, Config, load_config, set_config_value
from .conversation import Conversation, new_session_id
from .llm import LLMError, chat_stream, count_tokens, server_info
from .markup import render_text
from .compaction import compact, needs_compaction, pick_block
from .prompt import build_prompt, estimate_prompt_tokens
from .system_prompt import system_prompt
from .tools import REGISTRY, Tool, Workspace
from .tools import web as web_tools
from .tools.edit import undo
from .tools.router import EmbeddingRouter
from .web.browser import shutdown_browser
from .tracing import TraceWriter
from . import server as model_server
from .setup_screen import SetupScreen
from .add_mcp_screen import AddMcpScreen
from .local_models import LocalModel, describe
from .model_screen import ModelScreen
from .backend_screen import BackendScreen
from .actions import SKIPPED
from .ask_card import AskCard
from . import strata
from .mcp import MCPManager, ServerStatus

# Slash commands, grouped. Each entry: (name, description).
COMMANDS: list[tuple[str, list[tuple[str, str]]]] = [
    ("CHAT", [("clear", "start a new conversation"), ("compact", "summarize older messages now"),
              ("undo", "take back the last change to a file")]),
    ("AGENT", [("backend", "what runs the model: llama.cpp or Strata"),
               ("model", "switch to another model on this computer"),
               ("thinking", "turn the model's reasoning on or off"),
               ("tool_embeddings", "choose tools by meaning (needs the embedding server)"),
               ("permissions", "when liftmite asks before acting")]),
    ("OTHER", [("add_mcp", "connect an app (MCP server)"), ("mcp", "connected apps (MCP servers); /mcp reload"), ("setup", "pick and download a model"), ("trace", "where this session's trace is"), ("help", "commands and keys"), ("exit", "quit liftmite")]),
]


def fuzzy_match(query: str, name: str) -> Optional[list[int]]:
    """Positions in name that match query as a subsequence, or None if it does not match."""
    hits, start = [], 0
    for ch in query.lower():
        pos = name.lower().find(ch, start)
        if pos < 0:
            return None
        hits.append(pos)
        start = pos + 1
    return hits


# ---------------------------------------------------------------- message boxes


class TopBorder(Static):
    """Top edge of a message box: ╭─ pill ──────── 16:34 ─╮"""

    def __init__(self, label: str, pill_color: str, border_color: str, caps: str) -> None:
        super().__init__()
        self.label, self.pill_color, self.border_color, self.caps = label, pill_color, border_color, caps
        self.time = datetime.now().strftime("%H:%M")

    def render(self) -> Text:
        left = Text("╭─", style=self.border_color) + C.pill(self.label, self.pill_color, self.caps)
        left.append("─", style=self.border_color)
        right = Text.assemble((f" {self.time} ", C.DIM), ("─╮", self.border_color))
        fill = max(0, self.size.width - left.cell_len - right.cell_len)
        return left + Text("─" * fill, style=self.border_color) + right


class MessageBox(Vertical):
    """A rounded box with a pill in its top edge; the body widgets go inside."""

    def __init__(self, label: str, pill_color: str, border_color: str, caps: str) -> None:
        super().__init__(classes="msg")
        self.top = TopBorder(label, pill_color, border_color, caps)
        self.body = Vertical(classes="body")
        self.body.styles.border = ("round", border_color)
        self.body.styles.border_top = ("none", border_color)

    def compose(self) -> ComposeResult:
        yield self.top
        yield self.body


class UserMessage(MessageBox):
    def __init__(self, text: str, caps: str) -> None:
        super().__init__("you", C.USER_PILL, C.USER_BORDER, caps)
        self.text = text

    def on_mount(self) -> None:
        self.body.mount(Static(render_text(self.text), classes="text"))


class Shimmer(Static):
    """"Thinking…" with a brighter highlight sweeping across it."""

    WORD = "Thinking…"

    def on_mount(self) -> None:
        self.position = 0
        self.timer = self.set_interval(0.09, self.tick)

    def tick(self) -> None:
        self.position = (self.position + 1) % (len(self.WORD) + 6)
        self.refresh()

    def render(self) -> Text:
        out = Text()
        for i, ch in enumerate(self.WORD):
            distance = abs(i - self.position)
            color = "#ffffff" if distance == 0 else C.AGENT_PILL if distance == 1 else C.GRAY
            out.append(ch, style=color)
        return out


SPINNER = "◐◓◑◒"
PANEL_LINES = 12


class ToolLine(Vertical):
    """One tool call: "◐ read_file  notes.txt", then "└ 7 lines". Click it to see the full result."""

    def __init__(self, name: str, arg: str) -> None:
        super().__init__(classes="toolline")
        self.tool_name, self.arg = name, arg
        self.state = "running"   # running | ok | failed
        self.summary = ""
        self.output = ""
        self.frame = 0
        self.head = Static("", classes="toolhead")
        self.panel = Static("", classes="toolpanel")

    def compose(self) -> ComposeResult:
        yield self.head
        yield self.panel

    def on_mount(self) -> None:
        self.panel.display = False
        self.timer = self.set_interval(0.15, self._spin)
        self._draw()

    def _spin(self) -> None:
        if self.state == "running":
            self.frame += 1
            self._draw()

    def _draw(self) -> None:
        arg = self.arg if len(self.arg) <= 60 else self.arg[:59] + "…"
        if self.state == "failed":
            line = Text.assemble(("✗ ", C.GRAY), (self.tool_name, f"bold {C.GRAY}"), (f"  {arg}", C.DIM))
        else:
            icon = (SPINNER[self.frame % len(SPINNER)], C.TEAL) if self.state == "running" else ("✓ ", C.ACCENT)
            if self.state == "running":
                icon = (icon[0] + " ", C.TEAL)
            line = Text.assemble(icon, (self.tool_name, f"bold {C.TEXT}"), (f"  {arg}", C.GRAY))
        if self.tool_name == "ask_user":
            if self.state == "running":  # the card above the input shows the question
                self.head.update(Text.assemble(("? ", C.WARN), ("waiting for your answer…", C.GRAY)))
                return
            line = Text.assemble(("? ", C.WARN), (self.arg, C.STRONG))
        sub = self.summary or "working…"
        color = C.DIM if self.state != "ok" else C.GRAY
        self.head.update(line + Text("\n") + Text.assemble(("  └ ", C.DIM), (sub, color)))

    def finish(self, ok: bool, summary: str, output: str) -> None:
        self.state = "ok" if ok else "failed"
        self.summary, self.output = summary, output
        self.timer.stop()
        lines = output.splitlines()
        shown = lines[:PANEL_LINES]
        more = len(lines) - len(shown)
        panel = Text("\n".join(shown), style=C.GRAY)
        if more > 0:
            panel.append(f"\n… {more} more line{'s' if more != 1 else ''}", style=C.DIM)
        self.panel.update(panel)
        self._draw()

    def on_click(self) -> None:
        if self.output and self.state != "running":
            self.panel.display = not self.panel.display


class RiskCard(Static):
    """Asks before an action that changes something: risk pill, what, the consequence, y / a / n."""

    def __init__(self, tool: Tool, arg: str, consequence: str, caps: str, risk: str = "") -> None:
        super().__init__(classes="riskcard")
        self.tool, self.arg, self.consequence, self.caps, self.risk = tool, arg, consequence, caps, risk

    def render(self) -> Text:
        head = Text()
        head.append_text(C.pill(self.risk or self.tool.risk, C.WARN, self.caps))
        head.append("  ")
        head.append(self.tool.name, style=f"bold {C.TEXT}")
        head.append(f"  {self.arg}", style=C.GRAY)
        lines = [head]
        if self.consequence:
            for line in self.consequence.split("\n"):
                color = C.GRAY
                if self.tool.group == "files" and line.startswith(("- ", "+ ")):  # a change to a file
                    color = C.DANGER if line.startswith("- ") else C.ACCENT
                lines.append(Text(line, style=color))
        choices = Text()
        choices.append_text(C.pill("y  allow", C.AGENT_PILL, self.caps))
        choices.append("  ")
        choices.append_text(C.pill("a  always", C.TRACK, self.caps, fg=C.TEXT))
        choices.append("  ")
        choices.append_text(C.pill("n  deny", C.TRACK, self.caps, fg=C.TEXT))
        lines.append(choices)
        return Text("\n").join(lines)


class FoldLine(Static):
    """When a task is done, its tool calls fold into one line; click to open them again."""

    def __init__(self, lines: list, names: list[str]) -> None:
        super().__init__(classes="foldline")
        self.lines, self.names, self.open = lines, names, False

    def render(self) -> Text:
        unique = list(dict.fromkeys(self.names))
        arrow = "▾ " if self.open else "▸ "
        n = len(self.names)
        return Text.assemble((arrow, C.TEAL), (f"{n} action{'s' if n != 1 else ''}", C.GRAY),
                             (f"  {', '.join(unique)}", C.DIM))

    def on_click(self) -> None:
        self.open = not self.open
        for line in self.lines:
            line.display = self.open
        self.refresh()


class Separator(Static):
    def render(self) -> Text:
        return Text("┈" * max(0, self.size.width), style=C.DIM)


class AgentMessage(MessageBox):
    """The agent's reply: tool calls, thinking indicator, the streamed answer, a summary line."""

    FOLD_AT = 3  # tasks with this many tool calls fold them into one line when done

    def __init__(self, caps: str) -> None:
        super().__init__("liftmite", C.AGENT_PILL, C.AGENT_BORDER, caps)
        self.caps = caps
        self.answer = ""
        self.failed = False
        self.answer_view = Static("", classes="text")
        self.shimmer = Shimmer(classes="shimmer")
        self.tool_lines: list[ToolLine] = []
        self.separator: Optional[Separator] = None

    def on_mount(self) -> None:
        self.body.mount(self.shimmer)
        self.body.mount(self.answer_view)
        self.answer_view.display = False

    def show_thinking(self) -> None:
        if not self.answer:
            self.shimmer.display = True

    def add_tool(self, name: str, arg: str) -> ToolLine:
        self.shimmer.display = False
        line = ToolLine(name, arg)
        self.tool_lines.append(line)
        self.body.mount(line, before=self.shimmer)
        return line

    def add_risk_card(self, tool: Tool, arg: str, consequence: str, risk: str = "") -> RiskCard:
        self.shimmer.display = False
        card = RiskCard(tool, arg, consequence, self.caps, risk)
        self.body.mount(card, before=self.shimmer)
        return card

    def add_token(self, text: str) -> None:
        if not self.answer_view.display:
            self.shimmer.display = False
            if self.tool_lines and self.separator is None:
                self.separator = Separator(classes="separator")
                self.body.mount(self.separator, before=self.answer_view)
            self.answer_view.display = True
        self.answer += text
        self.answer_view.update(render_text(self.answer.lstrip()))

    def show_error(self, message: str) -> None:
        self.failed = True
        self.shimmer.display = False
        self.answer_view.display = True
        self.answer_view.update(Text.assemble(("✗ ", C.GRAY), (message, C.GRAY)))

    def finish(self, steps: int, seconds: float, stopped: bool) -> None:
        self.shimmer.display = False
        if len(self.tool_lines) >= self.FOLD_AT and not stopped:
            for line in self.tool_lines:
                line.display = False
            self.body.mount(FoldLine(self.tool_lines, [l.tool_name for l in self.tool_lines]),
                            before=self.tool_lines[0])
        if not self.answer and not self.answer_view.display:
            self.answer_view.display = True
            self.answer_view.update(Text("(no answer)", style=C.DIM))
        if self.failed:
            return
        summary = f"{steps} step{'s' if steps != 1 else ''} · {seconds:.1f}s"
        if stopped:
            summary = f"stopped · {seconds:.1f}s"
        self.body.border_subtitle = Text(f" {summary} ", style=C.DIM)


class UIBridge:
    """Lets the agent (in its worker thread) update the screen and wait for the user."""

    def __init__(self, app: "LiftmiteApp", message: AgentMessage) -> None:
        self.app, self.message = app, message

    def _wait(self, event: threading.Event) -> bool:
        while not event.wait(0.1):
            if self.app.stop_event.is_set():
                return False
        return True

    def thinking(self) -> None:
        self.app.call_from_thread(self.message.show_thinking)

    def tool_started(self, tool: str, arg: str) -> object:
        line = self.app.call_from_thread(self.message.add_tool, tool, arg)
        self.app.call_from_thread(self.app.chat.scroll_end, animate=False)
        return line

    def tool_finished(self, handle: object, ok: bool, summary: str, output: str) -> None:
        self.app.call_from_thread(handle.finish, ok, summary, output)

    def confirm(self, tool: Tool, args: dict, consequence: str) -> str:
        event, holder = threading.Event(), {}
        arg = tool.shown(args)
        risk = tool.risk_of(self.app.workspace, args)
        self.app.call_from_thread(self.app.show_confirmation, self.message, tool, arg, consequence, event, holder, risk)
        if not self._wait(event):
            self.app.call_from_thread(self.app.clear_pending)
            return "stop"
        return holder.get("choice", "deny")

    def ask_user(self, question: str, options: Sequence[str] = ()) -> Optional[str]:
        """The user's reply, "" if they skipped the question, None if they stopped the task."""
        event, holder = threading.Event(), {}
        self.app.call_from_thread(self.app.wait_for_answer, question, list(options), event, holder)
        if not self._wait(event):
            self.app.call_from_thread(self.app.clear_pending)
            return None
        return holder.get("text")

    def answer_token(self, piece: str) -> None:
        self.app.call_from_thread(self.app._on_token, self.message, piece)


class NoticeBox(MessageBox):
    """Output of slash commands such as /help."""

    def __init__(self, content: Text, caps: str) -> None:
        super().__init__("liftmite", C.AGENT_PILL, C.AGENT_BORDER, caps)
        self.content = content

    def on_mount(self) -> None:
        self.body.mount(Static(self.content, classes="text"))


# ---------------------------------------------------------------- input, menu, status bar


class SlashMenu(Static):
    """Grouped command list that opens above the input when "/" is typed, filtered fuzzily."""

    def __init__(self, status_of: Optional[Callable[[str], Optional[tuple[str, str]]]] = None) -> None:
        super().__init__(id="menu")
        self.items: list[tuple[str, str, str, list[int]]] = []  # (group, name, description, hits)
        self.selected = 0
        self.status_of = status_of or (lambda name: None)  # current value of a setting, shown beside it

    @property
    def is_open(self) -> bool:
        return self.has_class("open")

    def open(self, query: str) -> None:
        self.items = []
        for group, commands in COMMANDS:
            for name, description in commands:
                hits = fuzzy_match(query, name)
                if hits is not None:
                    self.items.append((group, name, description, hits))
        if query:
            # Typing picks the best match: the exact name, then a name that starts with it, then the
            # first fuzzy match ("/mcp" must run /mcp, not /add_mcp that comes first in the list).
            names = [item[1] for item in self.items]
            exact = [i for i, n in enumerate(names) if n == query]
            prefix = [i for i, n in enumerate(names) if n.startswith(query)]
            self.selected = (exact or prefix or [0])[0]
        self.selected = min(self.selected, max(0, len(self.items) - 1))
        self.set_class(True, "open")
        self.refresh(layout=True)

    def close(self) -> None:
        self.set_class(False, "open")
        self.selected = 0

    def move(self, step: int) -> None:
        if self.items:
            self.selected = (self.selected + step) % len(self.items)
            self.refresh()

    def current(self) -> Optional[str]:
        return self.items[self.selected][1] if self.items else None

    def render(self) -> Text:
        if not self.items:
            return Text("  no matching command", style=C.DIM)
        lines, last_group = [], None
        name_width = max(len(name) for _, name, _, _ in self.items) + 2
        statuses = {name: self.status_of(name) for _, name, _, _ in self.items}
        status_width = max((len(st[0]) for st in statuses.values() if st), default=0)
        for i, (group, name, description, hits) in enumerate(self.items):
            if group != last_group:
                lines.append(Text(f" {group}", style=f"{C.DIM}"))
                last_group = group
            selected = i == self.selected
            bg = f" on {C.MENU_SELECTED}" if selected else ""
            line = Text("› " if selected else "  ", style=C.TEAL + bg)
            line.append("/", style=(C.STRONG if selected else C.TEXT) + bg)
            for j, ch in enumerate(name):
                if j in hits:
                    line.append(ch, style=f"bold {C.AGENT_PILL}{bg}")
                else:
                    line.append(ch, style=(f"bold {C.STRONG}" if selected and not hits else C.STRONG if selected else C.TEXT) + bg)
            line.append(" " * max(1, name_width - len(name)), style=bg.strip() or None)
            if status_width:
                status = statuses.get(name)
                value, color = status if status else ("", C.DIM)
                line.append(value.ljust(status_width), style=f"bold {color}{bg}" if value else bg.strip() or None)
                line.append("  ", style=bg.strip() or None)
            line.append(description, style=(C.GRAY if selected else C.DIM) + bg)
            pad = max(0, self.size.width - line.cell_len)
            line.append(" " * pad, style=bg.strip() or None)
            lines.append(line)
        lines.append(Text(" ↑↓ move  ⇥ complete  ⏎ run  esc close", style=C.DIM))
        return Text("\n").join(lines)


class PromptInput(Input):
    """The text field; arrow keys, Tab and Esc are routed to the slash menu or input history."""

    async def _on_key(self, event: events.Key) -> None:
        if self.app.handle_prompt_key(event.key, event.character):  # type: ignore[attr-defined]
            event.stop()
            event.prevent_default()
            return
        await super()._on_key(event)


class StatusBar(Static):
    """Bottom bar: model name and how full the context is."""

    def __init__(self, model: str, budget: int) -> None:
        super().__init__(id="status")
        self.model, self.budget, self.used = model, budget, 0
        self.thinking = False
        self.embeddings = False

    def set_flags(self, thinking: Optional[bool] = None, embeddings: Optional[bool] = None) -> None:
        if thinking is not None:
            self.thinking = thinking
        if embeddings is not None:
            self.embeddings = embeddings
        self.refresh()

    def set_usage(self, used: int) -> None:
        self.used = used
        self.refresh()

    def set_model(self, model: str) -> None:
        self.model = model
        self.refresh()

    def render(self) -> Text:
        ratio = min(1.0, self.used / self.budget) if self.budget else 0.0
        color = C.TEAL if ratio < 0.7 else C.USER_PILL if ratio < 0.9 else C.DANGER
        cells = 8
        filled = round(cells * ratio)
        if self.used and filled == 0:
            filled = 1
        return Text.assemble(
            (f" {self.model}", C.GRAY),
            (" · thinking" if self.thinking else "", C.DIM),
            (" · tool embeddings" if self.embeddings else "", C.DIM),
            ("   ", C.GRAY),
            ("━" * filled, color),
            ("━" * (cells - filled), C.TRACK),
            (f" {self.used / 1000:.1f}k/{self.budget / 1000:.0f}k {round(ratio * 100)}%",
             color if ratio >= 0.7 else C.GRAY),
        )


# ---------------------------------------------------------------- app


class LiftmiteApp(App):
    TITLE = "liftmite"
    ENABLE_COMMAND_PALETTE = False
    CSS = f"""
    Screen {{ background: ansi_default; color: {C.TEXT}; }}
    #chat {{ height: 1fr; padding: 1 1 0 1; scrollbar-size: 0 0; }}
    #banner {{ width: 100%; height: auto; content-align: center middle; margin: 1 0; }}
    .msg {{ height: auto; margin: 0 0 1 0; }}
    TopBorder {{ height: 1; }}
    .body {{ height: auto; padding: 0 2; border-subtitle-align: right; }}
    .text {{ height: auto; }}
    .shimmer {{ height: 1; }}
    .toolline {{ height: auto; }}
    .toolhead {{ height: auto; }}
    .toolpanel {{ height: auto; margin: 0 0 0 4; padding: 0 1; border-left: solid {C.TRACK}; }}
    .riskcard {{ height: auto; margin: 0 0 1 0; padding: 0 1; border: round {C.WARN}; }}
    .servercard {{ height: auto; margin: 0 2 1 2; padding: 0 1; border: round {C.WARN}; }}
    .serverline {{ height: auto; margin: 0 2 1 2; }}
    .foldline {{ height: 1; }}
    .separator {{ height: 1; }}
    .compaction {{ height: 1; margin: 0 0 1 0; content-align: center middle; width: 100%; }}
    #menu {{ display: none; height: auto; margin: 0 1; padding: 0 0;
             border: round {C.TRACK}; background: ansi_default; }}
    #menu.open {{ display: block; }}
    #askcard {{ height: auto; max-height: 70%; margin: 0 1; padding: 0 1; border: round {C.INPUT_BORDER};
                background: ansi_default; }}
    #askquestion {{ height: auto; margin: 1 0; }}
    .askoption {{ height: auto; }}
    .askoption:hover {{ text-style: bold; }}
    #askhint {{ height: auto; margin: 1 0 0 0; }}
    #inputbox {{ height: auto; margin: 0 1; padding: 0 1; border: round {C.INPUT_BORDER};
                 border-title-color: {C.GRAY}; border-title-background: ansi_default; }}
    #inputrow {{ height: 1; }}
    #prompt {{ width: 2; color: {C.TEAL}; text-style: bold; }}
    #input {{ border: none; background: ansi_default; padding: 0; height: 1; width: 1fr; color: {C.STRONG}; }}
    #input:focus {{ border: none; background: ansi_default; background-tint: ansi_default 0%; }}
    #input > .input--placeholder {{ color: {C.DIM}; }}
    #input > .input--cursor {{ background: {C.TEXT}; color: {C.BG}; }}
    #hint {{ width: auto; color: {C.DIM}; }}
    #status {{ height: 1; margin: 1 1 0 1; background: ansi_default; }}
    """
    BINDINGS = [
        Binding("ctrl+c", "stop", "Stop", priority=True, show=False),
        Binding("ctrl+d", "quit", "Quit", priority=True, show=False),
    ]

    def __init__(self, config: Config, open_setup: bool = False) -> None:
        self.open_setup_at_start = open_setup
        # ansi_color=True lets "ansi_default" mean the terminal's own background, so liftmite
        # draws on whatever background the terminal already has instead of painting its own.
        super().__init__(ansi_color=True)
        self.config = config
        model_server.closing.clear()
        self.model_label = config.model
        self.server_status = "checking server…"
        self.server_online: Optional[bool] = None
        self.busy = False
        self.stop_event = threading.Event()
        self.history: list[str] = []  # what you typed, for the arrow keys
        self.history_index: Optional[int] = None
        self.workspace = Workspace(Path.cwd())
        self.mcp = MCPManager(config.mcp_servers, self.workspace.root)
        web_tools.ENGINE["name"] = config.browser_engine
        self.permissions = Permissions(config.permissions)
        self.thinking = config.thinking
        self.embedder: Optional[EmbeddingRouter] = None
        if config.tool_embeddings:
            self.embedder = EmbeddingRouter(config.embedding_url, config.embedding_threshold)
        self.pending: Optional[tuple[str, threading.Event, dict]] = None  # ("confirm"|"answer"|"server", event, holder)
        self.embeddings_starting = False
        self.model_path: Optional[Path] = None   # the file the running server has loaded
        self.server_offered = False   # the Y/n offer to start llama-server is made once per launch
        self.server_starting = False
        self._new_session()

    def _new_session(self) -> None:
        """A fresh conversation; its event log and trace share one session id."""
        session_id = new_session_id(SESSIONS_DIR, TRACES_DIR)
        self.conversation = Conversation(
            session_id, SESSIONS_DIR, system=system_prompt(str(self.workspace.root)))
        self.trace = TraceWriter(TRACES_DIR, session_id)
        self.agent = Agent(self.workspace, self.config.url, self.config.model_name,
                           self.config.context_budget, self.permissions, self.trace)
        self.agent.strict_json = self.config.strict_json
        self.agent.thinking = self.thinking
        self.agent.embedder = self.embedder

    # --- layout

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="chat"):
            yield Static(self._banner(), id="banner")
        yield SlashMenu(self.command_status)
        with Vertical(id="inputbox"):
            with Horizontal(id="inputrow"):
                yield Static("› ", id="prompt")
                yield PromptInput(placeholder="Ask liftmite anything…", id="input")
                yield Static("⏎ send", id="hint")
        yield StatusBar(self.model_label, self.config.context_budget)

    def on_mount(self) -> None:
        self.query_one("#inputbox").border_title = "message"
        self.chat.can_focus = False  # the chat never takes focus; typing always goes to the input
        self.query_one("#input", PromptInput).focus()
        self.query_one(StatusBar).set_flags(thinking=self.thinking, embeddings=self.embedder is not None)
        if self.open_setup_at_start:
            self.server_offered = True  # the setup takes care of the server
            self.call_after_refresh(self.open_setup, False)
        self.check_server()
        if self.config.mcp_servers:
            self.start_mcp()

    def on_unmount(self) -> None:
        model_server.stop_started()
        shutdown_browser()
        self.mcp.shutdown()

    # --- MCP servers

    @work(thread=True, exclusive=True, group="mcp")
    def start_mcp(self) -> None:
        self.mcp.start_all()
        self.call_from_thread(self._mcp_started)

    def _mcp_started(self) -> None:
        line = Text.assemble(("connected apps · ", C.DIM))
        for i, status in enumerate(self.mcp.status.values()):
            if i:
                line.append("  ·  ", style=C.DIM)
            if status.state == "ready":
                line.append(status.name, style=C.ACCENT)
                line.append(f" {len(status.tools)} tools", style=C.DIM)
            elif status.state == "failed":
                line.append(status.name, style=C.DANGER)
                line.append(" failed (/mcp)", style=C.DIM)
            else:
                line.append(f"{status.name} {status.state}", style=C.DIM)
        self.chat.mount(Static(line, classes="serverline"))

    def _mcp_added(self, name: Optional[str]) -> None:
        self.input.focus()
        if not name:
            return
        self.config.mcp_servers[name] = self.mcp.config.get(name, {})
        status = self.mcp.status.get(name)
        count = len(status.tools) if status else 0
        self.chat.mount(Static(Text.assemble(("connected apps · ", C.DIM), (name, C.ACCENT), (f" {count} tools added", C.DIM)),
                               classes="serverline"))
        self.chat.scroll_end(animate=False)

    def _mcp_report(self) -> Text:
        if not self.mcp.status:
            return Text.assemble(("No MCP servers set up. ", C.STRONG),
                                 ("Type /add_mcp to connect one, or add it under [mcp_servers] in ~/.liftmite/config.toml.", C.GRAY))
        out = Text()
        for i, status in enumerate(self.mcp.status.values()):
            if i:
                out.append("\n")
            color = {"ready": C.ACCENT, "failed": C.DANGER}.get(status.state, C.GRAY)
            out.append(status.name, style=f"bold {color}")
            out.append(f"  {status.state}", style=C.GRAY)
            if status.title and status.title != status.name:
                out.append(f" · {status.title}", style=C.DIM)
            if status.error:
                out.append(f"\n  {status.error}", style=C.GRAY)
                out.append(f"\n  log: ~/.liftmite/mcp/{status.name}.log", style=C.DIM)
            if status.tools:
                out.append("\n  " + ", ".join(status.tools), style=C.CODE)
        return out

    def on_click(self, event: events.Click) -> None:
        """A click anywhere (background, a message, the bars) puts the cursor back in the input."""
        if isinstance(self.screen, (SetupScreen, AddMcpScreen, ModelScreen, BackendScreen)):
            return
        if not self.input.has_focus:
            self.input.focus()

    def _banner(self) -> Text:
        return banner_text(__version__, self.model_label, self.server_status, self.server_online)

    @property
    def chat(self) -> VerticalScroll:
        return self.query_one("#chat", VerticalScroll)

    @property
    def menu(self) -> SlashMenu:
        return self.query_one(SlashMenu)

    @property
    def input(self) -> PromptInput:
        return self.query_one("#input", PromptInput)

    # --- server check

    @work(thread=True, exclusive=True, group="server")
    def check_server(self) -> None:
        info = server_info(self.config.url)
        self.call_from_thread(self._server_checked, info)

    def _server_checked(self, info) -> None:
        self.server_online = info.online
        self.model_path = Path(info.model_path) if info.model_path else None
        if info.online:
            self.server_status = "server ready"
            if info.model_name:
                self.model_label = info.model_name
                self.query_one(StatusBar).set_model(info.model_name)
        else:
            self.server_status = "starting model server…" if self.server_starting else "server offline"
        self._refresh_banner()
        if info.online is False and not self.server_offered and not self.server_starting:
            self.server_offered = True
            self.offer_server_start()

    def _refresh_banner(self) -> None:
        banners = self.query("#banner")
        if banners:
            banners.first(Static).update(self._banner())

    # --- starting llama-server when it is not running

    def offer_server_start(self) -> None:
        plan = model_server.plan(self.config)
        if plan.kind in ("no_model", "no_server_binary"):
            self.open_setup(True)  # nothing to start yet: first run, so offer models that fit
            return
        if plan.error:
            self.chat.mount(Static(Text.assemble(
                ("The model server is not running. ", f"bold {C.STRONG}"), (plan.error, C.GRAY)),
                classes="serverline"))
            return
        content = Text.assemble(
            ("The model server is not running.", f"bold {C.STRONG}"), "\n",
            ("Start it in the background now?  ", C.GRAY), (plan.label, C.CODE), "\n",
            ("Y", f"bold {C.ACCENT}"), (" start", C.GRAY), ("  ·  ", C.DIM), ("n", f"bold {C.STRONG}"), (" not now", C.GRAY))
        card = Static(content, classes="servercard")
        self.chat.mount(card)
        self.pending = ("server", threading.Event(), {"card": card, "plan": plan})
        self.input.placeholder = "Y start the model server · n not now"
        self.query_one("#hint").display = False

    def open_setup(self, first_run: bool) -> None:
        if self.busy or isinstance(self.screen, SetupScreen):
            return
        self.push_screen(SetupScreen(self.config, first_run, lambda result: self._setup_closed(result, first_run)))

    def _setup_closed(self, result: str, first_run: bool) -> None:
        self.input.focus()
        if result == "skipped" and first_run:
            plan = model_server.plan(self.config)
            self.chat.mount(Static(Text.assemble(
                ("The model server is not running. ", f"bold {C.STRONG}"),
                (plan.error or "", C.GRAY), (" Type /setup to pick a model later.", C.GRAY)), classes="serverline"))
        self.check_server()

    def answer_server_offer(self, start: bool) -> None:
        _, _, holder = self.pending
        plan = holder["plan"]
        self.clear_pending()
        self.input.placeholder = "Ask liftmite anything…"
        self.query_one("#hint").display = True
        if not start:
            self.chat.mount(Static(Text.assemble(
                ("Not started. ", C.STRONG), ("Start a server yourself, or quit and open liftmite again to be asked again.", C.GRAY)),
                classes="serverline"))
            return
        self.server_starting = True
        self.input.placeholder = "The model server is loading… you can already type"
        self.server_status = "starting model server…"
        self._refresh_banner()
        line = Static(Text(f"· starting {plan.label} …", style=C.DIM), classes="serverline")
        self.chat.mount(line)
        self.chat.scroll_end(animate=False)
        started = time.monotonic()
        name = plan.model.name if plan.model else plan.name or "the model"
        timer = self.set_interval(1, lambda: line.update(Text(
            f"· loading {name} … {int(time.monotonic() - started)} s", style=C.DIM)))
        self.start_server(plan, line, timer, started)

    @work(thread=True, exclusive=True, group="server-start")
    def start_server(self, plan, line: Static, timer, started: float) -> None:
        try:
            process = model_server.start(plan)
            ready, error = model_server.wait_until_ready(self.config.url, process, log=plan.log)
        except OSError as exc:
            ready, error = False, f"could not start {plan.program}: {exc}"
        if model_server.closing.is_set():
            return
        self.call_from_thread(self._server_start_done, plan, ready, error, line, timer, time.monotonic() - started)

    def _server_start_done(self, plan, ready: bool, error: str, line: Static, timer, seconds: float) -> None:
        timer.stop()
        self.server_starting = False
        if not self.busy and not self.pending:
            self.input.placeholder = "Ask liftmite anything…"
        if ready:
            line.update(Text.assemble(
                (f"· model server ready in {seconds:.0f} s · ", C.DIM),
                (f"it stops when you exit liftmite; log: ~/.liftmite/{plan.log.name}", C.DIM)))
            self.check_server()
        else:
            self.server_status = "server offline"
            self._refresh_banner()
            line.update(Text.assemble(("The model server did not start: ", C.WARN), (error, C.GRAY)))

    # --- /model: restart the server with another model

    def open_model_picker(self, args: list[str]) -> None:
        if self.busy or self.server_starting:
            self._notice(Text("Wait until liftmite has finished, then type /model again.", style=C.GRAY))
        elif self.config.backend == "strata":
            self._notice(Text("/model lists models for llama.cpp, and liftmite is using Strata now. Install Strata's "
                              "models in the Strata app and choose between them with /backend. "
                              "/backend llama.cpp switches back.", style=C.GRAY))
        elif not model_server.is_local(self.config.server_url):
            self._notice(Text(f"The model server at {self.config.server_url} is not on this computer, "
                              "so liftmite cannot change its model.", style=C.GRAY))
        elif args:
            path = Path(" ".join(args)).expanduser()
            model = describe(path.resolve()) if path.is_file() else None
            if model is None or model.problem:
                self._notice(Text(f"{path}: {model.problem if model else 'there is no such file'}.", style=C.GRAY))
            else:
                self.switch_model(model)
        elif not isinstance(self.screen, ModelScreen):
            self.push_screen(ModelScreen(self.config, self.model_path, self._model_picked))

    def _model_picked(self, model: Optional[LocalModel]) -> None:
        self.input.focus()
        if model:
            self.switch_model(model)

    def switch_model(self, model: LocalModel) -> None:
        plan = model_server.llama_plan(self.config, model.path)
        if plan.error:
            self._notice(Text(plan.error, style=C.GRAY))
            return
        self._remove_banner()
        self.server_starting = True
        self.input.placeholder = "The model is loading… you can already type"
        line = Static(Text(f"· switching to {model.name} …", style=C.DIM), classes="serverline")
        self.chat.mount(line)
        self.chat.scroll_end(animate=False)
        started = time.monotonic()
        timer = self.set_interval(1, lambda: line.update(Text(
            f"· loading {model.name} … {int(time.monotonic() - started)} s", style=C.DIM)))
        self.run_switch(model, plan, self.model_path, line, timer, started)

    @work(thread=True, exclusive=True, group="server-start")
    def run_switch(self, model: LocalModel, plan, old: Optional[Path], line: Static, timer, started: float) -> None:
        url = self.config.server_url
        restored = False
        error = model_server.stop_running(url)
        if error:
            restored = True  # nothing was stopped, so the old model still runs
        else:
            ready, error = self._start_and_wait(plan)
            if ready:
                error = ""
            elif old and old.is_file():
                restored, _ = self._start_and_wait(model_server.llama_plan(self.config, old))
        if model_server.closing.is_set():
            return
        self.call_from_thread(self._switch_done, model, plan, error, restored, line, timer,
                              time.monotonic() - started)

    def _start_and_wait(self, plan, url: str = "") -> tuple[bool, str]:
        try:
            process = model_server.start(plan)
        except OSError as exc:
            return False, f"could not start {plan.program}: {exc}"
        ready, error = model_server.wait_until_ready(url or self.config.server_url, process, log=plan.log)
        if not ready and process.poll() is None:
            process.terminate()  # still loading after the time limit: free the memory and the port
            try:
                process.wait(timeout=10)
            except Exception:
                process.kill()
        return ready, error

    def _switch_done(self, model: LocalModel, plan, error: str, restored: bool, line: Static, timer,
                     seconds: float) -> None:
        timer.stop()
        self.server_starting = False
        self.input.placeholder = "Ask liftmite anything…"
        if not error:
            if self.config.server_command:
                self.config.server_command = shlex.join(plan.command)
                set_config_value("server_command", self.config.server_command)
            self.config.model_file = str(model.path)
            set_config_value("model_file", self.config.model_file)
            line.update(Text.assemble(("· now using ", C.DIM), (model.name, C.ACCENT),
                                      (f" · ready in {seconds:.0f} s · used from now on", C.DIM)))
        else:
            after = "The previous model is running again." if restored else "No model is running; type /model to pick one."
            line.update(Text.assemble((f"Could not switch to {model.name}: ", C.WARN),
                                      (model_server.explain(error), C.GRAY), (f"\n{after}", C.STRONG)))
        self.chat.scroll_end(animate=False)
        self.check_server()

    # --- /backend: llama.cpp or Strata

    def open_backend_picker(self, args: list[str]) -> None:
        name = args[0].lower() if args else ""
        backend = {"llama": "llama.cpp", "llama.cpp": "llama.cpp", "llama-server": "llama.cpp",
                   "strata": "strata"}.get(name)
        if self.busy or self.server_starting:
            self._notice(Text("Wait until liftmite has finished, then type /backend again.", style=C.GRAY))
        elif args and backend is None:
            self._notice(Text(f"There is no backend called {name}. Use /backend llama.cpp or /backend strata.", style=C.GRAY))
        elif backend:
            self.switch_backend(backend)
        elif not isinstance(self.screen, BackendScreen):
            self.push_screen(BackendScreen(self.config, self._backend_picked))

    def _backend_picked(self, choice: Optional[tuple[str, str]]) -> None:
        self.input.focus()
        if choice:
            self.switch_backend(*choice)

    def switch_backend(self, backend: str, strata_model: str = "") -> None:
        self._remove_banner()
        self.server_starting = True
        self.input.placeholder = "The model is loading… you can already type"
        label = "Strata" if backend == "strata" else "llama.cpp"
        line = Static(Text(f"· switching to {label} …", style=C.DIM), classes="serverline")
        self.chat.mount(line)
        self.chat.scroll_end(animate=False)
        started = time.monotonic()
        timer = self.set_interval(1, lambda: line.update(Text(
            f"· switching to {label} … {int(time.monotonic() - started)} s", style=C.DIM)))
        self.run_backend_switch(backend, strata_model, label, line, timer, started)

    @work(thread=True, exclusive=True, group="server-start")
    def run_backend_switch(self, backend: str, strata_model: str, label: str, line: Static, timer,
                           started: float) -> None:
        try:
            error, after = self._change_backend(backend, strata_model)
        except Exception as exc:  # never leave the app waiting for a server
            error, after = str(exc), "Type /backend to try again."
        if model_server.closing.is_set():
            return
        self.call_from_thread(self._backend_done, backend, strata_model, label, error, after, line, timer,
                              time.monotonic() - started)

    def _change_backend(self, backend: str, strata_model: str) -> tuple[str, str]:
        """Get the chosen server running. Returns (error, "") or ("", a remark), or an error and what
        became of the server used so far."""
        config = self.config
        is_strata = backend == "strata"
        url = config.strata_url if is_strata else config.server_url
        running = server_info(url, timeout=2)
        if running.online and is_strata and running.service != "strata":
            return f"{url} is used by another program. Set strata_url in ~/.liftmite/config.toml.", ""
        if running.online and not is_strata and running.service == "strata":
            return f"{url} is Strata's address. Set server_url in ~/.liftmite/config.toml.", ""
        if running.online and strata_model in ("", running.model_name):
            return "", ""
        plan = model_server.strata_plan(config, strata_model) if is_strata else model_server.llama_plan(config)
        if plan.error:
            return plan.error, ""

        # Free the memory first, and remember how to bring back what was stopped.
        back, remark = None, ""
        if is_strata:
            old = server_info(config.server_url, timeout=1)
            if running.online:  # another Strata model
                back = (model_server.strata_plan(config, running.model_name or ""), url)
                if not strata.stop():
                    return "the Strata app runs this server, so change its model there", ""
            elif old.online and model_server.is_local(config.server_url):
                problem = model_server.stop_running(config.server_url)
                if problem:
                    remark = f"llama-server still uses memory: {problem}"
                else:
                    path = Path(old.model_path) if old.model_path else None
                    back = (model_server.llama_plan(config, path if path and path.is_file() else None),
                            config.server_url)
        else:
            old = server_info(config.strata_url, timeout=1)
            if old.service == "strata":
                if strata.stop():
                    back = (model_server.strata_plan(config, old.model_name or ""), config.strata_url)
                else:
                    remark = "the Strata app still runs its model; stop it there to free the memory"

        ready, error = self._start_and_wait(plan, url)
        if ready:
            return "", remark
        if back and not back[0].error and self._start_and_wait(*back)[0]:
            return error, "The previous model is running again."
        return error, "The previous model could not be started again; type /backend to try." if back else ""

    def _backend_done(self, backend: str, strata_model: str, label: str, error: str, remark: str, line: Static,
                      timer, seconds: float) -> None:
        timer.stop()
        self.server_starting = False
        self.input.placeholder = "Ask liftmite anything…"
        if error:
            line.update(Text.assemble((f"Could not switch to {label}: ", C.WARN), (model_server.explain(error), C.GRAY),
                                      (f"\n{remark}" if remark else "", C.STRONG)))
        else:
            self.config.backend = backend
            set_config_value("backend", backend)
            if strata_model:
                self.config.strata_model = strata_model
                set_config_value("strata_model", strata_model)
            self.agent.server_url, self.agent.model = self.config.url, self.config.model_name
            self.agent.strict_json = self.config.strict_json
            line.update(Text.assemble(("· now using ", C.DIM), (label, C.ACCENT),
                                      (f" · ready in {seconds:.0f} s · used from now on", C.DIM),
                                      (f"\n{remark}" if remark else "", C.GRAY)))
        self.chat.scroll_end(animate=False)
        self.check_server()

    # --- keys

    def handle_prompt_key(self, key: str, character: Optional[str] = None) -> bool:
        """Called by the input for each key; returns True when the key was used here."""
        if self.pending and self.pending[0] == "server":
            if key in ("y", "Y", "enter"):
                self.answer_server_offer(True)
            elif key in ("n", "N", "escape"):
                self.answer_server_offer(False)
            return True  # nothing else can be typed while the offer waits
        if self.pending and self.pending[0] == "confirm":
            choice = {"y": "allow", "a": "always", "n": "deny"}.get(key)
            if choice:
                self.resolve_confirmation(choice)
            return True  # nothing else can be typed while a risk card waits
        if self.pending and self.pending[0] == "answer":
            return self._handle_question_key(self.pending[2]["card"], key, character)
        if self.menu.is_open:
            if key in ("up", "down"):
                self.menu.move(-1 if key == "up" else 1)
                return True
            if key == "tab":
                name = self.menu.current()
                if name:
                    self.input.value = f"/{name}"
                    self.input.cursor_position = len(self.input.value)
                return True
            if key == "escape":
                self.input.value = ""
                self.menu.close()
                return True
            return False
        if key in ("up", "down") and self.history:
            if key == "up":
                self.history_index = len(self.history) - 1 if self.history_index is None else max(0, self.history_index - 1)
            else:
                if self.history_index is None:
                    return True
                self.history_index += 1
                if self.history_index >= len(self.history):
                    self.history_index = None
                    self.input.value = ""
                    return True
            self.input.value = self.history[self.history_index]
            self.input.cursor_position = len(self.input.value)
            return True
        return False

    def _handle_question_key(self, card: AskCard, key: str, character: Optional[str]) -> bool:
        if key == "escape":
            self.answer_question(SKIPPED)
            return True
        if self.input.value or not card.options:
            return key in ("up", "down")
        if key in ("up", "down"):
            card.move(-1 if key == "up" else 1)
            return True
        if character and character in "1234"[:len(card.options)] and not card.digit:
            card.pick(character)
            return True
        if card.digit and character and character.isprintable():
            self.input.value = card.digit  # "2" was the start of a typed answer such as "2 weeks"
            self.input.cursor_position = 1
        card.digit = ""
        return False

    def on_input_changed(self, event: Input.Changed) -> None:
        value = event.value
        if self.pending and self.pending[0] == "answer":
            self.pending[2]["card"].set_typing(bool(value))
            return  # an answer may start with "/", like a path
        if value.startswith("/") and " " not in value:
            self.menu.open(value[1:])
        elif self.menu.is_open:
            self.menu.close()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if self.menu.is_open:
            name = self.menu.current()
            self.menu.close()
            self.input.value = ""
            if name:
                self.run_command(name)
            return
        if self.pending and self.pending[0] == "server":
            self.answer_server_offer(True)
            return
        if self.server_starting and text and not text.startswith("/"):
            return  # the message stays in the box until the server is ready
        if self.pending and self.pending[0] == "answer":
            text = text or self.pending[2]["card"].choice
            if text:
                self.answer_question(text)
            return
        if not text:
            return
        if text.startswith("/"):
            self.input.value = ""
            parts = text[1:].split()
            self.run_command(parts[0] if parts else "", parts[1:])
            return
        if self.busy:
            return
        self.history.append(text)
        self.history_index = None
        self.input.value = ""
        self.send(text)

    def action_open_link(self, url: str) -> None:
        """Clicking a link in an answer opens it in the default browser."""
        if url.startswith(("http://", "https://")):
            self.open_url(url)

    def action_stop(self) -> None:
        if isinstance(self.screen, (SetupScreen, AddMcpScreen, ModelScreen, BackendScreen)):
            self.screen.cancel()
            return
        if self.busy:
            self.stop_event.set()

    # --- commands

    def run_command(self, name: str, args: Optional[list[str]] = None) -> None:
        args = args or []
        if name == "exit":
            self.exit()
        elif name == "clear":
            if self.busy:
                self.stop_event.set()
            if self.pending and self.pending[0] == "server":
                self.clear_pending()
                self.input.placeholder = "Ask liftmite anything…"
                self.query_one("#hint").display = True
            self._new_session()
            self.run_worker(self._reset_chat(), group="reset")
            self.query_one(StatusBar).set_usage(0)
        elif name == "compact":
            if self.busy:
                return
            # /compact keeps only the last exchange verbatim and summarizes everything before it.
            if not pick_block(self.conversation, keep_share=0):
                self._remove_banner()
                self.chat.mount(NoticeBox(Text("Nothing to compact yet: the conversation is still short.", style=C.GRAY), self.config.pill_caps))
                self.chat.scroll_end(animate=False)
            else:
                self.start_compaction(keep_share=0)
        elif name == "thinking":
            self.thinking = not self.thinking
            self.agent.thinking = self.thinking
            self.query_one(StatusBar).set_flags(thinking=self.thinking)
            state = "on: slower, but the model reasons before it acts or answers" if self.thinking \
                else "off: faster answers"
            self._notice(Text.assemble(("Thinking is ", C.GRAY), (state, C.STRONG)))
        elif name == "tool_embeddings":
            if self.embedder is not None:
                self.embedder = None
                self.agent.embedder = None
                self.query_one(StatusBar).set_flags(embeddings=False)
                self._notice(Text.assemble(("Tool embeddings are ", C.GRAY), ("off: tools are chosen by keywords", C.STRONG)))
            else:
                self.enable_embeddings()
        elif name == "permissions":
            if args and args[0] in PERMISSION_MODES:
                self.permissions.mode = args[0]
                self.permissions.always_allowed.clear()
                self._notice(Text.assemble(("Permissions: ", C.GRAY), (PERMISSION_MODES[args[0]], C.STRONG)))
            else:
                lines = [Text("Permissions for this session", style=f"bold {C.STRONG}")]
                for mode, description in PERMISSION_MODES.items():
                    current = mode == self.permissions.mode
                    lines.append(Text.assemble(("● " if current else "  ", C.ACCENT),
                                               (f"/permissions {mode:<10}", C.CODE), (description, C.GRAY)))
                self._notice(Text("\n").join(lines))
        elif name == "trace":
            self._remove_banner()
            if self.trace.path is None:
                content = Text("No calls yet in this session, so there is no trace file yet.", style=C.GRAY)
            else:
                content = Text.assemble(
                    ("Trace of this session\n", f"bold {C.STRONG}"),
                    (f"  {self.trace.path}\n", C.CODE),
                    (f"  {self.trace.calls} call{'s' if self.trace.calls != 1 else ''} · replay the last one with ", C.GRAY),
                    ("liftmite replay", C.CODE),
                )
            self.chat.mount(NoticeBox(content, self.config.pill_caps))
            self.chat.scroll_end(animate=False)
        elif name == "undo":
            if self.busy:
                self._notice(Text("Wait until liftmite has finished, then type /undo again.", style=C.GRAY))
            else:
                self._notice(Text(undo(self.workspace), style=C.GRAY))
        elif name == "backend":
            self.open_backend_picker(args)
        elif name == "model":
            self.open_model_picker(args)
        elif name == "add_mcp":
            if self.busy:
                self._notice(Text("Wait until liftmite has finished, then type /add_mcp again.", style=C.GRAY))
            elif not isinstance(self.screen, AddMcpScreen):
                self.push_screen(AddMcpScreen(self.mcp, " ".join(args), self.config.pill_caps, self._mcp_added))
        elif name == "mcp":
            if args and args[0] == "reload":
                if self.busy:
                    self._notice(Text("Wait until liftmite has finished, then reload.", style=C.GRAY))
                    return
                self.mcp.shutdown()
                fresh = load_config()
                self.config.mcp_servers = fresh.mcp_servers
                self.mcp = MCPManager(fresh.mcp_servers, self.workspace.root)
                self._notice(Text("Reconnecting the MCP servers…", style=C.GRAY))
                if fresh.mcp_servers:
                    self.start_mcp()
            else:
                self._notice(self._mcp_report())
        elif name == "setup":
            if self.busy:
                self._notice(Text("Wait until liftmite has finished, then type /setup again.", style=C.GRAY))
            else:
                self.open_setup(False)
        elif name == "help":
            self._remove_banner()
            self.chat.mount(NoticeBox(self._help_text(), self.config.pill_caps))
            self.chat.scroll_end(animate=False)
        else:
            self._remove_banner()
            self.chat.mount(NoticeBox(Text(f"Unknown command /{name}. Type / to see commands.", style=C.GRAY), self.config.pill_caps))
            self.chat.scroll_end(animate=False)

    def command_status(self, name: str) -> Optional[tuple[str, str]]:
        """The current value of a setting command, shown beside it in the / menu."""
        if name == "backend":
            return ("strata" if self.config.backend == "strata" else "llama.cpp", C.STRONG)
        if name == "thinking":
            return ("on", C.ACCENT) if self.thinking else ("off", C.DIM)
        if name == "tool_embeddings":
            if self.embeddings_starting:
                return ("starting", C.WARN)
            return ("on", C.ACCENT) if self.embedder is not None else ("off", C.DIM)
        if name == "permissions":
            mode = self.permissions.mode
            return (mode, C.DANGER if mode == "yolo" else C.ACCENT if mode == "always" else C.STRONG)
        return None

    @work(thread=True, exclusive=True, group="embeddings")
    def enable_embeddings(self) -> None:
        """Turn on the embedding router, after checking that its server answers."""
        self.embeddings_starting = True
        try:
            self._enable_embeddings()
        finally:
            self.embeddings_starting = False

    def _enable_embeddings(self) -> None:
        embedder = EmbeddingRouter(self.config.embedding_url, self.config.embedding_threshold)
        try:
            embedder.ensure_index()
        except LLMError as error:
            self.call_from_thread(self._notice, Text.assemble(
                ("Tool embeddings stay off: ", C.GRAY), (str(error), C.STRONG),
                ("\nStart the embedding server with ", C.GRAY), ("bash ~/Desktop/diplomski/start_embeddings.sh", C.CODE)))
            return
        self.call_from_thread(self._embeddings_on, embedder)

    def _embeddings_on(self, embedder: EmbeddingRouter) -> None:
        self.embedder = embedder
        self.agent.embedder = embedder
        self.query_one(StatusBar).set_flags(embeddings=True)
        self._notice(Text.assemble(("Tool embeddings are ", C.GRAY),
                                   ("on: keywords first, then tools close in meaning are added", C.STRONG)))

    async def _reset_chat(self) -> None:
        # Removal finishes on a later frame, so wait for it before the new banner reuses its id.
        await self.chat.remove_children()
        await self.chat.mount(Static(self._banner(), id="banner"))

    def _notice(self, content: Text) -> None:
        self._remove_banner()
        self.chat.mount(NoticeBox(content, self.config.pill_caps))
        self.chat.scroll_end(animate=False)

    def _help_text(self) -> Text:
        lines = [Text("Commands", style=f"bold {C.STRONG}")]
        for _, commands in COMMANDS:
            for name, description in commands:
                lines.append(Text.assemble((f"  /{name:<9}", C.CODE), (description, C.GRAY)))
        lines.append(Text(""))
        lines.append(Text("Keys", style=f"bold {C.STRONG}"))
        for key, description in [("⏎", "send"), ("↑ ↓", "previous messages"), ("y / a / n", "allow, always allow or deny an action"),
                                 ("esc", "skip a question from liftmite"),
                                 ("click", "a tool line shows its full result"), ("ctrl+c", "stop the answer"), ("ctrl+d", "quit")]:
            lines.append(Text.assemble((f"  {key:<10}", C.CODE), (description, C.GRAY)))
        return Text("\n").join(lines)

    # --- talking to the model

    def _remove_banner(self) -> None:
        for banner in self.query("#banner"):
            banner.remove()

    def _set_busy(self, busy: bool, label: str = "liftmite is working…") -> None:
        self.busy = busy
        self.input.placeholder = label if busy else "Ask liftmite anything…"
        self.query_one("#hint").display = not busy

    def send(self, text: str) -> None:
        self._remove_banner()
        self.chat.mount(UserMessage(text, self.config.pill_caps))
        message = AgentMessage(self.config.pill_caps)
        self.chat.mount(message)
        self.chat.scroll_end(animate=False)
        self.stop_event.clear()
        self._set_busy(True)
        self.generate(self.conversation, self.agent, message, text)

    @work(thread=True, exclusive=True, group="llm")
    def generate(self, conversation: Conversation, agent: Agent, message: AgentMessage, text: str) -> None:
        conversation.add_user(text, count_tokens(self.config.url, text))
        started = time.monotonic()
        outcome = agent.run(conversation, UIBridge(self, message), self.stop_event.is_set)
        self.call_from_thread(self._finished, conversation, message, outcome, time.monotonic() - started)

    # --- waiting for the user inside a task

    def show_confirmation(self, message: AgentMessage, tool: Tool, arg: str, consequence: str,
                          event: threading.Event, holder: dict, risk: str = "") -> None:
        card = message.add_risk_card(tool, arg, consequence, risk)
        holder["card"] = card
        self.pending = ("confirm", event, holder)
        self.input.placeholder = "y allow · a always allow · n deny"
        self.chat.scroll_end(animate=False)

    def resolve_confirmation(self, choice: str) -> None:
        if not self.pending:
            return
        _, event, holder = self.pending
        holder["choice"] = choice
        self.clear_pending()
        event.set()

    def wait_for_answer(self, question: str, options: list[str], event: threading.Event, holder: dict) -> None:
        card = AskCard(question, options, self.config.pill_caps, self.answer_question)
        holder["card"] = card
        self.menu.close()
        self.mount(card, before=self.query_one("#inputbox"))
        self.pending = ("answer", event, holder)
        card.set_typing(bool(self.input.value))
        self.input.placeholder = "or type your own answer…" if options else "type your answer…"
        self.query_one("#hint").display = True
        self.chat.scroll_end(animate=False)

    def answer_question(self, text: str) -> None:
        if not self.pending or self.pending[0] != "answer":
            return
        _, event, holder = self.pending
        holder["text"] = text
        self.clear_pending()
        self.input.value = ""
        event.set()

    def clear_pending(self) -> None:
        if self.pending and "card" in self.pending[2] and self.pending[2]["card"].is_attached:
            self.pending[2]["card"].remove()
        self.pending = None
        if self.busy:
            self.input.placeholder = "liftmite is working…"
            self.query_one("#hint").display = False

    def _on_token(self, message: AgentMessage, piece: str) -> None:
        message.add_token(piece)
        self.chat.scroll_end(animate=False)

    def _finished(self, conversation: Conversation, message: AgentMessage, outcome: Outcome, seconds: float) -> None:
        self.clear_pending()
        usage = outcome.usage
        # A failed call leaves no answer in the history. A stopped answer is kept as far as it got,
        # since the model really said it; if nothing came yet, the question is dropped too.
        if outcome.failed:
            message.show_error(outcome.error or "the model call failed")
            conversation.drop_unanswered_user("call failed")
        elif not outcome.answer:
            conversation.drop_unanswered_user("stopped before any answer" if outcome.stopped else "empty answer")
        else:
            conversation.add_assistant(outcome.answer, usage.completion_tokens if usage else 0, outcome.stopped)
        if usage is not None and usage.prompt_tokens:
            conversation.last_prompt_tokens = usage.prompt_tokens
        message.finish(steps=len(outcome.steps) + 1, seconds=seconds, stopped=outcome.stopped)
        if usage is not None and usage.total:
            self.query_one(StatusBar).set_usage(usage.total)
        self.chat.scroll_end(animate=False)
        # Expensive compaction only when the context nears its budget.
        size = conversation.last_prompt_tokens + (usage.completion_tokens if usage else 0)
        if not outcome.failed and conversation is self.conversation and needs_compaction(
                conversation, self.config.context_budget, size):
            self.start_compaction()
        else:
            self._set_busy(False)

    # --- compaction

    def start_compaction(self, keep_share: Optional[float] = None) -> None:
        line = Static(Text("· compacting earlier messages… ·", style=C.DIM), classes="compaction")
        self._remove_banner()
        self.chat.mount(line)
        self.chat.scroll_end(animate=False)
        self._set_busy(True, "liftmite is compacting the conversation…")
        self.run_compaction(self.conversation, self.trace, line, keep_share)

    @work(thread=True, exclusive=True, group="llm")
    def run_compaction(self, conversation: Conversation, trace: TraceWriter, line: Static,
                       keep_share: Optional[float]) -> None:
        kwargs = {} if keep_share is None else {"keep_share": keep_share}
        result = compact(conversation, self.config.url, self.config.model_name, trace,
                         attempts=1 if self.config.strict_json else 2, **kwargs)
        self.call_from_thread(self._compacted, conversation, result, line)

    def _compacted(self, conversation: Conversation, result, line: Static) -> None:
        if result.error:
            line.update(Text(f"· compaction failed: {result.error} ·", style=C.DIM))
        else:
            n = result.compacted
            line.update(Text(f"· compacted {n} earlier message{'s' if n != 1 else ''} into a summary ·", style=C.DIM))
            if conversation is self.conversation:
                self.query_one(StatusBar).set_usage(estimate_prompt_tokens(conversation))
        self._set_busy(False)


def _stop_on_hangup() -> None:
    """Closing the terminal window ends liftmite without /exit; stop its server then too."""
    def hangup(number, frame) -> None:
        model_server.stop_started(timeout=1)
        signal.signal(number, signal.SIG_DFL)
        os.kill(os.getpid(), number)

    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, hangup)


def main() -> None:
    import sys

    _stop_on_hangup()

    if len(sys.argv) > 1 and sys.argv[1] == "replay":
        from .replay import main as replay_main

        sys.exit(replay_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        LiftmiteApp(load_config(), open_setup=True).run()
        return
    LiftmiteApp(load_config()).run()


if __name__ == "__main__":
    main()
