"""/add_mcp: add an MCP server in a short form, check that it works, and save it.

Paste a URL (a remote server) or a command (a local server); liftmite suggests a name, asks for
a token or environment variables if needed, connects, lists the tools it found, and writes the
server to ~/.liftmite/config.toml. The server is usable right away, without a restart.
"""

from __future__ import annotations

import re
import shlex
from typing import Callable, Optional
from urllib.parse import urlparse

from rich.text import Text
from textual import events, work
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Input, Static

from . import theme as C
from .config import CONFIG_FILE, save_mcp_server
from .mcp import MCPManager

GENERIC_PARTS = {"mcp", "api", "www", "app", "server", "servers", "modelcontextprotocol", "npx", "uvx", "node",
                 "python", "python3", "y", "com", "ai", "io", "dev", "org", "net", "cloud", "run"}


def is_url(source: str) -> bool:
    return source.strip().lower().startswith(("http://", "https://"))


def suggest_name(source: str) -> str:
    """A short name from a URL or command: mcp.revenuecat.ai → revenuecat,
    npx -y @modelcontextprotocol/server-memory → memory, mcp-server-time → time."""
    source = source.strip()
    if not source:
        return ""
    if is_url(source):
        parts = (urlparse(source).hostname or "").split(".")
    else:
        try:
            tokens = shlex.split(source)
        except ValueError:
            tokens = source.split()
        tokens = [t for t in tokens if not t.startswith("-")]
        word = tokens[-1] if tokens else ""
        for token in tokens:
            if "server" in token or "mcp" in token:
                word = token
        word = word.rsplit("/", 1)[-1]
        word = re.sub(r"\.(py|js|ts|mjs)$", "", word)
        parts = re.split(r"[-_.@]", word)
    words = [p.lower() for p in parts if p and p.lower() not in GENERIC_PARTS]
    name = re.sub(r"[^a-z0-9_-]", "", (words[0] if words else "app"))
    return name or "app"


def parse_env(text: str) -> dict[str, str]:
    """KEY=value pairs separated by spaces, commas or new lines."""
    env = {}
    for part in re.split(r"[,\s]+", text.strip()):
        if "=" in part:
            key, value = part.split("=", 1)
            if key:
                env[key.strip()] = value.strip()
    return env


class AddMcpScreen(Screen):
    CSS = f"""
    AddMcpScreen {{ background: ansi_default; }}
    #addscroll {{ height: 1fr; padding: 1 3; scrollbar-size: 0 0; }}
    .label {{ height: auto; margin: 1 0 0 0; }}
    .hint {{ height: auto; color: {C.GRAY}; }}
    AddMcpScreen Input {{ background: ansi_default; border: round {C.TRACK}; padding: 0 1; height: 3; }}
    AddMcpScreen Input:focus {{ border: round {C.ACCENT}; }}
    #addstatus {{ height: auto; margin: 1 0 0 0; }}
    #addkeys {{ height: auto; margin: 1 0 0 0; }}
    """

    def __init__(self, manager: MCPManager, prefill: str, pill_caps: str,
                 on_close: Callable[[Optional[str]], None]) -> None:
        super().__init__()
        self.manager = manager
        self.prefill = prefill
        self.pill_caps = pill_caps
        self.on_close = on_close
        self.name_touched = False
        self.state = "form"          # form · connecting · done
        self.saved: Optional[str] = None
        self.connected: Optional[str] = None  # a server connected by this form but not saved yet

    def compose(self):
        with VerticalScroll(id="addscroll"):
            yield Static(Text.assemble(C.pill("add an app (MCP server)", C.AGENT_PILL, self.pill_caps)))
            yield Static("URL of a remote server, or the command that starts a local one", classes="label")
            yield Input(value=self.prefill, id="source",
                        placeholder="https://mcp.example.com/mcp   or   npx -y @modelcontextprotocol/server-memory")
            yield Static("Name", classes="label")
            yield Input(value=suggest_name(self.prefill), id="name", placeholder="a short name, e.g. calendar")
            yield Static("", id="secretlabel", classes="label")
            yield Input(id="secret", password=True)
            yield Static("", id="secrethint", classes="hint")
            yield Static("Words that should bring up this app (optional)", classes="label")
            yield Input(id="keywords", placeholder="e.g. subscription, revenue, pretplata")
            yield Static("", id="addstatus")
            yield Static("", id="addkeys")

    def on_mount(self) -> None:
        self._update_secret_field()
        self._keys()
        self.query_one("#source", Input).focus()

    # --- form

    def _update_secret_field(self) -> None:
        source = self.query_one("#source", Input).value
        secret = self.query_one("#secret", Input)
        if is_url(source) or not source.strip():
            self.query_one("#secretlabel", Static).update("Token (optional)")
            self.query_one("#secrethint", Static).update(
                "Sent as  Authorization: Bearer <token>.  Saved in ~/.liftmite/config.toml, which stays on this computer.")
            secret.placeholder = "paste the API key or token, or leave empty"
            secret.password = True
        else:
            self.query_one("#secretlabel", Static).update("Environment variables (optional)")
            self.query_one("#secrethint", Static).update("KEY=value pairs, for example  API_KEY=abc123 NOTES_DIR=~/notes")
            secret.placeholder = "KEY=value KEY2=value"
            secret.password = False

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "source":
            if not self.name_touched:
                self.query_one("#name", Input).value = suggest_name(event.value)
            self._update_secret_field()
        elif event.input.id == "name" and event.input.has_focus:
            self.name_touched = True

    def on_input_submitted(self, event: Input.Submitted) -> None:
        order = ["source", "name", "secret", "keywords"]
        if event.input.id in order[:-1]:
            self.query_one(f"#{order[order.index(event.input.id) + 1]}", Input).focus()
        else:
            self.connect()

    def _keys(self) -> None:
        keys = {"form": [("tab", "next field"), ("enter", "next · connect on the last field"), ("ctrl+s", "connect"),
                         ("esc", "cancel")],
                "connecting": [("esc", "cancel")],
                "done": [("enter", "close")]}[self.state]
        out = Text()
        for i, (key, label) in enumerate(keys):
            if i:
                out.append("  ·  ", style=C.DIM)
            out.append(key, style=f"bold {C.ACCENT}")
            out.append(f" {label}", style=C.GRAY)
        self.query_one("#addkeys", Static).update(out)

    def _status(self, text: Text) -> None:
        self.query_one("#addstatus", Static).update(text)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            self.close()
        elif event.key == "ctrl+s" and self.state == "form":
            event.stop()
            self.connect()
        elif event.key == "enter" and self.state == "done":
            event.stop()
            self.close()

    def cancel(self) -> None:
        self.close()

    def close(self) -> None:
        if self.connected and not self.saved:
            self.manager.remove(self.connected)  # tried but not kept
        self.app.pop_screen()
        self.on_close(self.saved)

    # --- connecting

    def build_spec(self) -> tuple[str, dict, str]:
        source = self.query_one("#source", Input).value.strip()
        name = re.sub(r"[^A-Za-z0-9_-]", "", self.query_one("#name", Input).value.strip()) or suggest_name(source)
        secret = self.query_one("#secret", Input).value.strip()
        raw = self.query_one("#keywords", Input).value
        keywords = [k.strip() for k in (raw.split(",") if "," in raw else raw.split()) if k.strip()]
        spec: dict = {}
        if not source:
            return name, spec, "Paste a URL or a command first."
        if is_url(source):
            spec["url"] = source
            if secret:
                token = secret if secret.lower().startswith(("bearer ", "basic ")) else f"Bearer {secret}"
                spec["headers"] = {"Authorization": token}
        else:
            try:
                parts = shlex.split(source)
            except ValueError as error:
                return name, spec, f"The command cannot be read: {error}"
            spec["command"], spec["args"] = parts[0], parts[1:]
            env = parse_env(secret)
            if env:
                spec["env"] = env
        if keywords:
            spec["keywords"] = keywords
        return name, spec, ""

    def connect(self) -> None:
        if self.state == "connecting":
            return
        name, spec, problem = self.build_spec()
        if problem:
            self._status(Text(problem, style=C.WARN))
            return
        self.state = "connecting"
        self._keys()
        where = spec.get("url") or " ".join([spec["command"], *spec.get("args", [])])
        self._status(Text(f"connecting to {name} ({where}) …", style=C.DIM))
        self.run_connect(name, spec)

    @work(thread=True, exclusive=True, group="add-mcp")
    def run_connect(self, name: str, spec: dict) -> None:
        status = self.manager.connect(name, dict(spec, startup_timeout=spec.get("startup_timeout", 60)))
        self.app.call_from_thread(self._connected, name, spec, status)

    def _connected(self, name: str, spec: dict, status) -> None:
        if status.state != "ready":
            self.manager.remove(name)
            self.state = "form"
            self._keys()
            hint = ""
            error = status.error.lower()
            if "1010" in error or "cloudflare" in error:
                hint = " The server's firewall refused the connection before the token was checked."
            elif "401" in error or "403" in error:
                hint = " Check the token."
            elif "No such file" in status.error or "could not start" in status.error:
                hint = " Is the program installed? Try the command in a terminal."
            detail = status.error if len(status.error) <= 220 else status.error[:217] + "…"
            self._status(Text.assemble(("✕ could not connect: ", f"bold {C.DANGER}"), (detail, C.STRONG),
                                       (hint, C.GRAY), ("\n  Change something and press ctrl+s to try again.", C.GRAY)))
            return
        self.connected = name
        if not status.tools:
            self.state = "form"
            self._keys()
            self._status(Text.assemble(("Connected, but the server offers no tools.", f"bold {C.WARN}"),
                                       (" With a limited key some servers hide tools; check its permissions.", C.GRAY)))
            return
        save_mcp_server(name, spec)
        self.saved = name
        self.state = "done"
        self._keys()
        shown = ", ".join(status.tools[:12]) + (f", … ({len(status.tools) - 12} more)" if len(status.tools) > 12 else "")
        title = f" ({status.title})" if status.title and status.title != name else ""
        self._status(Text.assemble(
            ("✓ ", f"bold {C.ACCENT}"), (f"{name}{title} is connected with {len(status.tools)} tools", C.STRONG), "\n",
            ("  " + shown, C.CODE), "\n",
            (f"  Saved in {CONFIG_FILE}. Mention {name} in a request and liftmite offers these tools.", C.GRAY)))
