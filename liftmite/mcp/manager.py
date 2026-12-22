"""Connects the MCP servers from config.toml and turns their tools into liftmite tools.

Each server's tools become ordinary tools: they get a risk level (and so a risk card when they
change something), a group in the router (offered when the request mentions the app), and their
results are turned into text for the model. Servers start in the background when liftmite opens.

    [mcp_servers.notes]                  # a local program, talking over stdin/stdout
    command = "python3"
    args = ["/path/to/notes_server.py"]
    env = { NOTES_DIR = "~/notes" }
    keywords = ["note", "bilješk"]       # extra words that make the router offer these tools

    [mcp_servers.calendar]               # a remote server over HTTP
    url = "https://example.com/mcp"
    headers = { Authorization = "Bearer ..." }
    risk = "read-only"                   # risk for tools that do not say (default: writes)
    tool_risk = { delete_event = "destructive" }
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ..config import CONFIG_DIR
from ..tools.base import DESTRUCTIVE, READ_ONLY, REGISTRY, RUNS_CODE, WRITES, Tool, ToolResult, Workspace
from ..tools import router
from .client import HttpTransport, MCPClient, MCPError, StdioTransport

LOG_DIR = CONFIG_DIR / "mcp"
RISKS = {READ_ONLY, WRITES, DESTRUCTIVE, RUNS_CODE}
MAX_RESULT_CHARS = 6000
# Words in tool names that say nothing about the app, so they do not become router keywords.
GENERIC_WORDS = {"list", "get", "set", "create", "update", "delete", "remove", "add", "search", "find", "read",
                 "write", "fetch", "query", "info", "item", "items", "data", "tool", "tools", "file", "files",
                 "with", "from", "into", "send", "make", "new", "all", "by", "id", "the", "for", "run", "call"}
# JSON-schema keys llama.cpp's grammar conversion does not need, or may not handle.
DROP_KEYS = {"$schema", "title", "examples", "default", "format", "$comment", "readOnly", "writeOnly", "deprecated"}


@dataclass
class ServerStatus:
    name: str
    state: str = "starting"          # starting · ready · failed · disabled
    error: str = ""
    tools: list[str] = field(default_factory=list)
    title: str = ""                  # what the server calls itself


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_") or "tool"


NAME_MAPS = {"properties", "patternProperties", "$defs", "definitions"}  # their keys are names, not keywords


def _clean_schema(schema, names: bool = False):
    """A copy of a JSON schema without keywords the grammar does not need. Inside "properties"
    the keys are argument names, so an argument called "title" or "format" is kept."""
    if isinstance(schema, dict):
        if names:
            return {k: _clean_schema(v) for k, v in schema.items()}
        return {k: _clean_schema(v, names=k in NAME_MAPS) for k, v in schema.items() if k not in DROP_KEYS}
    if isinstance(schema, list):
        return [_clean_schema(v) for v in schema]
    return schema


def risk_of(spec: dict, server: dict) -> str:
    """readOnlyHint → read-only, destructiveHint → destructive; tools that say nothing get the
    server's `risk` setting, or writes (so liftmite asks before using them)."""
    override = (server.get("tool_risk") or {}).get(spec.get("name", ""))
    if override in RISKS:
        return override
    notes = spec.get("annotations") or {}
    if notes.get("readOnlyHint") is True:
        return READ_ONLY
    if notes.get("destructiveHint") is True:
        return DESTRUCTIVE
    if notes.get("destructiveHint") is False:
        return WRITES
    default = server.get("risk")
    return default if default in RISKS else WRITES


SKIP_KEYS = ("icon", "avatar", "thumbnail", "logo")  # picture addresses the model cannot use


def _compact(value, indent: int = 0, depth: int = 0) -> list[str]:
    """JSON as short indented lines (key: value), without empty values and picture addresses:
    easier for a small model to read and about half the tokens of pretty-printed JSON."""
    pad = "  " * indent
    if depth > 6:
        return [pad + "…"]
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if item in (None, "", [], {}) or any(k in str(key).lower() for k in SKIP_KEYS):
                continue
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}{key}:")
                lines.extend(_compact(item, indent + 1, depth + 1))
            else:
                text = str(item)
                lines.append(f"{pad}{key}: {text if len(text) <= 300 else text[:297] + '…'}")
    elif isinstance(value, list):
        for item in value[:100]:
            sub = _compact(item, indent + 1, depth + 1)
            if sub:
                lines.append(f"{pad}- " + sub[0].strip())
                lines.extend(sub[1:])
        if len(value) > 100:
            lines.append(f"{pad}… {len(value) - 100} more")
    else:
        lines.append(pad + str(value))
    return lines


def _json_summary(data) -> str:
    """One line about a JSON result: for lists of things, how many and their names and ids."""
    items = data
    if isinstance(data, dict):  # the list inside a wrapper like {"object": "list", "items": [...]}
        items = data.get("items") if isinstance(data.get("items"), list) else \
            next((v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), data)
    if isinstance(items, list):
        named = []
        for item in items[:4]:
            if isinstance(item, dict):
                label = item.get("name") or item.get("title") or item.get("display_name") or ""
                ident = item.get("id") or ""
                if "value" in item and not isinstance(item["value"], (dict, list)):
                    named.append(f"{label or ident}={item['value']}")  # metrics: keep the numbers
                else:
                    named.append(f"{label} ({ident})" if label and ident else str(label or ident))
        more = f", +{len(items) - 4} more" if len(items) > 4 else ""
        return f"{len(items)} items: " + ", ".join(n for n in named if n) + more if named else f"{len(items)} items"
    if isinstance(data, dict):
        return "fields: " + ", ".join(list(data)[:6])
    return str(data)[:60]


def result_text(result: dict) -> tuple[bool, str, str]:
    """(ok, text for the model, one-line summary) from a tools/call result."""
    parts = []
    for item in result.get("content") or []:
        kind = item.get("type")
        if kind == "text":
            parts.append(item.get("text", ""))
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} ({item.get('mimeType', '?')}) not shown: liftmite cannot see {kind}s]")
        elif kind == "resource":
            res = item.get("resource") or {}
            parts.append(res.get("text") or f"[resource {res.get('uri', '')}]")
        elif kind == "resource_link":
            parts.append(f"[link: {item.get('name', '')} {item.get('uri', '')}]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False, indent=1))
    text = "\n".join(p for p in parts if p).strip() or "(the tool returned nothing)"
    json_summary = ""
    if text[:1] in "{[":
        try:
            data = json.loads(text)
            json_summary = _json_summary(data)
            text = "\n".join(_compact(data)) or text
        except ValueError:
            pass
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + f"\n[... {len(text) - MAX_RESULT_CHARS} more characters cut]"
    ok = not result.get("isError")
    first = json_summary or (text.splitlines()[0] if text else "")
    limit = 140 if json_summary else 60  # the work log keeps only this line of older results
    summary = first if len(first) <= limit else first[:limit - 3] + "…"
    if not ok:
        text = "Error: " + text
        summary = "error: " + summary
    return ok, text, summary


class MCPManager:
    def __init__(self, servers: dict[str, dict], workspace: Path) -> None:
        self.config = {name: spec for name, spec in servers.items() if isinstance(spec, dict)}
        self.workspace = workspace
        self.clients: dict[str, MCPClient] = {}
        self.status: dict[str, ServerStatus] = {name: ServerStatus(name) for name in self.config}
        self.lock = threading.Lock()

    # --- starting and stopping

    def start_all(self, on_change: Optional[Callable[[ServerStatus], None]] = None) -> None:
        """Connect every enabled server, each in its own thread; returns when all have finished."""
        threads = []
        for name, spec in self.config.items():
            if spec.get("enabled", True) is False:
                self.status[name].state = "disabled"
                continue
            thread = threading.Thread(target=self._start, args=(name, spec, on_change), daemon=True,
                                      name=f"mcp-{name}")
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()

    def _start(self, name: str, spec: dict, on_change) -> None:
        status = self.status[name]
        timeout = float(spec.get("timeout", 120))
        try:
            if spec.get("url"):
                transport = HttpTransport(spec["url"], {str(k): str(v) for k, v in (spec.get("headers") or {}).items()})
            elif spec.get("command"):
                env = {str(k): str(Path(v).expanduser()) if str(v).startswith("~") else str(v)
                       for k, v in (spec.get("env") or {}).items()}
                cwd = Path(spec["cwd"]).expanduser() if spec.get("cwd") else self.workspace
                roots = [{"uri": self.workspace.resolve().as_uri(), "name": "working folder"}]
                transport = StdioTransport(str(spec["command"]), [str(a) for a in spec.get("args") or []],
                                           env, cwd, LOG_DIR / f"{name}.log", roots)
            else:
                raise MCPError("needs either command (a local program) or url (a remote server)")
            client = MCPClient(name, transport, timeout)
            try:
                client.initialize(float(spec.get("startup_timeout", 60)))
                specs = client.list_tools()
            except Exception:
                client.close()
                raise
            names = self._register(name, spec, client, specs)
            with self.lock:
                self.clients[name] = client
            status.state, status.tools = "ready", names
            status.title = client.server_info.get("title") or client.server_info.get("name") or ""
        except Exception as error:  # one broken server must not stop the others or the app
            status.state, status.error = "failed", str(error)
        if on_change:
            on_change(status)

    def connect(self, name: str, spec: dict) -> ServerStatus:
        """Connect one server now (used by /add_mcp); replaces a server with the same name."""
        self.remove(name)
        self.config[name] = spec
        self.status[name] = ServerStatus(name)
        self._start(name, spec, None)
        return self.status[name]

    def remove(self, name: str) -> None:
        with self.lock:
            client = self.clients.pop(name, None)
        if client:
            client.close()
        for tool_name in [n for n, t in list(REGISTRY.items()) if getattr(t, "mcp_server", None) == name]:
            REGISTRY.pop(tool_name, None)
        router.GROUPS.pop(f"mcp:{name}", None)
        router.KEYWORDS.pop(f"mcp:{name}", None)
        self.config.pop(name, None)
        self.status.pop(name, None)

    def shutdown(self) -> None:
        with self.lock:
            clients, self.clients = list(self.clients.values()), {}
        for client in clients:
            client.close()
        self._unregister_all()

    # --- tools

    def _tool_name(self, server: str, tool: str) -> str:
        server_slug, tool_slug = _slug(server), _slug(tool)
        singular = server_slug[:-1] if len(server_slug) > 4 and server_slug.endswith("s") else server_slug
        name = tool_slug if singular in tool_slug else f"{server_slug}_{tool_slug}"
        if name in REGISTRY and getattr(REGISTRY[name], "mcp_server", None) != server:
            name = f"{server_slug}_{tool_slug}"
        return name[:64]

    def _register(self, server: str, spec: dict, client: MCPClient, specs: list[dict]) -> list[str]:
        server_word = _slug(server).replace("_", " ")
        names, keywords = [], {server_word, server_word.rstrip("s") if len(server_word) > 4 else server_word}
        keywords.update(str(k).lower() for k in spec.get("keywords") or [])
        note = " ".join((client.instructions or "").split())
        if len(note) > 500:
            note = note[:497] + "…"
        for tool_spec in specs:
            original = tool_spec.get("name")
            if not original:
                continue
            name = self._tool_name(server, original)
            schema = _clean_schema(tool_spec.get("inputSchema") or {})
            params = schema.get("properties") or {}
            required = [r for r in schema.get("required") or [] if r in params]
            description = " ".join((tool_spec.get("description") or tool_spec.get("title") or original).split())
            if len(description) > 300:
                description = description[:297] + "…"
            short = description.split(". ")[0].rstrip(".")
            tool = Tool(name=name, description=f"[{server}] {description}", func=self._caller(client, original),
                        risk=risk_of(tool_spec, spec), group=f"mcp:{server}", params=params, required=required,
                        main_arg=next(iter(params), None),
                        describe_risk=lambda ws, _s=server, _d=short, **a: f"In the {_s} app: {_d}.")
            tool.mcp_server = server  # type: ignore[attr-defined]
            tool.mcp_note = note  # type: ignore[attr-defined]
            REGISTRY[name] = tool
            names.append(name)
            for word in _slug(original).split("_"):
                if len(word) >= 4 and word not in GENERIC_WORDS:
                    keywords.add(word)
                    if len(word) > 4 and word.endswith("s"):
                        keywords.add(word[:-1])  # "events" also matches "event"
        router.GROUPS[f"mcp:{server}"] = names
        router.KEYWORDS[f"mcp:{server}"] = sorted(k for k in keywords if k)
        return names

    def _caller(self, client: MCPClient, original: str):
        def call(ws: Workspace, **args) -> ToolResult:
            try:
                result = client.call_tool(original, args)
            except MCPError as error:
                return ToolResult(False, f"Error: {client.name} could not run {original}: {error}.", "failed")
            ok, text, summary = result_text(result)
            return ToolResult(ok, text, summary)
        return call

    def _unregister_all(self) -> None:
        for name in [n for n, t in list(REGISTRY.items()) if getattr(t, "mcp_server", None)]:
            REGISTRY.pop(name, None)
        for group in [g for g in list(router.GROUPS) if g.startswith("mcp:")]:
            router.GROUPS.pop(group, None)
            router.KEYWORDS.pop(group, None)

    # --- for the UI

    def summary(self) -> str:
        parts = []
        for status in self.status.values():
            if status.state == "ready":
                parts.append(f"{status.name}: {len(status.tools)} tools")
            elif status.state == "failed":
                parts.append(f"{status.name}: failed")
            elif status.state == "disabled":
                parts.append(f"{status.name}: off")
        return " · ".join(parts)
