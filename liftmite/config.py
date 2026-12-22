"""User settings and data folder (~/.liftmite)."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
import re
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

CONFIG_DIR = Path.home() / ".liftmite"
CONFIG_FILE = CONFIG_DIR / "config.toml"
TRACES_DIR = CONFIG_DIR / "chat_traces"
SESSIONS_DIR = CONFIG_DIR / "sessions"
BACKENDS = ("llama.cpp", "strata")

DEFAULT_CONFIG = """\
# liftmite settings

# The program that runs the model: "llama.cpp" (llama-server) or "strata". Change it with /backend.
backend = "llama.cpp"
# Strata: its address, the installed model to start (empty: the newest), the key if you set one in
# Strata, and a start command that replaces the one Strata's setup wrote.
strata_url = "http://127.0.0.1:8080"
strata_model = ""
strata_api_key = ""
strata_command = ""

# Address of the local llama-server (OpenAI-compatible API).
server_url = "http://127.0.0.1:8091"

# Model name sent to the server (the --alias given to llama-server).
model = "local-model"

# When the server is not running, liftmite offers to start it (Y/n) with llama-server and this
# model file. Empty: liftmite uses the first chat model (.gguf) it finds in ~/.liftmite/models,
# a "models" folder next to the liftmite folder, ~/models or the Hugging Face cache.
model_file = ""
# Where the setup (/setup or "liftmite setup") saves downloaded models. Empty: ~/.liftmite/models
models_dir = ""
# Replaces the whole start command when set, for example:
# server_command = "llama-server -m /path/to/model.gguf --port 8091 --jinja"
server_command = ""

# How many tokens of context liftmite aims to use. The bar at the bottom fills up towards this.
context_budget = 8192

# Ends of the "you" and "liftmite" pills: "nerd" for rounded ends (needs a Nerd Font in the
# terminal), "flat" for square ends that work with any font.
pill_caps = "flat"

# Starting values for things you can change during a session.
# permissions: "always" (ask before any action), "dangerous" (ask before actions that change
# something) or "yolo" (never ask). Change it in a session with /permissions.
permissions = "dangerous"
# thinking: let the model reason before it acts or answers (slower). Toggle it with /thinking.
thinking = false

# Tool router with embeddings (toggle with /tool_embeddings). Needs the embedding server:
# bash ~/Desktop/diplomski/start_embeddings.sh
tool_embeddings = false
embedding_url = "http://127.0.0.1:8092"
# How similar (cosine, 0 to 1) a request must be to a tool's examples for the tool to be offered.
embedding_threshold = 0.5

# Browser for web pages: "auto" (Lightpanda, with Chromium when a page needs it or after a login),
# "lightpanda" or "chromium".
browser_engine = "auto"

# Apps liftmite can use through MCP servers. Each server is a table; its tools are offered when a
# request mentions the app (its name, words from its tool names, or the keywords you list).
# Tools that change something ask first, like liftmite's own. Type /add_mcp to add one with a short
# form (it tests the connection and writes the table below), and /mcp to see what is connected.
#
# [mcp_servers.notes]                       # a local program (stdin/stdout)
# command = "npx"
# args = ["-y", "@modelcontextprotocol/server-memory"]
# env = { }
# keywords = ["remember", "zapamti"]
#
# [mcp_servers.calendar]                    # a remote server (streamable HTTP)
# url = "https://example.com/mcp"
# headers = { Authorization = "Bearer YOUR_TOKEN" }
# risk = "read-only"                        # for tools that do not say what they do (default: writes)
# tool_risk = { delete_event = "destructive" }
# enabled = true
"""


@dataclass
class Config:
    backend: str = "llama.cpp"
    strata_url: str = "http://127.0.0.1:8080"
    strata_model: str = ""
    strata_api_key: str = ""
    strata_command: str = ""
    server_url: str = "http://127.0.0.1:8091"
    model: str = "local-model"
    model_file: str = ""
    models_dir: str = ""
    server_command: str = ""
    context_budget: int = 8192
    pill_caps: str = "flat"
    permissions: str = "dangerous"
    thinking: bool = False
    tool_embeddings: bool = False
    embedding_url: str = "http://127.0.0.1:8092"
    embedding_threshold: float = 0.5
    browser_engine: str = "auto"
    mcp_servers: dict = field(default_factory=dict)

    @property
    def url(self) -> str:
        """The address of the model server in use."""
        return self.strata_url if self.backend == "strata" else self.server_url

    @property
    def model_name(self) -> str:
        return "strata" if self.backend == "strata" else self.model

    @property
    def strict_json(self) -> bool:
        """Whether the server forces replies into a JSON schema."""
        return self.backend != "strata"


def load_config() -> Config:
    """Read ~/.liftmite/config.toml, creating the folder and a default file on first run."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(exist_ok=True)
    SESSIONS_DIR.mkdir(exist_ok=True)
    if not CONFIG_FILE.exists():
        CONFIG_FILE.write_text(DEFAULT_CONFIG, encoding="utf-8")
    config = Config()
    try:
        data = tomllib.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return config
    for key in ("backend", "strata_url", "strata_model", "strata_api_key", "strata_command", "server_url", "model", "model_file", "models_dir", "server_command", "pill_caps", "permissions", "embedding_url", "browser_engine"):
        if isinstance(data.get(key), str):
            setattr(config, key, data[key])
    if isinstance(data.get("context_budget"), int) and data["context_budget"] > 0:
        config.context_budget = data["context_budget"]
    for key in ("thinking", "tool_embeddings"):
        if isinstance(data.get(key), bool):
            setattr(config, key, data[key])
    if isinstance(data.get("embedding_threshold"), (int, float)):
        config.embedding_threshold = float(data["embedding_threshold"])
    if isinstance(data.get("mcp_servers"), dict):
        config.mcp_servers = {k: v for k, v in data["mcp_servers"].items() if isinstance(v, dict)}
    config.embedding_url = config.embedding_url.rstrip("/")
    config.server_url = config.server_url.rstrip("/")
    config.strata_url = config.strata_url.rstrip("/")
    if config.backend not in BACKENDS:
        config.backend = "llama.cpp"
    if config.strata_api_key:
        from .llm import API_KEYS
        API_KEYS[config.strata_url] = config.strata_api_key
    return config


def models_folder(config: Config) -> Path:
    return Path(config.models_dir).expanduser() if config.models_dir else CONFIG_DIR / "models"


def set_config_value(key: str, value: str) -> None:
    """Set one string setting in config.toml, keeping the file's comments and other lines."""
    import json
    import re

    line = f"{key} = {json.dumps(value)}"  # a JSON string is also a valid TOML string
    try:
        text = CONFIG_FILE.read_text(encoding="utf-8")
    except OSError:
        text = DEFAULT_CONFIG
    pattern = re.compile(rf"^{re.escape(key)}\s*=.*$", re.MULTILINE)
    if pattern.search(text):
        text = pattern.sub(lambda _: line, text, count=1)
    else:
        # A new top-level key must come before the first [table], or TOML puts it inside that table.
        table = re.search(r"^\[", text, re.MULTILINE)
        if table:
            text = text[:table.start()] + line + "\n\n" + text[table.start():]
        else:
            text = text.rstrip("\n") + "\n" + line + "\n"
    CONFIG_FILE.write_text(text, encoding="utf-8")


def _toml_value(value) -> str:
    import json

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            bare = re.fullmatch(r"[A-Za-z0-9_-]+", str(key))
            items.append(f"{key if bare else json.dumps(str(key))} = {_toml_value(item)}")
        return "{ " + ", ".join(items) + " }" if items else "{ }"
    return json.dumps(str(value), ensure_ascii=False)  # a JSON string is a valid TOML basic string


def save_mcp_server(name: str, spec: dict) -> None:
    """Write [mcp_servers.<name>] to config.toml, replacing a table of that name if there is one."""
    try:
        text = CONFIG_FILE.read_text(encoding="utf-8")
    except OSError:
        text = DEFAULT_CONFIG
    header = f"[mcp_servers.{name}]"
    lines = text.splitlines()
    kept, skipping = [], False
    for line in lines:
        stripped = line.strip()
        if stripped == header:
            skipping = True
            continue
        if skipping and stripped.startswith("["):
            skipping = False
        if not skipping:
            kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    block = [header] + [f"{key} = {_toml_value(value)}" for key, value in spec.items()]
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text("\n".join(kept + ["", *block]) + "\n", encoding="utf-8")


def remove_mcp_server(name: str) -> None:
    save_mcp_server(name, {})
    text = CONFIG_FILE.read_text(encoding="utf-8")
    CONFIG_FILE.write_text(text.replace(f"\n[mcp_servers.{name}]\n", "\n"), encoding="utf-8")
