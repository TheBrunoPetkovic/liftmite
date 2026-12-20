"""User settings and data folder (~/.liftmite)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

CONFIG_DIR = Path.home() / ".liftmite"
CONFIG_FILE = CONFIG_DIR / "config.toml"
TRACES_DIR = CONFIG_DIR / "chat_traces"
SESSIONS_DIR = CONFIG_DIR / "sessions"

DEFAULT_CONFIG = """\
# liftmite settings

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
"""


@dataclass
class Config:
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
    for key in ("server_url", "model", "model_file", "models_dir", "server_command", "pill_caps", "permissions", "embedding_url", "browser_engine"):
        if isinstance(data.get(key), str):
            setattr(config, key, data[key])
    if isinstance(data.get("context_budget"), int) and data["context_budget"] > 0:
        config.context_budget = data["context_budget"]
    for key in ("thinking", "tool_embeddings"):
        if isinstance(data.get(key), bool):
            setattr(config, key, data[key])
    if isinstance(data.get("embedding_threshold"), (int, float)):
        config.embedding_threshold = float(data["embedding_threshold"])
    config.embedding_url = config.embedding_url.rstrip("/")
    config.server_url = config.server_url.rstrip("/")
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
    text = pattern.sub(lambda _: line, text, count=1) if pattern.search(text) else text.rstrip("\n") + "\n" + line + "\n"
    CONFIG_FILE.write_text(text, encoding="utf-8")
