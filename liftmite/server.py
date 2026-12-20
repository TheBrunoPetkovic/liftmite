"""Starting llama-server in the background when liftmite opens and finds no server running.

liftmite only offers this; the user answers Y/n. The server is started detached, so it keeps
running after liftmite quits and the next start is instant. Its output goes to
~/.liftmite/llama-server.log.

Which model: `model_file` in config.toml if set, otherwise the first chat model (.gguf) found in
the usual places. `server_command` in config.toml replaces the whole command when set.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from .config import CONFIG_DIR, Config, models_folder
from .llm import server_info

LOG_FILE = CONFIG_DIR / "llama-server.log"
PID_FILE = CONFIG_DIR / "llama-server.pid"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
NOT_CHAT_MODELS = ("embed", "rerank", "mmproj")  # gguf files that cannot answer chat requests
STARTUP_TIMEOUT = 240  # seconds; a large model on a slow disk can take a while to load


def model_folders(config: Optional[Config] = None) -> list[Path]:
    """Where .gguf files usually are, most specific first."""
    home = Path.home()
    repo_parent = Path(__file__).resolve().parents[2]  # the folder that holds the liftmite checkout
    first = [models_folder(config)] if config and config.models_dir else []
    return first + [CONFIG_DIR / "models", repo_parent / "models", home / "models",
            home / ".cache" / "llama.cpp", home / "Library" / "Caches" / "llama.cpp",
            home / ".cache" / "huggingface" / "hub"]


@dataclass
class Plan:
    """What liftmite would start, or why it cannot."""
    command: list[str] = field(default_factory=list)
    model: Optional[Path] = None
    port: str = ""
    error: str = ""          # set when nothing can be started; says what the user can do
    kind: str = ""           # "remote", "no_server_binary" or "no_model" when error is set

    @property
    def label(self) -> str:
        name = self.model.name if self.model else "custom command"
        return f"llama-server · {name} · port {self.port}"


def is_local(server_url: str) -> bool:
    return (urlparse(server_url).hostname or "") in LOCAL_HOSTS


def find_llama_server() -> Optional[str]:
    found = shutil.which("llama-server")
    if found:
        return found
    for folder in ("/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local" / "bin")):
        candidate = Path(folder) / "llama-server"
        if candidate.is_file():
            return str(candidate)
    return None


def find_model(config: Config) -> Optional[Path]:
    if config.model_file:
        path = Path(config.model_file).expanduser()
        return path if path.is_file() else None
    for folder in model_folders(config):
        if not folder.is_dir():
            continue
        try:
            files = sorted(folder.rglob("*.gguf"))
        except OSError:
            continue
        for path in files:
            name = path.name.lower()
            # Split models come as name-00001-of-00003.gguf; llama-server is given the first part.
            if any(word in name for word in NOT_CHAT_MODELS) or ("-of-" in name and "-00001-of-" not in name):
                continue
            if path.is_file():
                return path
    return None


def plan(config: Config) -> Plan:
    parsed = urlparse(config.server_url)
    host = parsed.hostname or "127.0.0.1"
    port = str(parsed.port or 8080)
    if not is_local(config.server_url):
        return Plan(port=port, kind="remote", error=f"The server address {config.server_url} is not on this "
                                                   "computer, so liftmite cannot start it.")
    if config.server_command:
        return Plan(command=shlex.split(config.server_command), port=port)
    binary = find_llama_server()
    if not binary:
        return Plan(port=port, kind="no_server_binary",
                    error="llama-server is not installed. Install it with: brew install llama.cpp")
    model = find_model(config)
    if not model:
        where = config.model_file or ", ".join(str(f) for f in model_folders(config)[:3])
        return Plan(port=port, kind="no_model", error=f"No model (.gguf) found in {where}. "
                                     "Set model_file in ~/.liftmite/config.toml to the model you want.")
    # The server's context only has to hold liftmite's budget plus the reply; more costs memory.
    context = max(16384, config.context_budget + 4096)
    command = [binary, "-m", str(model), "--alias", config.model, "--jinja", "-c", str(context),
               "-np", "1", "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
               "-ngl", "99", "--host", host, "--port", port]
    return Plan(command=command, model=model, port=port)


def start(p: Plan) -> subprocess.Popen:
    """Start the server detached from liftmite, writing its output to the log file."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(LOG_FILE, "w", encoding="utf-8")
    log.write("$ " + " ".join(shlex.quote(part) for part in p.command) + "\n")
    log.flush()
    process = subprocess.Popen(p.command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True)
    PID_FILE.write_text(f"{process.pid}\n")
    return process


def log_tail(lines: int = 4) -> str:
    try:
        text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    tail = [line.strip() for line in text.splitlines() if line.strip()][-lines:]
    return "\n".join(tail)


def wait_until_ready(server_url: str, process: subprocess.Popen,
                     should_stop: Callable[[], bool] = lambda: False,
                     timeout: float = STARTUP_TIMEOUT) -> tuple[bool, str]:
    """Wait for /health to answer. Returns (ready, error)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            tail = log_tail()
            return False, f"llama-server stopped (exit code {code})." + (f"\n{tail}" if tail else "")
        if server_info(server_url, timeout=1).online:
            return True, ""
        if should_stop():
            return False, "stopped waiting; the server may still be loading in the background"
        time.sleep(0.5)
    return False, f"the server did not answer within {int(timeout)} s. See {LOG_FILE}"
