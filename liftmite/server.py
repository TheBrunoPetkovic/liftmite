"""Starting llama-server in the background when liftmite opens and finds no server running.

liftmite only offers this; the user answers Y/n. The server is started detached, so it keeps
running after liftmite quits and the next start is instant. Its output goes to
~/.liftmite/llama-server.log.

Which model: `model_file` in config.toml if set, otherwise the first chat model (.gguf) found in
the usual places. `server_command` in config.toml replaces the whole command when set.
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from .config import CONFIG_DIR, Config, models_folder
from .llm import server_info
from . import strata
from .hardware import detect
from .local_models import describe

LOG_FILE = CONFIG_DIR / "llama-server.log"
PID_FILE = CONFIG_DIR / "llama-server.pid"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
NOT_CHAT_MODELS = ("embed", "rerank", "mmproj", "engram")  # gguf files that cannot answer chat requests
STARTUP_TIMEOUT = 240  # seconds; a large model on a slow disk can take a while to load


def model_folders(config: Optional[Config] = None) -> list[Path]:
    """Where .gguf files usually are, most specific first."""
    home = Path.home()
    repo_parent = Path(__file__).resolve().parents[2]  # the folder that holds the liftmite checkout
    first = [models_folder(config)] if config and config.models_dir else []
    return first + [CONFIG_DIR / "models", repo_parent / "models", home / "models",
            home / ".cache" / "llama.cpp", home / "Library" / "Caches" / "llama.cpp",
            home / ".cache" / "huggingface" / "hub",
            home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models",
            home / ".strata" / "models", home / "Documents" / "Strata" / "models"]


@dataclass
class Plan:
    """What liftmite would start, or why it cannot."""
    command: list[str] = field(default_factory=list)
    model: Optional[Path] = None
    port: str = ""
    error: str = ""          # set when nothing can be started; says what the user can do
    program: str = "llama-server"
    name: str = ""           # shown when there is no model file
    cwd: str = ""
    log: Path = LOG_FILE
    pid_file: Path = PID_FILE
    kind: str = ""           # "remote", "no_server_binary" or "no_model" when error is set

    @property
    def label(self) -> str:
        name = self.model.name if self.model else self.name or "custom command"
        return f"{self.program} · {name} · port {self.port}"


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
    """What to start for the backend in use."""
    return strata_plan(config) if config.backend == "strata" else llama_plan(config)


def strata_plan(config: Config, name: str = "") -> Plan:
    port = str(urlparse(config.strata_url).port or 8080)
    if not is_local(config.strata_url):
        return Plan(port=port, program="Strata", kind="remote",
                    error=f"The Strata server {config.strata_url} is not on this computer, so liftmite cannot start it.")
    command, cwd, model, error = strata.start_command(config, name)
    return Plan(command=command, port=port, program="Strata", name=model, cwd=cwd, error=error,
                kind="no_strata" if error else "", log=strata.LOG_FILE, pid_file=strata.PID_FILE)


def llama_plan(config: Config, model_path: Optional[Path] = None) -> Plan:
    """The llama-server command. model_path (from /model) wins over model_file, and takes the place of the
    model in a custom server_command, whose other options are kept."""
    parsed = urlparse(config.server_url)
    host = parsed.hostname or "127.0.0.1"
    port = str(parsed.port or 8080)
    if not is_local(config.server_url):
        return Plan(port=port, kind="remote", error=f"The server address {config.server_url} is not on this "
                                                   "computer, so liftmite cannot start it.")
    if config.server_command:
        command = shlex.split(config.server_command)
        if model_path:
            at = next((i for i, part in enumerate(command[:-1]) if part in ("-m", "--model")), None)
            if at is None:
                return Plan(port=port, kind="custom_command",
                            error="server_command in ~/.liftmite/config.toml has no -m option, so liftmite cannot "
                                  "change its model. Remove server_command to use /model.")
            command[at + 1] = str(model_path)
        return Plan(command=command, model=model_path, port=port)
    binary = find_llama_server()
    if not binary:
        return Plan(port=port, kind="no_server_binary",
                    error="llama-server is not installed. Install it with: brew install llama.cpp")
    model = model_path or find_model(config)
    if not model:
        where = config.model_file or ", ".join(str(f) for f in model_folders(config)[:3])
        return Plan(port=port, kind="no_model", error=f"No model (.gguf) found in {where}. "
                                     "Set model_file in ~/.liftmite/config.toml to the model you want.")
    # The server's context only has to hold liftmite's budget plus the reply; more costs memory.
    context = max(16384, config.context_budget + 4096)
    command = [binary, "-m", str(model), "--alias", config.model, "--jinja", "-c", str(context),
               "-np", "1", "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
               "-ngl", "99", "--host", host, "--port", port]
    info = describe(model)
    if info.arch.startswith("qwen4"):
        # Qwen4's n-gram table (over 11 GB) is read from disk as needed instead of filling the memory.
        command += ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
    room = detect().model_memory()
    if info.experts and room and info.memory_needed > room:
        # A mixture-of-experts model larger than the memory: keep the experts in the file, read them as
        # needed, and give the graphics part a cache for the busiest ones.
        command += ["-cmoe", "--moe-cache-mib", str(int(room * 0.4 / 1024 / 1024))]
    return Plan(command=command, model=model, port=port)


def _listener(port: str) -> Optional[int]:
    """The process listening on the port, or None."""
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                             capture_output=True, text=True, timeout=10).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return int(out[0]) if out else None


def stop_running(server_url: str, timeout: float = 20) -> str:
    """Stop the llama-server on our port so another model can load. Returns an error, or ""."""
    port = str(urlparse(server_url).port or 8080)
    pid = _listener(port)
    if pid is None:
        if server_info(server_url, timeout=1).online:
            return f"could not find the program that uses port {port}; stop it yourself and try again"
        return ""
    name = subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True, text=True).stdout.strip()
    if "llama" not in Path(name).name:
        return f"port {port} is used by another program ({name or pid}), so liftmite left it alone"
    try:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while _listener(port) == pid:
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                time.sleep(1)
                break
            time.sleep(0.2)
    except ProcessLookupError:
        pass
    except PermissionError:
        return f"not allowed to stop the running llama-server (process {pid})"
    return ""


def explain(error: str) -> str:
    """A next step for the start-up errors an outdated llama.cpp gives with a newer model."""
    if "unknown model architecture" in error or "invalid argument" in error:
        return error + "\nYour llama.cpp may be too old for this model. Update it with: brew upgrade llama.cpp"
    return error


_started: list[tuple[subprocess.Popen, str]] = []  # the servers this run of liftmite started
closing = threading.Event()                        # liftmite is quitting: start nothing, wait for nothing


def start(p: Plan) -> subprocess.Popen:
    """Start the server in the background, writing its output to the log file."""
    if closing.is_set():
        raise OSError("liftmite is closing")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(p.log, "w", encoding="utf-8")
    log.write("$ " + " ".join(shlex.quote(part) for part in p.command) + "\n")
    log.flush()
    process = subprocess.Popen(p.command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True, cwd=p.cwd or None)
    _started.append((process, p.program))
    p.pid_file.write_text(f"{process.pid}\n")
    return process


def stop_started(timeout: float = 5) -> None:
    """On quitting: stop the servers this run started. One that was already running stays."""
    closing.set()
    running = [(process, program) for process, program in _started if process.poll() is None]
    _started.clear()
    for process, program in running:
        try:
            if program == "Strata":
                process.terminate()  # it stops its own engine, in the right order
            else:
                os.killpg(process.pid, signal.SIGTERM)  # also when server_command is a wrapper script
        except (ProcessLookupError, PermissionError):
            pass
    deadline = time.monotonic() + timeout
    for process, program in running:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            if program != "Strata":  # Strata may need longer and finishes on its own
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass


def log_tail(lines: int = 4, log: Path = LOG_FILE) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    tail = [line.strip() for line in text.splitlines() if line.strip()][-lines:]
    return "\n".join(tail)


def wait_until_ready(server_url: str, process: subprocess.Popen,
                     should_stop: Callable[[], bool] = lambda: False,
                     timeout: float = STARTUP_TIMEOUT, log: Path = LOG_FILE) -> tuple[bool, str]:
    """Wait for /health to answer. Returns (ready, error)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            tail = log_tail(log=log)
            return False, f"the model server stopped (exit code {code})." + (f"\n{tail}" if tail else "")
        if server_info(server_url, timeout=1).online:
            return True, ""
        if closing.is_set():
            return False, "liftmite is closing"
        if should_stop():
            return False, "stopped waiting; the server may still be loading in the background"
        time.sleep(0.5)
    return False, f"the server did not answer within {int(timeout)} s. See {log}"
