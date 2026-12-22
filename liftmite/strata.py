"""Strata as the model server (https://github.com/Niko1221/Strata), instead of llama-server.

Strata runs large mixture-of-experts models such as Qwen4-35B-A3B on computers they would not fit in.
Its server speaks the same OpenAI-style API, with one difference that matters here: it does not force
replies into a JSON schema, so the agent checks each action itself (see actions.py).

Strata's own setup writes a start script per installed model (run-<model>.sh). liftmite runs that
command, without its "open the browser" option. A server the Strata app already runs is used as it is.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .config import CONFIG_DIR, Config

LOG_FILE = CONFIG_DIR / "strata-server.log"
PID_FILE = CONFIG_DIR / "strata-server.pid"
STOP_TIMEOUT = 45  # Strata finishes cleanly on SIGTERM, which can take a while


@dataclass
class Installed:
    name: str            # "qwen4-35b-a3b-compact"
    command: list[str]
    cwd: str


def install_folder() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "strata" / "install"


def installed() -> list[Installed]:
    """The models Strata has set up on this computer, newest first."""
    try:
        scripts = sorted(install_folder().glob("run-*.sh"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    found = []
    for script in scripts:
        command, cwd = [], ""
        try:
            for line in script.read_text(encoding="utf-8").splitlines():
                words = shlex.split(line, comments=True)
                if words[:1] == ["cd"] and len(words) == 2:
                    cwd = words[1]
                elif words[:1] == ["exec"]:
                    command = [w for w in words[1:] if w != "--open"]
        except (OSError, ValueError):
            continue
        if command and any(part.endswith("server.py") for part in command):
            found.append(Installed(script.stem.removeprefix("run-"), command, cwd))
    return found


def start_command(config: Config, name: str = "") -> tuple[list[str], str, str, str]:
    """(command, working folder, model name, error)."""
    if config.strata_command:
        return shlex.split(config.strata_command), "", "custom command", ""
    models = installed()
    wanted = name or config.strata_model
    model = next((m for m in models if m.name == wanted), None) or (models[0] if models and not name else None)
    if model is None:
        return [], "", "", (f"Strata has no model called {name}." if name else
                            "Strata has no installed model. Install one in the Strata app, then try again.")
    command = list(model.command)
    port = str(urlparse(config.strata_url).port or 8080)
    if "--port" in command[:-1]:
        command[command.index("--port") + 1] = port
    else:
        command += ["--port", port]
    return command, model.cwd, model.name, ""


def _our_pid() -> int:
    """The process id of a Strata server that liftmite started and that still runs, or 0."""
    try:
        pid = int(PID_FILE.read_text().strip())
        args = subprocess.run(["ps", "-p", str(pid), "-o", "stat=", "-o", "args="], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0
    return pid if "server.py" in args and not args.startswith("Z") else 0


def started_by_liftmite() -> bool:
    return _our_pid() > 0


def stop() -> bool:
    """Stop the server liftmite started. One started by the Strata app is left alone."""
    pid = _our_pid()
    if not pid:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_TIMEOUT
        while _our_pid() == pid:
            if time.monotonic() > deadline:
                os.killpg(pid, signal.SIGKILL)  # started in its own group, together with its engine
                break
            time.sleep(0.3)
    except (ProcessLookupError, PermissionError):
        pass
    return True
