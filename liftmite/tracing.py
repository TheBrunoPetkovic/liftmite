"""Chat traces: every call to the model, written in full to ~/.liftmite/chat_traces/.

The conversation (conversation.py) is the logical chat. A trace is exactly what the model saw and
said on each call, which matters for debugging, replaying a single step and later metrics.
One JSONL file per chat session, one line per model call.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional


class TraceWriter:
    """Appends one JSON line per model call to a file named by the session's start time."""

    def __init__(self, folder: Path, session_id: Optional[str] = None) -> None:
        self.folder = folder
        self.session_id = session_id
        self.started = datetime.now()
        self.path: Optional[Path] = None  # created on the first call, so empty sessions leave no file
        self.calls = 0

    def _new_path(self) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = self.session_id or self.started.strftime("%Y-%m-%d_%H-%M-%S")
        path = self.folder / f"{stem}.jsonl"
        n = 2
        while path.exists():
            path = self.folder / f"{stem}_{n}.jsonl"
            n += 1
        return path

    def write(
        self,
        *,
        caller: str,
        model: str,
        messages: list[dict],
        reply: str,
        reasoning: str,
        prompt_tokens: int,
        completion_tokens: int,
        duration_s: float,
        stopped: bool = False,
        error: Optional[str] = None,
    ) -> None:
        """Write the line right away, so a crash or Ctrl+C keeps everything up to this call."""
        if self.path is None:
            self.path = self._new_path()
        self.calls += 1
        record = {
            "call": self.calls,
            "time": datetime.now().isoformat(timespec="seconds"),
            "caller": caller,
            "model": model,
            "messages": messages,
            "reply": reply,
            "reasoning": reasoning,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "duration_s": round(duration_s, 3),
            "stopped": stopped,
            "error": error,
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_trace(path: Path) -> list[dict]:
    """All calls of a trace file, in order."""
    calls = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                calls.append(json.loads(line))
    return calls
