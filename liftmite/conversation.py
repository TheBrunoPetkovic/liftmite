"""Chat history as an append-only event log.

What is stored and what is sent to the model are two different things:

- The log (this file) is raw and lossless. Events are only ever added, never changed or removed,
  and every event is written to ~/.liftmite/sessions/<session>.jsonl as soon as it happens.
- The prompt is an optimized view built from the log on every call (prompt.py).

Why the log is never compressed: summaries by a small model lose numbers, URLs and names; the
original is needed for debugging, evals and re-compacting later; and rewriting history on every
turn would break llama-server's prompt cache.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# Event types. tool_call and tool_result are logged already; how they are shown to the model is
# decided together with the agent loop (TODO item 5).
USER, ASSISTANT, TOOL_CALL, TOOL_RESULT, RETRACT = "user", "assistant", "tool_call", "tool_result", "retract"
SUMMARY = "summary"  # compaction result: the whole new summary, covering every turn up to extra["upto"]
# Only these go back to the model in later calls. Tool calls and results stay inside their task:
# they are logged here, but once a task is done only its final answer is part of the history.
TURN_TYPES = (USER, ASSISTANT)


@dataclass
class Event:
    id: int
    type: str
    content: str
    tokens: int = 0                      # size of this event in model tokens
    time: str = ""
    extra: dict = field(default_factory=dict)


class Conversation:
    """One chat session. Each conversation owns its own log, so a subagent can later be just a new
    Conversation with a fresh context."""

    def __init__(self, session_id: str, log_dir: Optional[Path] = None, system: Optional[str] = None) -> None:
        self.session_id = session_id
        self.log_path = (log_dir / f"{session_id}.jsonl") if log_dir else None
        self.system = system          # slot for the system prompt; liftmite does not have one yet
        self.pinned: list[str] = []   # facts that must always reach the model (goal, preferences)
        self.events: list[Event] = []
        self.last_prompt_tokens = 0   # prompt size the server reported for the last call

    # --- writing

    def add(self, type: str, content: str, tokens: int = 0, **extra) -> Event:
        event = Event(len(self.events) + 1, type, content, tokens,
                      datetime.now().isoformat(timespec="seconds"), extra)
        self.events.append(event)
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
            except OSError:
                pass  # a log that cannot be written must never break the chat
        return event

    def add_user(self, text: str, tokens: int = 0) -> Event:
        return self.add(USER, text, tokens)

    def add_assistant(self, text: str, tokens: int = 0, stopped: bool = False) -> Event:
        """Only the final answer is stored; the model's reasoning goes to the trace, not here."""
        return self.add(ASSISTANT, text, tokens, **({"stopped": True} if stopped else {}))

    def drop_unanswered_user(self, reason: str = "no answer") -> None:
        """If the last active message is a question without an answer (for example the call
        failed), take it out of the conversation. The log keeps it and records a retraction."""
        turns = self.turns
        if turns and turns[-1].type == USER:
            self.add(RETRACT, reason, ref=turns[-1].id)

    # --- reading

    def _last_summary(self) -> Optional[Event]:
        for event in reversed(self.events):
            if event.type == SUMMARY:
                return event
        return None

    @property
    def summary(self) -> str:
        """Text of the latest summary of the older part of the conversation ("" if none yet)."""
        event = self._last_summary()
        return event.content if event else ""

    @property
    def summary_data(self) -> Optional[dict]:
        event = self._last_summary()
        return event.extra.get("data") if event else None

    @property
    def compacted_upto(self) -> int:
        """Id of the last turn covered by the summary; those turns are no longer sent verbatim."""
        event = self._last_summary()
        return event.extra.get("upto", 0) if event else 0

    def add_summary(self, text: str, upto: int, data: Optional[dict] = None, tokens: int = 0) -> Event:
        return self.add(SUMMARY, text, tokens, upto=upto, **({"data": data} if data else {}))

    @property
    def turns(self) -> list[Event]:
        """Turns still sent verbatim: not retracted and not yet covered by the summary."""
        retracted = {e.extra.get("ref") for e in self.events if e.type == RETRACT}
        upto = self.compacted_upto
        return [e for e in self.events
                if e.type in TURN_TYPES and e.id not in retracted and e.id > upto]

    @property
    def messages(self) -> list[dict]:
        """The whole conversation as model messages, with no budget applied."""
        from .prompt import build_prompt

        return build_prompt(self, budget=None)

    def __len__(self) -> int:
        return len(self.turns)


def new_session_id(*folders: Path) -> str:
    """A session id from the current time, unique across the given folders."""
    stem = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    candidate, n = stem, 2
    while any((folder / f"{candidate}.jsonl").exists() for folder in folders):
        candidate = f"{stem}_{n}"
        n += 1
    return candidate
