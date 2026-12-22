"""Expensive compaction: when the prompt nears its budget, the model summarizes the oldest turns.

- Runs rarely: only when the prompt passes COMPACT_AT of the budget (or on /compact).
- Incremental: the oldest block of turns is merged into the existing summary; the summary is never
  rebuilt from scratch, and between two compactions the start of the prompt stays the same, so
  llama-server's prompt cache keeps working.
- Structured: the summary has fixed fields (goal, decisions, facts, open items), forced with a JSON
  schema so even a small model cannot answer in the wrong shape.
- Exact values are protected: numbers, URLs and file paths from the summarized turns that the
  model left out are added back verbatim.
- What the user asked is never left to the model: the harness itself keeps a short list of the
  user's own messages (oldest first), so "what did I ask you?" can always be answered.
- Lossless underneath: the turns stay in the log; a "summary" event only marks how far it reaches.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Optional

from .conversation import ASSISTANT, TOOL_CALL, TOOL_RESULT, USER, Conversation, Event
from .llm import LLMError, chat_stream
from .prompt import cost, estimate_tokens
from .tracing import TraceWriter

COMPACT_AT = 0.7    # compact when the prompt passes 70% of the budget
KEEP_SHARE = 0.5    # the newest half of the conversation stays verbatim (so ~35% of the budget remains)
MIN_KEEP = 2        # always keep at least the last exchange verbatim
MAX_USER_MESSAGES = 20      # how many of the user's earlier messages the summary lists
USER_MESSAGE_CHARS = 120    # each one shortened to this length

SCHEMA = {
    "type": "object",
    "properties": {
        "goal": {"type": "string"},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "facts": {"type": "array", "items": {"type": "string"}},
        "open_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["goal", "decisions", "facts", "open_items"],
    "additionalProperties": False,
}

INSTRUCTIONS = """\
You keep a short memory of a conversation between a user and an assistant.
Merge the previous memory with the new messages into one updated memory.
- goal: what the user is trying to achieve overall, in one sentence ("" if unclear)
- decisions: things that were decided or agreed
- facts: information worth remembering (names, preferences, results, data); describe what the
  user asked for from the user's side, e.g. "User asked for an essay on the binomial theorem"
- open_items: questions or tasks that are not finished yet
Copy every number, name, URL and file path exactly as written. Leave out small talk.
Keep each item short. Answer only with the JSON object."""

_EXACT = re.compile(
    r"https?://\S+"                                  # URLs
    r"|(?:~|\.{1,2})?/?(?:[\w.-]+/)+[\w.-]+"         # paths like a/b/c.txt or ~/x/y
    r"|\b[\w-]+\.(?:txt|md|py|json|csv|pdf|docx|xlsx|html|jsonl|toml|yaml|yml)\b"  # file names
    r"|\b\d+(?:[.,:]\d+)+\b|\b\d{3,}\b"              # numbers with separators or 3+ digits
)


@dataclass
class CompactionResult:
    compacted: int                   # how many turns were folded into the summary
    error: Optional[str] = None


def needs_compaction(conversation: Conversation, budget: int, prompt_tokens: int) -> bool:
    return prompt_tokens > COMPACT_AT * budget and bool(pick_block(conversation))


def pick_block(conversation: Conversation, keep_share: float = KEEP_SHARE) -> list[Event]:
    """The oldest turns to summarize. The newest turns making up keep_share of the conversation
    stay verbatim (at least the last exchange). Measured as a share, not in absolute tokens, so it
    works the same whatever the template adds per message. The block always ends after an answer,
    so a question is never split from its reply."""
    turns = conversation.turns
    total = sum(cost(e) for e in turns)
    keep, used = 0, 0
    for event in reversed(turns):
        c = cost(event)
        if keep >= MIN_KEEP and used + c > keep_share * total:
            break
        keep += 1
        used += c
    block = turns[: len(turns) - keep]
    while block and block[-1].type not in (ASSISTANT, TOOL_RESULT):
        block.pop()
    return block


def transcript(block: list[Event]) -> str:
    names = {USER: "User", ASSISTANT: "Assistant", TOOL_CALL: "Tool call", TOOL_RESULT: "Tool result"}
    lines = []
    for event in block:
        text = event.content if event.type != TOOL_RESULT else event.content[:1500]
        lines.append(f"{names[event.type]}: {text}")
    return "\n\n".join(lines)


def shorten(text: str, limit: int = USER_MESSAGE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_summary(data: dict) -> str:
    parts = []
    if data.get("user_messages"):
        parts.append("The user's earlier messages, oldest first:\n"
                     + "\n".join(f'{i}. "{m}"' for i, m in enumerate(data["user_messages"], 1)))
    if data.get("goal"):
        parts.append(f"Goal: {data['goal']}")
    for key, title in (("decisions", "Decisions"), ("facts", "Facts"), ("open_items", "Open items")):
        items = [str(x).strip() for x in data.get(key) or [] if str(x).strip()]
        if items:
            parts.append(title + ":\n" + "\n".join(f"- {item}" for item in items))
    return "\n".join(parts)


def missing_exact_values(block: list[Event], summary_text: str, previous: str) -> list[str]:
    found: list[str] = []
    for event in block:
        if event.type == TOOL_RESULT:
            continue  # tool output is too noisy; its key values come through the answers
        for value in _EXACT.findall(event.content):
            value = value.rstrip(".,;:!?)\"'")
            if value and value not in summary_text and value not in previous and value not in found:
                found.append(value)
    return found[:15]


def parse(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def compact(conversation: Conversation, server_url: str, model: str,
            trace: Optional[TraceWriter] = None, keep_share: float = KEEP_SHARE,
            attempts: int = 1) -> CompactionResult:
    """Fold the oldest block of turns into the summary. Safe to fail: on any problem the
    conversation is left exactly as it was."""
    block = pick_block(conversation, keep_share)
    if not block:
        return CompactionResult(0)
    previous = conversation.summary_data or {}
    model_part = {k: v for k, v in previous.items() if k in SCHEMA["properties"]}
    previous_json = json.dumps(model_part, ensure_ascii=False, indent=1) if model_part else "(none yet)"
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": f"Previous memory:\n{previous_json}\n\nNew messages:\n{transcript(block)}"},
    ]
    extra = {
        "response_format": {"type": "json_schema", "json_schema": {"name": "memory", "schema": SCHEMA}},
        "chat_template_kwargs": {"enable_thinking": False},  # summaries do not need reasoning
        "temperature": 0.2,
    }
    started = time.monotonic()
    reply, reasoning, error = "", "", None
    usage = None
    for _ in range(attempts):  # more than one for servers that do not force the JSON format
        try:
            result = chat_stream(server_url, model, messages, extra_body=extra)
            reply, reasoning, usage, error = result.answer, result.reasoning, result.usage, None
            if parse(reply) is not None:
                break
        except LLMError as exc:
            error = str(exc)
    if trace is not None:
        try:
            trace.write(caller="compaction", model=model, messages=messages, reply=reply, reasoning=reasoning,
                        prompt_tokens=usage.prompt_tokens if usage else 0,
                        completion_tokens=usage.completion_tokens if usage else 0,
                        duration_s=time.monotonic() - started, error=error)
        except OSError:
            pass
    if error:
        return CompactionResult(0, error)
    data = parse(reply)
    if data is None:
        return CompactionResult(0, "the model did not return a valid summary")
    data = {key: data.get(key) or ([] if key != "goal" else "") for key in SCHEMA["properties"]}
    user_messages = list(previous.get("user_messages") or []) + [shorten(e.content) for e in block if e.type == USER]
    data["user_messages"] = user_messages[-MAX_USER_MESSAGES:]
    text = render_summary(data)
    missing = missing_exact_values(block, text, conversation.summary)
    if missing:
        data["facts"] = list(data["facts"]) + [f"Exact values mentioned earlier: {', '.join(missing)}"]
        text = render_summary(data)
    conversation.add_summary(text, upto=block[-1].id, data=data, tokens=estimate_tokens(text))
    return CompactionResult(len(block))
