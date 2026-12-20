"""Builds what the model sees on each call from the conversation log.

Layers, in this order:
  1. system prompt       never changes, so the cached prompt prefix stays the same
  2. pinned facts        goal, user preferences, key data
  3. summary             of the older part of the conversation (written by compaction.py)
  4. recent turns        the newest messages, verbatim, as many as fit in the budget

Layers 1 to 3 are merged into one system message, because many chat templates only accept a
single system message at the start.

Cheap compaction happens here, on every call, without the model: reasoning is never part of the
log, only the latest tool result is sent in full (older ones become a one-line stub), and long
tool output is cut to a fixed length.
"""

from __future__ import annotations

from typing import Optional

from .conversation import ASSISTANT, TOOL_CALL, TOOL_RESULT, USER, Conversation, Event

REPLY_RESERVE = 1024     # tokens kept free for the model's answer
MAX_TOOL_CHARS = 4000    # longer tool output is cut to this many characters


def estimate_tokens(text: str) -> int:
    """Rough token count when the server cannot tell us (about 4 characters per token)."""
    return max(1, len(text) // 4)


def system_text(conversation: Conversation) -> str:
    parts = []
    if conversation.system:
        parts.append(conversation.system.strip())
    if conversation.pinned:
        parts.append("Things to remember:\n" + "\n".join(f"- {fact}" for fact in conversation.pinned))
    if conversation.summary:
        parts.append("Summary of the earlier conversation:\n" + conversation.summary.strip())
    return "\n\n".join(parts)


def truncate(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = len(text) - limit
    return text[:limit] + f"\n[... {cut} more characters cut ...]"


def tool_stub(event: Event) -> str:
    """One-line stand-in for an older tool result the model has already seen."""
    if event.extra.get("stub"):
        return str(event.extra["stub"])
    tool = event.extra.get("tool", "tool")
    return f"[{tool}: {len(event.content)} characters, already seen]"


def render(event: Event, latest_tool_result: bool) -> dict:
    """One turn as a model message.

    Tool events are shown in a simple provisional form; the final format is decided together with
    the agent loop (TODO item 5).
    """
    if event.type == USER:
        return {"role": "user", "content": event.content}
    if event.type == ASSISTANT:
        return {"role": "assistant", "content": event.content}
    if event.type == TOOL_CALL:
        return {"role": "assistant", "content": f"[tool call] {event.content}"}
    content = truncate(event.content) if latest_tool_result else tool_stub(event)
    return {"role": "user", "content": f"[tool result] {content}"}


def cost(event: Event, latest_tool_result: bool = True) -> int:
    if event.type == TOOL_RESULT:
        text = truncate(event.content) if latest_tool_result else tool_stub(event)
        return estimate_tokens(text)
    return event.tokens or estimate_tokens(event.content)


def recent_turns(conversation: Conversation, budget: Optional[int]) -> list[Event]:
    """The newest turns that fit in budget tokens. The latest message is always included, and the
    window always starts with a user message, never in the middle of an exchange."""
    turns = conversation.turns
    if budget is None or not turns:
        return turns
    last_result = max((e.id for e in turns if e.type == TOOL_RESULT), default=None)
    picked: list[Event] = []
    used = 0
    for event in reversed(turns):
        c = cost(event, event.id == last_result)
        if picked and used + c > budget:
            break
        picked.append(event)
        used += c
    picked.reverse()
    while len(picked) > 1 and picked[0].type != USER:
        picked.pop(0)
    return picked


def build_prompt(conversation: Conversation, budget: Optional[int] = None) -> list[dict]:
    """Messages for the next call. With a budget (in tokens), older turns that do not fit are left
    out of the prompt (they stay in the log); compaction normally summarizes them first."""
    messages: list[dict] = []
    system = system_text(conversation)
    if system:
        messages.append({"role": "system", "content": system})
    available = None
    if budget is not None:
        available = max(0, budget - REPLY_RESERVE - (estimate_tokens(system) if system else 0))
    turns = recent_turns(conversation, available)
    last_result = max((e.id for e in turns if e.type == TOOL_RESULT), default=None)
    for event in turns:
        messages.append(render(event, event.id == last_result))
    return messages


def estimate_prompt_tokens(conversation: Conversation) -> int:
    """Approximate size of the next prompt, before the server has reported a real number."""
    system = system_text(conversation)
    turns = conversation.turns
    last_result = max((e.id for e in turns if e.type == TOOL_RESULT), default=None)
    return (estimate_tokens(system) if system else 0) + sum(cost(e, e.id == last_result) for e in turns)
