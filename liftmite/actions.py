"""Reads the model's next action when the server cannot force it into a JSON schema (Strata).

llama-server only lets the model write valid actions. Other servers do not, so the prompt shows the
format, and this checks the reply the way the schema would: a known tool, its required arguments, the
right types. What can be put right is put right; the rest becomes a short message for another try.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from .tools import Tool

RETRIES = 2
FORMAT = ('Reply with only one JSON object and no other text:\n'
          '{"thought": "one short sentence", "tool": "tool name", "args": {"argument": "value"}}\n'
          'To ask the user something: {"thought": "...", "tool": "ask_user", "args": {"question": "...", "options": ["...", "..."]}} (options may be left out)\n'
          'To reply to the user: {"thought": "...", "tool": "answer", "args": {}}')


SKIPPED = ""  # the reply when the user skips the question
MAX_OPTIONS = 4


def clean_options(values) -> list[str]:
    """The answers a model offered, without empty ones, repeats and "something else" (always possible)."""
    options: list[str] = []
    for value in values if isinstance(values, list) else []:
        text = " ".join(str(value).split()) if isinstance(value, (str, int, float)) else ""
        if (text and text.lower() not in [o.lower() for o in options]
                and not re.fullmatch(r"(something else|other|none of (these|the above))\W*", text, re.I)):
            options.append(text[:120])
    return options[:MAX_OPTIONS] if len(options) > 1 else []


def _objects(text: str):
    decoder = json.JSONDecoder(strict=False)  # strict=False: small models put real newlines in strings
    at = text.find("{")
    while at >= 0:
        try:
            value, end = decoder.raw_decode(text, at)
            yield value
            at = text.find("{", end)
        except json.JSONDecodeError:
            at = text.find("{", at + 1)


def _fix_type(value, spec: dict):
    kind = spec.get("type")
    if kind == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        if kind == "integer" and re.fullmatch(r"-?\d+", value.strip()):
            return int(value)
        if kind == "number" and re.fullmatch(r"-?\d+(\.\d+)?", value.strip()):
            return float(value)
        if kind == "boolean" and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
    return value


_WRONG = {"integer": lambda v: isinstance(v, bool) or not isinstance(v, int),
          "number": lambda v: isinstance(v, bool) or not isinstance(v, (int, float)),
          "string": lambda v: not isinstance(v, str), "boolean": lambda v: not isinstance(v, bool),
          "array": lambda v: not isinstance(v, list), "object": lambda v: not isinstance(v, dict)}


def read_action(text: str, tools: list[Tool], more_tools: bool,
                pickable: Optional[list[str]] = None) -> tuple[Optional[dict], str]:
    """(action, "") or (None, what is wrong with the reply)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    found = next((o for o in _objects(text) if isinstance(o, dict) and isinstance(o.get("tool"), str)), None)
    if found is None:
        return None, "it was not one JSON object with \"thought\", \"tool\" and \"args\""
    name = re.sub(r"\(.*\)$", "", found["tool"].strip(), flags=re.S)
    args = found.get("args", found.get("arguments"))
    if not isinstance(args, dict):  # arguments written next to "tool" instead of inside "args"
        args = {k: v for k, v in found.items() if k not in ("thought", "tool", "args", "arguments")}
    action = {"thought": str(found.get("thought") or ""), "tool": name, "args": args}
    if name == "answer":
        action["args"] = {}
        return action, ""
    if name == "more_tools" and more_tools:
        action["args"] = {}
        return action, ""
    if name == "ask_user":
        if not str(args.get("question") or "").strip():
            return None, "ask_user needs \"question\" in args"
        action["args"] = {"question": str(args["question"])}
        if isinstance(args.get("options"), list):
            action["args"]["options"] = args["options"]
        return action, ""
    pickable = pickable or []
    if name == "pick_tools" and pickable:
        names = args.get("names")
        names = [names] if isinstance(names, str) else names if isinstance(names, list) else []
        names = [n for n in names if n in pickable][:4]
        if not names:
            return None, "pick_tools needs \"names\" with tool names from the list"
        action["args"] = {"names": names}
        return action, ""
    if name in pickable:  # used a tool it only saw by name: show it with its arguments first
        return {"thought": action["thought"], "tool": "pick_tools", "args": {"names": [name]}}, ""
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        return None, f"there is no tool called \"{name}\"; use a name from the list"
    clean = {k: _fix_type(v, tool.params[k]) for k, v in args.items() if k in tool.params}
    clean = {k: v for k, v in clean.items() if v is not None or k in tool.required}
    missing = [k for k in tool.required if clean.get(k) is None]
    if missing:
        return None, f"{name} needs {', '.join(missing)} in args"
    for key, value in clean.items():
        spec = tool.params[key]
        wrong = _WRONG.get(spec.get("type")) if isinstance(spec.get("type"), str) else None
        if wrong and wrong(value):
            return None, f"{key} of {name} must be of type {spec['type']}"
        if isinstance(spec.get("enum"), list) and value not in spec["enum"]:
            return None, f"{key} of {name} must be one of: {', '.join(map(str, spec['enum'][:20]))}"
    action["args"] = clean
    return action, ""
