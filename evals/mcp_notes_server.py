"""A tiny MCP server for tests: notes kept in a JSON file. Standard library only.

    [mcp_servers.notes]
    command = "python3"
    args = ["/path/to/liftmite/evals/mcp_notes_server.py"]
    env = { NOTES_FILE = "/path/to/notes.json" }

Speaks MCP over stdin/stdout (one JSON-RPC message per line). Tools: list_notes, read_note,
add_note, delete_note, with the read-only and destructive hints set, so liftmite's risk cards
can be checked too.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

NOTES = Path(os.environ.get("NOTES_FILE", "notes.json")).expanduser()

TOOLS = [
    {"name": "list_notes", "description": "List the titles of all saved notes, newest first.",
     "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}},
    {"name": "read_note", "description": "Read one note by its title.",
     "inputSchema": {"type": "object", "properties": {"title": {"type": "string", "description": "Title of the note"}},
                     "required": ["title"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "add_note", "description": "Save a new note, or replace the note with the same title.",
     "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}, "text": {"type": "string"}},
                     "required": ["title", "text"]},
     "annotations": {"readOnlyHint": False, "destructiveHint": False}},
    {"name": "delete_note", "description": "Delete a note by its title.",
     "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
     "annotations": {"readOnlyHint": False, "destructiveHint": True}},
]


def load() -> list[dict]:
    try:
        return json.loads(NOTES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save(notes: list[dict]) -> None:
    NOTES.parent.mkdir(parents=True, exist_ok=True)
    NOTES.write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")


def text(value: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": value}], "isError": error}


def call(name: str, args: dict) -> dict:
    notes = load()
    if name == "list_notes":
        if not notes:
            return text("No notes yet.")
        ordered = sorted(notes, key=lambda n: n["saved"], reverse=True)
        return text("\n".join(f"- {n['title']} (saved {n['saved']})" for n in ordered))
    title = str(args.get("title", "")).strip()
    match = next((n for n in notes if n["title"].lower() == title.lower()), None)
    if name == "read_note":
        return text(f"{match['title']}\n\n{match['text']}") if match else text(f"No note called '{title}'.", True)
    if name == "add_note":
        notes = [n for n in notes if n is not match]
        notes.append({"title": title, "text": str(args.get("text", "")), "saved": datetime.now().strftime("%Y-%m-%d %H:%M")})
        save(notes)
        return text(f"Saved the note '{title}'.")
    if name == "delete_note":
        if not match:
            return text(f"No note called '{title}'.", True)
        save([n for n in notes if n is not match])
        return text(f"Deleted the note '{title}'.")
    return text(f"Unknown tool {name}.", True)


def handle(message: dict):
    method, mid = message.get("method"), message.get("id")
    if mid is None:
        return None  # a notification
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "notes", "title": "Notes (test server)", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params") or {}
        result = call(params.get("name", ""), params.get("arguments") or {})
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = handle(json.loads(line))
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
