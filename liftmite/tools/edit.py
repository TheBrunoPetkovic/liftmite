"""Changing part of a text file, and the safety around it: a preview, a backup and /undo.

The model gives the text to replace instead of rewriting the whole file. The text must be found
exactly once, so a wrong guess changes nothing. Small differences models make while copying (line
numbers from read_file, curly quotes, indentation) are tolerated.
"""

from __future__ import annotations

import difflib
import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import CONFIG_DIR
from .base import READ_ONLY, WRITES, ToolResult, Workspace, tool

BACKUPS_DIR = CONFIG_DIR / "backups"
KEEP_BACKUPS = 200
MAX_BYTES = 5_000_000
PREVIEW_LINES = 14
PREVIEW_CHARS = 110

# Characters models swap for each other; one for one, so positions stay the same.
_FOLD = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " "})


# ---------------------------------------------------------------- reading, saving, undo


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(file: Path) -> tuple[str, bool]:
    """(text with \\n line ends, whether the file uses \\r\\n). Refuses what could not be saved back exactly."""
    if file.stat().st_size > MAX_BYTES:
        raise ValueError("the file is too large to edit")
    data = file.read_bytes()
    if b"\0" in data[:4096]:
        raise ValueError("it looks like a binary file, not text")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("it is not saved as UTF-8 text") from None
    windows = "\r\n" in text and text.count("\r\n") == text.count("\n")
    return (text.replace("\r\n", "\n") if windows else text), windows


def replace_content(ws: Workspace, file: Path, text: str, windows: bool = False) -> None:
    """Save new content for an existing file, after keeping a copy of the old one."""
    old = file.read_bytes()
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    backup = BACKUPS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}-{file.name[:80]}"
    backup.touch(mode=0o600)
    backup.write_bytes(old)
    data = (text.replace("\n", "\r\n") if windows else text).encode("utf-8")
    file.write_bytes(data)  # in place, so Finder tags and permissions stay
    ws.changes.append((file, backup, digest(data)))
    for extra in sorted(BACKUPS_DIR.iterdir())[:-KEEP_BACKUPS]:
        extra.unlink(missing_ok=True)


def undo(ws: Workspace) -> str:
    """Bring back the content from before the last change of this session. Returns what happened."""
    if not ws.changes:
        return "There is no change to an existing file to take back in this session."
    file, backup, after = ws.changes[-1]
    name = ws.relative(file)
    try:
        if not file.exists() or digest(file.read_bytes()) != after:
            return f"{name} has changed since liftmite edited it, so it was left as it is. The earlier version is in {backup}."
        file.write_bytes(backup.read_bytes())
    except OSError as error:
        return f"Could not restore {name}: {error}. The earlier version is in {backup}."
    ws.changes.pop()
    return f"Restored {name} to how it was before the last change."


# ---------------------------------------------------------------- finding the text


def _spans(text: str, old: str) -> list[tuple[int, int]]:
    spans, at = [], text.find(old)
    while old and at >= 0:
        spans.append((at, at + len(old)))
        at = text.find(old, at + len(old))
    return spans


def _without_numbers(text: str) -> str:
    """Text copied from read_file, without its line numbers; unchanged when not every line has one."""
    lines = text.split("\n")
    found = [re.match(r"\s*\d+  (.*)$|\s*\d+$", line) for line in lines if line.strip()]
    if not found or not all(found):
        return text
    return "\n".join(re.sub(r"^\s*\d+(  |$)", "", line) for line in lines)


def _by_lines(text: str, old: str) -> list[tuple[int, int]]:
    """Whole lines that match when the spaces at both ends of each line are ignored."""
    wanted = [line.strip() for line in old.strip("\n").split("\n")]
    if not any(wanted):
        return []
    lines = text.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    bare = [line.strip() for line in lines]
    found, i = [], 0
    while i <= len(lines) - len(wanted):
        if bare[i:i + len(wanted)] == wanted:
            found.append((starts[i], starts[i + len(wanted)] - 1))
            i += len(wanted)
        else:
            i += 1
    return found


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


def locate(text: str, old: str, new: str) -> tuple[list[tuple[int, int]], str]:
    """Where old is, and new adjusted the same way old had to be."""
    spans = _spans(text, old)
    if spans:
        return spans, new
    folded = text.translate(_FOLD)
    plain_old, plain_new = _without_numbers(old), new
    if plain_old != old:
        plain_new = _without_numbers(new)
    for o, n in [(plain_old, plain_new), (plain_old.strip("\n"), plain_new.strip("\n"))]:
        spans = _spans(folded, o.translate(_FOLD))
        if spans:
            return spans, n
    spans = _by_lines(folded, plain_old.translate(_FOLD))
    if spans:
        first = next(line for line in plain_old.strip("\n").split("\n") if line.strip())
        there = next(line for line in text[slice(*spans[0])].split("\n") if line.strip())
        n = plain_new.strip("\n")
        if _indent(there).endswith(_indent(first)):
            extra = _indent(there)[:len(_indent(there)) - len(_indent(first))]
            n = "\n".join(extra + line if line.strip() else line for line in n.split("\n"))
        return spans, n
    return [], new


def _line_of(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def _closest(text: str, old: str) -> str:
    wanted = next((line.strip() for line in _without_numbers(old).split("\n") if line.strip()), "")
    lines = text.split("\n")[:5000]
    best = difflib.get_close_matches(wanted, [line.strip() for line in lines], n=1, cutoff=0.5)
    if not best:
        return ""
    number = next(i for i, line in enumerate(lines, 1) if line.strip() == best[0])
    return f' The closest line is line {number}: "{best[0][:200]}".'


# ---------------------------------------------------------------- planning an edit


@dataclass
class Edit:
    error: str = ""
    summary: str = ""
    file: Path = None  # type: ignore[assignment]
    before: str = ""
    after: str = ""
    windows: bool = False
    places: list[int] = field(default_factory=list)  # line numbers in the new text


def plan(ws: Workspace, path: str, old_text: str, new_text: str, replace_all: bool = False) -> Edit:
    """Work out the edit without changing anything."""
    from .files import _not_found

    try:
        file = ws.resolve(path)
    except ValueError as error:
        return Edit(f"Error: {error}.", "outside the working folder")
    if file.is_dir():
        return Edit(f"Error: {path} is a folder.", "is a folder")
    if not file.exists():
        return Edit(_not_found(ws, path) + " To create a new file, use write_file.", "not found")
    try:
        text, windows = load(file)
    except (OSError, ValueError) as error:
        return Edit(f"Error: cannot edit {path}: {error}.", "cannot edit")
    old, new = old_text.replace("\r\n", "\n"), new_text.replace("\r\n", "\n")
    if not old:
        if not new:
            return Edit("Error: old_text and new_text are both empty, so there is nothing to change.", "nothing to change")
        gap = "" if not text or text.endswith("\n") else "\n"
        end = "\n" if text.endswith("\n") and not new.endswith("\n") else ""
        after = text + gap + new + end
        return Edit(file=file, before=text, after=after, windows=windows, places=[_line_of(after, len(text + gap))])
    spans, new = locate(text, old, new)
    if not spans:
        return Edit(f"Error: old_text was not found in {path}, so nothing was changed.{_closest(text, old)} "
                    "Copy the text exactly as it is in the file; use read_file if you have not seen it.", "text not found")
    if len(spans) > 1 and not replace_all:
        numbers = ", ".join(str(_line_of(text, start)) for start, _ in spans[:8])
        return Edit(f"Error: old_text appears {len(spans)} times in {path} (lines {numbers}), so nothing was changed. "
                    "Include more of the text around the one you mean, or set replace_all to true to change all of them.",
                    f"found {len(spans)} times")
    if not new:  # removing whole lines also removes their line break
        spans = [(a, b + 1 if (a == 0 or text[a - 1] == "\n") and text[b:b + 1] == "\n" and text[b - 1] != "\n" else b)
                 for a, b in spans]
    out, at, places = [], 0, []
    for start, end in spans:
        out += [text[at:start], new]
        at = end
    after = "".join(out) + text[at:]
    line, at, shift = 1, 0, 0
    for start, end in spans:
        line += after.count("\n", at, start + shift)
        at = start + shift
        places.append(line)
        shift += len(new) - (end - start)
    if after == text:
        return Edit("Error: old_text and new_text are the same, so nothing was changed.", "nothing to change")
    return Edit(file=file, before=text, after=after, windows=windows, places=places)


# ---------------------------------------------------------------- showing a change


def preview(before: str, after: str) -> str:
    """The changed lines, "- old" and "+ new", for the card that asks for permission."""
    a, b = before.splitlines(), after.splitlines()
    # Skip the equal start and end first; comparing only the middle keeps large files quick.
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    a, b = a[head:len(a) - tail], b[head:len(b) - tail]
    if len(a) * len(b) > 4_000_000:
        changes = [("replace", 0, len(a), 0, len(b))]
    else:
        changes = [c for c in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if c[0] != "equal"]
    lines = []
    for _, a1, a2, b1, b2 in changes:
        lines += [f"- {line}" for line in a[a1:a2]] + [f"+ {line}" for line in b[b1:b2]]
    if not lines:
        return "Only the line ends change."
    # A long run of removed lines must not push all the new ones out of the preview.
    if len(lines) > PREVIEW_LINES:
        removed = [line for line in lines if line.startswith("- ")]
        added = [line for line in lines if line.startswith("+ ")]
        half = PREVIEW_LINES // 2
        keep_removed = max(half, PREVIEW_LINES - len(added))
        keep_added = max(half, PREVIEW_LINES - len(removed))
        hidden = max(0, len(removed) - keep_removed) + max(0, len(added) - keep_added)
        lines = removed[:keep_removed] + added[:keep_added] + [f"… {hidden} more changed lines"]
    return "\n".join(line if len(line) <= PREVIEW_CHARS else line[:PREVIEW_CHARS - 1] + "…" for line in lines)


def _around(text: str, places: list[int], new_lines: int) -> str:
    """The changed places with two lines around them, numbered like in read_file."""
    lines = text.splitlines()
    parts = []
    for place in places[:3]:
        first, last = max(1, place - 2), min(len(lines), place + min(new_lines, 30) + 1)
        parts.append("\n".join(f"{i:>4}  {lines[i - 1][:500]}" for i in range(first, last + 1)))
    if len(places) > 3:
        parts.append(f"[... and {len(places) - 3} more places]")
    return "\n   ...\n".join(parts)


def _describe_edit(ws: Workspace, path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    edit = plan(ws, path, old_text, new_text, replace_all)
    if edit.error:
        return edit.error
    where = f"line {edit.places[0]}" if len(edit.places) == 1 else f"{len(edit.places)} places"
    return f"Changes {ws.relative(edit.file)}, {where}. /undo takes it back.\n{preview(edit.before, edit.after)}"


def _edit_risk(ws: Workspace, path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """An edit that cannot be made changes nothing, so there is nothing to ask about."""
    return READ_ONLY if plan(ws, path, old_text, new_text, replace_all).error else WRITES


@tool(risk=WRITES, group="files", describe_risk=_describe_edit, risk_for=_edit_risk)
def edit_file(ws: Workspace, path: str, old_text: str, new_text: str, replace_all: bool = False) -> ToolResult:
    """Change part of a text file: old_text (copied exactly from the file, as short as possible but unique) becomes new_text. The rest stays as it is. With an empty old_text, new_text is added at the end of the file."""
    edit = plan(ws, path, old_text, new_text, replace_all)
    if edit.error:
        return ToolResult(False, edit.error, edit.summary)
    try:
        replace_content(ws, edit.file, edit.after, edit.windows)
    except OSError as error:
        return ToolResult(False, f"Error: cannot write {path}: {error}.", "cannot write")
    count = len(edit.places)
    where = f"line {edit.places[0]}" if count == 1 else f"{count} places"
    shown = _around(edit.after, edit.places, len(new_text.splitlines()))
    return ToolResult(True, f"Changed {ws.relative(edit.file)} ({where}). It now reads:\n{shown}", f"changed {where}")
