"""Tools for files in the working folder."""

from __future__ import annotations

from .base import READ_ONLY, RESULT_CHARS, WRITES, ToolResult, Workspace, tool
from .edit import digest, load, preview, replace_content

MAX_ENTRIES = 200
MAX_LINES = 200
MAX_LINE_CHARS = 500


def _not_found(ws: Workspace, path: str) -> str:
    """Error for a missing path, with the exact paths to use if the name exists elsewhere."""
    matches = ws.find(path)
    msg = f"Error: {path} does not exist in the working folder."
    if matches:
        msg += " Found it here: " + ", ".join(matches) + ". Use that exact path."
    return msg


def _read_text(path) -> str:
    data = path.read_bytes()
    if b"\0" in data[:4096]:
        raise ValueError("it looks like a binary file, not text")
    return data.decode("utf-8", errors="replace")


@tool(risk=READ_ONLY, group="files")
def list_files(ws: Workspace, path: str = ".") -> ToolResult:
    """List the files and folders in a folder of the working folder."""
    try:
        folder = ws.resolve(path)
    except ValueError as error:
        return ToolResult(False, f"Error: {error}.", "outside the working folder")
    if not folder.exists():
        return ToolResult(False, _not_found(ws, path), "not found")
    if not folder.is_dir():
        return ToolResult(False, f"Error: {path} is a file, not a folder. Use read_file.", "not a folder")
    entries = sorted((p for p in folder.iterdir() if not p.name.startswith(".")),
                     key=lambda p: (not p.is_dir(), p.name.lower()))
    # Each entry is shown as a path relative to the working folder, ready to use in the next action.
    prefix = "" if ws.relative(folder) == "." else ws.relative(folder).rstrip("/") + "/"
    lines = []
    for p in entries[:MAX_ENTRIES]:
        if p.is_dir():
            lines.append(f"{prefix}{p.name}/")
        else:
            lines.append(f"{prefix}{p.name}  ({p.stat().st_size} bytes)")
    more = len(entries) - MAX_ENTRIES
    if more > 0:
        lines.append(f"... and {more} more")
    if not lines:
        return ToolResult(True, f"{ws.relative(folder)} is empty.", "empty folder")
    names = ", ".join(p.name + ("/" if p.is_dir() else "") for p in entries[:4])
    summary = f"{len(entries)} entr{'y' if len(entries) == 1 else 'ies'}: {names}{', …' if len(entries) > 4 else ''}"
    return ToolResult(True, f"Contents of {ws.relative(folder)} (paths you can use as they are):\n" + "\n".join(lines), summary)


@tool(risk=READ_ONLY, group="files", limits={"start_line": {"minimum": 1}})
def read_file(ws: Workspace, path: str, start_line: int = 1) -> ToolResult:
    """Read a text file. Returns up to 200 lines with line numbers, starting at start_line."""
    try:
        file = ws.resolve(path)
    except ValueError as error:
        return ToolResult(False, f"Error: {error}.", "outside the working folder")
    if not file.exists():
        msg = _not_found(ws, path)
        if "Found it here" not in msg and file.parent.exists():
            siblings = sorted(p.name for p in file.parent.iterdir() if p.is_file() and not p.name.startswith("."))
            if siblings:
                msg += f" Files in {ws.relative(file.parent)}: {', '.join(siblings[:10])}."
        return ToolResult(False, msg, "not found")
    if file.is_dir():
        return ToolResult(False, f"Error: {path} is a folder. Use list_files.", "is a folder")
    try:
        text = _read_text(file)
    except (OSError, ValueError) as error:
        return ToolResult(False, f"Error: cannot read {path}: {error}.", "cannot read")
    lines = text.splitlines()
    total = len(lines)
    start = max(1, start_line)
    if total and start > total:
        return ToolResult(False, f"Error: {ws.relative(file)} has only {total} lines, so there is no line {start}. "
                          "You have reached the end of the file.", "past the end")
    chunk = lines[start - 1: start - 1 + MAX_LINES]
    numbered = []
    for i, line in enumerate(chunk, start):
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " [...]"
        numbered.append(f"{i:>4}  {line}")
    end = start + len(chunk) - 1
    if total == 0:
        return ToolResult(True, f"{ws.relative(file)} is empty (0 lines).", "empty file")
    header = f"{ws.relative(file)} has {total} line{'s' if total != 1 else ''}."
    if start > 1 or end < total:
        header += f" Showing lines {start}-{end}."
    footer = f"\n[... {total - end} more lines; read again with start_line={end + 1}]" if end < total else ""
    output = header + "\n" + "\n".join(numbered) + footer
    if start == 1 and end == total and len(output) <= RESULT_CHARS and all(len(l) <= MAX_LINE_CHARS for l in lines):
        ws.showed_whole(file, digest(file.read_bytes()))
    return ToolResult(True, output, f"{total} line{'s' if total != 1 else ''}")


def _describe_write(ws: Workspace, path: str, content: str) -> str:
    try:
        file = ws.resolve(path)
    except ValueError:
        return f"Writes outside the working folder ({path}); this will be refused."
    lines = len(content.splitlines())
    if file.exists():
        try:
            old, _ = load(file)
        except (OSError, ValueError):
            return f"Replaces {ws.relative(file)} with {lines} new lines."
        return (f"Replaces {ws.relative(file)} ({len(old.splitlines())} lines) with {lines} new lines. "
                f"/undo takes it back.\n{preview(old, content)}")
    return f"Creates a new file {ws.relative(file)} with {lines} lines."


def _may_replace(ws: Workspace, file) -> bool:
    """An existing file may be replaced only while the model sees all of it; otherwise text gets lost."""
    try:
        data = file.read_bytes()
    except OSError:
        return False
    return not data.strip() or ws.whole.get(file) == digest(data)


def _write_risk(ws: Workspace, path: str, content: str) -> str:
    file = ws.resolve(path)
    return READ_ONLY if file.is_file() and not _may_replace(ws, file) else WRITES  # refused: nothing to ask


@tool(risk=WRITES, group="files", describe_risk=_describe_write, risk_for=_write_risk)
def write_file(ws: Workspace, path: str, content: str) -> ToolResult:
    """Write a new text file. Use edit_file to change or add to a file that already exists."""
    try:
        file = ws.resolve(path)
    except ValueError as error:
        return ToolResult(False, f"Error: {error}.", "outside the working folder")
    if file.is_dir():
        return ToolResult(False, f"Error: {path} is a folder.", "is a folder")
    exists = file.is_file()
    if exists and not _may_replace(ws, file):
        name = ws.relative(file)
        shown = read_file(ws, path)
        message = (f"Error: {name} already exists, so nothing was written. Use edit_file to change part of it. "
                   f"If all of it should be replaced, call write_file again. It contains:\n{shown.output}")
        if file in ws._showing and len(message) <= RESULT_CHARS:
            return ToolResult(False, message, "already exists")
        ws._showing.pop(file, None)
        return ToolResult(False, f"Error: {name} already exists and is too long to rewrite safely, so nothing was "
                          "written. Use edit_file to change part of it, or write to a new file name.", "already exists")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        if exists:
            replace_content(ws, file, content)
        else:
            file.write_text(content, encoding="utf-8")
    except OSError as error:
        return ToolResult(False, f"Error: cannot write {path}: {error}.", "cannot write")
    lines = len(content.splitlines())
    return ToolResult(True, f"Wrote {lines} line{'s' if lines != 1 else ''} to {ws.relative(file)}.",
                      f"wrote {lines} line{'s' if lines != 1 else ''}")
