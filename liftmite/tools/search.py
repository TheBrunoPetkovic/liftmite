"""Tools that look around the working folder: the safe, bounded versions of find, grep, wc, du
and tree. Every result is capped, so one call can never flood the model's context."""

from __future__ import annotations

import fnmatch
import time
from datetime import datetime

from .base import READ_ONLY, ToolResult, Workspace, tool
from .files import _not_found, _read_text

MAX_RESULTS = 50
MAX_LINE = 200
MAX_FILE_BYTES = 1_000_000
MAX_SCAN_FILES = 3000
TIME_LIMIT = 8.0  # seconds a search may take


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _folder(ws: Workspace, path: str):
    try:
        folder = ws.resolve(path)
    except ValueError as error:
        return None, ToolResult(False, f"Error: {error}.", "outside the working folder")
    if not folder.exists():
        return None, ToolResult(False, _not_found(ws, path), "not found")
    return folder, None


@tool(risk=READ_ONLY, group="search", main_arg="pattern", limits={"pattern": {"maxLength": 100}})
def find_files(ws: Workspace, pattern: str, path: str = ".") -> ToolResult:
    """Find files and folders whose name matches a pattern like *.pdf or *report*, in a folder and its subfolders."""
    folder, error = _folder(ws, path)
    if error:
        return error
    if not any(ch in pattern for ch in "*?["):
        pattern = f"*{pattern}*"
    started, found, more = time.monotonic(), [], 0
    for item, is_dir in ws.walk(folder):
        if fnmatch.fnmatch(item.name.lower(), pattern.lower()):
            if len(found) < MAX_RESULTS:
                found.append(ws.relative(item) + ("/" if is_dir else ""))
            else:
                more += 1
        if time.monotonic() - started > TIME_LIMIT:
            break
    if not found:
        return ToolResult(True, f"No files or folders matching {pattern} in {ws.relative(folder)}.", "no matches")
    text = f"Matches for {pattern} in {ws.relative(folder)}:\n" + "\n".join(found)
    if more:
        text += f"\n... and {more} more. Narrow the pattern or the folder to see them."
    total = len(found) + more
    return ToolResult(True, text, f"{total} match{'es' if total != 1 else ''}")


@tool(risk=READ_ONLY, group="search", main_arg="query", limits={"query": {"maxLength": 200}})
def search_text(ws: Workspace, query: str, path: str = ".") -> ToolResult:
    """Search for text inside the files of a folder (or one file), ignoring case. Returns matching lines with their file and line number."""
    target, error = _folder(ws, path)
    if error:
        return error
    files = [target] if target.is_file() else [p for p, is_dir in ws.walk(target) if not is_dir]
    needle = query.lower()
    started, matches, more, scanned, skipped = time.monotonic(), [], 0, 0, 0
    for file in files[:MAX_SCAN_FILES]:
        if time.monotonic() - started > TIME_LIMIT:
            break
        try:
            if file.stat().st_size > MAX_FILE_BYTES:
                skipped += 1
                continue
            text = _read_text(file)
        except (OSError, ValueError):
            continue
        scanned += 1
        for number, line in enumerate(text.splitlines(), 1):
            if needle in line.lower():
                if len(matches) < MAX_RESULTS:
                    line = line.strip()
                    if len(line) > MAX_LINE:
                        line = line[:MAX_LINE] + " [...]"
                    matches.append(f"{ws.relative(file)}:{number}: {line}")
                else:
                    more += 1
    if not matches:
        note = f" ({skipped} large files skipped)" if skipped else ""
        return ToolResult(True, f'No lines containing "{query}" in {scanned} text files under {ws.relative(target)}{note}.',
                          "no matches")
    text = f'Lines containing "{query}":\n' + "\n".join(matches)
    if more:
        text += f"\n... and {more} more matches. Search a smaller folder or a more exact phrase."
    total = len(matches) + more
    return ToolResult(True, text, f"{total} matching line{'s' if total != 1 else ''}")


@tool(risk=READ_ONLY, group="search")
def file_info(ws: Workspace, path: str) -> ToolResult:
    """Size, type and last change of a file or folder; for text files also the number of lines and words."""
    target, error = _folder(ws, path)
    if error:
        return error
    stat = target.stat()
    changed = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
    rel = ws.relative(target)
    if target.is_dir():
        count = sum(1 for _ in target.iterdir())
        return ToolResult(True, f"{rel}/ is a folder with {count} entries, last changed {changed}.", f"folder, {count} entries")
    info = [f"{rel} is a file of {_size(stat.st_size)}, last changed {changed}."]
    summary = _size(stat.st_size)
    if stat.st_size <= MAX_FILE_BYTES * 5:
        try:
            text = _read_text(target)
            lines, words = len(text.splitlines()), len(text.split())
            info.append(f"It is a text file with {lines} lines, {words} words and {len(text)} characters.")
            summary += f", {lines} lines"
        except (OSError, ValueError):
            info.append("It is not a text file.")
    return ToolResult(True, " ".join(info), summary)


@tool(risk=READ_ONLY, group="search")
def folder_size(ws: Workspace, path: str = ".") -> ToolResult:
    """Total size of a folder and its 10 largest files and subfolders."""
    folder, error = _folder(ws, path)
    if error:
        return error
    if folder.is_file():
        return ToolResult(True, f"{ws.relative(folder)} is a file of {_size(folder.stat().st_size)}.", _size(folder.stat().st_size))
    sizes: dict = {}
    total, started, partial = 0, time.monotonic(), False
    for item, is_dir in ws.walk(folder, max_depth=12, max_entries=200000):
        if time.monotonic() - started > TIME_LIMIT:
            partial = True
            break
        if is_dir:
            continue
        try:
            n = item.stat().st_size
        except OSError:
            continue
        total += n
        top = folder / item.relative_to(folder).parts[0]
        sizes[top] = sizes.get(top, 0) + n
    biggest = sorted(sizes.items(), key=lambda kv: kv[1], reverse=True)[:10]
    lines = [f"{ws.relative(p)}{'/' if p.is_dir() else ''}  {_size(n)}" for p, n in biggest]
    note = " (stopped early, the real size is larger)" if partial else ""
    return ToolResult(True, f"{ws.relative(folder)}/ uses {_size(total)}{note}. Largest:\n" + "\n".join(lines),
                      _size(total))


@tool(risk=READ_ONLY, group="search", limits={"depth": {"minimum": 1, "maximum": 4}})
def folder_tree(ws: Workspace, path: str = ".", depth: int = 2) -> ToolResult:
    """Show the folders and files under a folder as an indented tree, a few levels deep."""
    folder, error = _folder(ws, path)
    if error:
        return error
    lines: list[str] = []
    counter = {"more": 0}

    def visit(current, level: int) -> None:
        try:
            entries = sorted((p for p in current.iterdir() if not p.name.startswith(".")),
                             key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for p in entries:
            if len(lines) >= 100:
                counter["more"] += 1
                continue
            is_dir = p.is_dir() and not p.name.endswith(".app")
            lines.append("  " * level + p.name + ("/" if p.is_dir() else ""))
            if is_dir and level + 1 < depth and p.name not in ws.SKIP_DIRS:
                visit(p, level + 1)

    visit(folder, 0)
    more = counter["more"]
    if not lines:
        return ToolResult(True, f"{ws.relative(folder)} is empty.", "empty")
    text = f"{ws.relative(folder)}/\n" + "\n".join("  " + l for l in lines)
    if more:
        text += f"\n  ... and {more} more. Look into a subfolder to see them."
    return ToolResult(True, text, f"{len(lines) + more} entries")
