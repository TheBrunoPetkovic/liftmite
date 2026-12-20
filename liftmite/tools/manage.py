"""Tools that change files: the safe versions of mkdir, mv, cp and rm. Each one asks first (risk
card) and describes the consequence in one line. Deleting moves things to the Trash."""

from __future__ import annotations

import shutil
from pathlib import Path

from .base import DESTRUCTIVE, WRITES, ToolResult, Workspace, tool
from .files import _not_found


def _paths(ws: Workspace, *paths: str):
    try:
        return [ws.resolve(p) for p in paths], None
    except ValueError as error:
        return None, ToolResult(False, f"Error: {error}.", "outside the working folder")


def _describe_two(verb: str):
    def describe(ws: Workspace, source: str, destination: str) -> str:
        try:
            src, dst = ws.resolve(source), ws.resolve(destination)
        except ValueError:
            return "One of the paths is outside the working folder; this will be refused."
        if dst.is_dir():
            dst = dst / src.name
        note = " An existing file there will be replaced." if dst.exists() else ""
        return f"{verb} {ws.relative(src)} to {ws.relative(dst)}.{note}"
    return describe


@tool(risk=WRITES, group="manage", describe_risk=lambda ws, path: f"Creates the folder {path}.")
def make_folder(ws: Workspace, path: str) -> ToolResult:
    """Create a folder (and any missing parent folders)."""
    paths, error = _paths(ws, path)
    if error:
        return error
    folder = paths[0]
    if folder.exists():
        return ToolResult(True, f"{ws.relative(folder)} already exists.", "already exists")
    folder.mkdir(parents=True)
    return ToolResult(True, f"Created the folder {ws.relative(folder)}/.", "created")


@tool(risk=WRITES, group="manage", describe_risk=_describe_two("Moves"), main_arg="source")
def move_file(ws: Workspace, source: str, destination: str) -> ToolResult:
    """Move or rename a file or folder. If the destination is a folder, it goes inside it."""
    paths, error = _paths(ws, source, destination)
    if error:
        return error
    src, dst = paths
    if not src.exists():
        return ToolResult(False, _not_found(ws, source), "not found")
    if dst.is_dir():
        dst = dst / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return ToolResult(True, f"Moved {source} to {ws.relative(dst)}.", f"moved to {ws.relative(dst)}")


@tool(risk=WRITES, group="manage", describe_risk=_describe_two("Copies"), main_arg="source")
def copy_file(ws: Workspace, source: str, destination: str) -> ToolResult:
    """Copy a file or folder. If the destination is a folder, the copy goes inside it."""
    paths, error = _paths(ws, source, destination)
    if error:
        return error
    src, dst = paths
    if not src.exists():
        return ToolResult(False, _not_found(ws, source), "not found")
    if dst.is_dir():
        dst = dst / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
    return ToolResult(True, f"Copied {source} to {ws.relative(dst)}.", f"copied to {ws.relative(dst)}")


def _trash_folder() -> Path | None:
    trash = Path.home() / ".Trash"  # macOS
    return trash if trash.is_dir() else None


def _describe_delete(ws: Workspace, path: str) -> str:
    try:
        target = ws.resolve(path)
    except ValueError:
        return "The path is outside the working folder; this will be refused."
    what = "folder and everything in it" if target.is_dir() else "file"
    if _trash_folder():
        return f"Moves the {what} {ws.relative(target)} to the Trash. You can get it back from there."
    return f"Deletes the {what} {ws.relative(target)} permanently. It cannot be undone."


@tool(risk=DESTRUCTIVE, group="manage", describe_risk=_describe_delete)
def delete_file(ws: Workspace, path: str) -> ToolResult:
    """Delete a file or folder (it is moved to the Trash when possible)."""
    paths, error = _paths(ws, path)
    if error:
        return error
    target = paths[0]
    if not target.exists():
        return ToolResult(False, _not_found(ws, path), "not found")
    if target == ws.root.resolve():
        return ToolResult(False, "Error: the working folder itself cannot be deleted.", "refused")
    trash = _trash_folder()
    if trash:
        dest = trash / target.name
        n = 2
        while dest.exists():
            dest = trash / f"{target.stem} {n}{target.suffix}"
            n += 1
        shutil.move(str(target), str(dest))
        return ToolResult(True, f"Moved {ws.relative(target)} to the Trash.", "moved to the Trash")
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    return ToolResult(True, f"Deleted {ws.relative(target)}.", "deleted")
