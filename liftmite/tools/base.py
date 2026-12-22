"""What a tool is, and the registry that collects them.

A tool is a plain Python function with a docstring and type hints:

    @tool(risk=READ_ONLY)
    def read_file(path: str, start_line: int = 1) -> ToolResult:
        \"\"\"Read a text file and return it with numbered lines.\"\"\"

From the name, docstring and arguments the harness builds the JSON schema the model must follow,
so the model cannot call a tool that does not exist or pass arguments of the wrong type.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, get_type_hints

# Risk levels decide when the user is asked to confirm (see Permissions in agent.py).
READ_ONLY = "read-only"
WRITES = "writes"
DESTRUCTIVE = "destructive"
RUNS_CODE = "runs code"


@dataclass
class ToolResult:
    ok: bool
    output: str                 # what the model sees as the latest result
    summary: str                # one line for the action log and the UI ("7 lines", "3 entries")


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., ToolResult]
    risk: str
    group: str
    params: dict = field(default_factory=dict)        # JSON schema properties
    required: list = field(default_factory=list)
    describe_risk: Optional[Callable[..., str]] = None  # one line about the consequence, for the risk card
    main_arg: Optional[str] = None                     # argument shown next to the tool name in the UI
    risk_for: Optional[Callable[..., str]] = None       # risk that depends on the arguments (e.g. click a link vs a button)
    display: Optional[Callable[..., str]] = None        # how the call is shown in the UI, from its arguments

    def risk_of(self, ws: "Workspace", args: dict) -> str:
        if self.risk_for:
            try:
                return self.risk_for(ws, **args)
            except Exception:
                pass
        return self.risk

    def shown(self, args: dict) -> str:
        if self.display:
            try:
                return self.display(**args)
            except Exception:
                pass
        return str(args.get(self.main_arg, "")) if self.main_arg else ""

    def args_schema(self) -> dict:
        return {"type": "object", "properties": self.params, "required": self.required,
                "additionalProperties": False}

    def signature(self) -> str:
        parts = []
        for name, spec in self.params.items():
            parts.append(name if name in self.required else f"{name}?")
        return f"{self.name}({', '.join(parts)})"


RESULT_CHARS = 4000  # how much of the latest result the model sees


@dataclass
class Workspace:
    """The folder the agent may work in: where liftmite was started. Also carries a way for a tool
    to ask the user something (the login tool uses it)."""
    root: Path
    ask: Optional[Callable[..., Optional[str]]] = None  # (question, options) → reply
    changes: list = field(default_factory=list)   # (file, backup, hash after): what /undo can take back
    whole: dict = field(default_factory=dict)     # file → hash: files the model sees in full right now
    _showing: dict = field(default_factory=dict)  # the same for the action that is running

    def showed_whole(self, file: Path, content_hash: str) -> None:
        self._showing[file] = content_hash

    def next_result(self) -> None:
        """Called after each action: the model only sees the latest result in full."""
        self.whole, self._showing = self._showing, {}

    def resolve(self, path: str) -> Path:
        """Turn a relative path into an absolute one inside the workspace, or raise ValueError."""
        candidate = (self.root / (path or ".")).expanduser()
        resolved = candidate.resolve()
        root = self.root.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"{path} is outside the working folder")
        return resolved

    def find(self, name: str, max_depth: int = 3, limit: int = 5) -> list[str]:
        """Paths (relative to the working folder) whose last part matches name, case-insensitive.
        Used to turn "FER does not exist" into "did you mean Desktop/FER?"."""
        import os

        target = Path(name).name.lower().rstrip("/")
        if not target:
            return []
        root = self.root.resolve()
        found, visited = [], 0
        for current, dirs, files in os.walk(root):
            depth = len(Path(current).relative_to(root).parts)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.endswith(".app")
                             and d not in ("node_modules", "Library", "__pycache__"))
            if depth >= max_depth:
                dirs[:] = []
            for entry in dirs + files:
                visited += 1
                if entry.lower() == target:
                    rel = str((Path(current) / entry).relative_to(root))
                    found.append(rel + ("/" if entry in dirs else ""))
                    if len(found) >= limit:
                        return found
            if visited > 20000:
                break
        return found

    SKIP_DIRS = {"node_modules", "Library", "__pycache__", ".git", "venv", ".venv"}

    def walk(self, folder: Path, max_depth: int = 6, max_entries: int = 50000):
        """Yield (path, is_dir) under folder, breadth-limited: hidden entries, app bundles and
        heavy folders are skipped, and the walk stops after max_entries entries."""
        import os

        folder = folder.resolve()
        seen = 0
        for current, dirs, files in os.walk(folder):
            depth = len(Path(current).relative_to(folder).parts)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.endswith(".app")
                             and d not in self.SKIP_DIRS)
            if depth >= max_depth:
                dirs[:] = []
            for d in dirs:
                seen += 1
                yield Path(current) / d, True
            for f in sorted(files):
                if f.startswith("."):
                    continue
                seen += 1
                yield Path(current) / f, False
            if seen >= max_entries:
                return

    def relative(self, path: Path) -> str:
        try:
            rel = path.resolve().relative_to(self.root.resolve())
            return str(rel) if str(rel) != "." else "."
        except ValueError:
            return str(path)


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}
REGISTRY: dict[str, Tool] = {}


def tool(risk: str = READ_ONLY, group: str = "general", describe_risk: Optional[Callable[..., str]] = None,
         main_arg: Optional[str] = None, limits: Optional[dict] = None,
         risk_for: Optional[Callable[..., str]] = None, display: Optional[Callable[..., str]] = None):
    """Register a function as a tool. The first argument of the function must be the Workspace."""

    def wrap(func: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        hints = get_type_hints(func)
        params, required = {}, []
        for name, p in list(inspect.signature(func).parameters.items())[1:]:  # skip workspace
            spec = {"type": _JSON_TYPES.get(hints.get(name, str), "string")}
            spec.update((limits or {}).get(name, {}))
            params[name] = spec
            if p.default is inspect.Parameter.empty:
                required.append(name)
        doc = inspect.getdoc(func) or ""
        REGISTRY[func.__name__] = Tool(
            name=func.__name__, description=doc.split("\n\n")[0].replace("\n", " "), func=func, risk=risk,
            group=group, params=params, required=required, describe_risk=describe_risk,
            main_arg=main_arg or (next(iter(params)) if params else None),
            risk_for=risk_for, display=display,
        )
        return func

    return wrap
