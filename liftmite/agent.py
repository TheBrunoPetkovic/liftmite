"""The agent loop.

For each user message:
  1. Steps: the model chooses one action at a time, as JSON forced by a schema
     ({"thought": ..., "tool": ..., "args": {...}}). The harness runs it and records the result.
     Each step sees the chat history plus a state block for this task: one line per action so far
     and only the latest result in full. Tool calls never enter the chat history itself.
  2. Answer: when the model chooses "answer" (or the task has to stop), one more call writes the
     reply in plain text, streamed to the user. Only that reply goes into the history.

Safety nets for small models: a step limit, loop detection (warning, then an honest stop),
permission checks by risk level, and ask_user when the model needs something only the user knows.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from .actions import FORMAT, MAX_OPTIONS, RETRIES, SKIPPED, clean_options, read_action
from .conversation import Conversation
from .llm import ChatResult, LLMError, Usage, chat_stream
from .prompt import build_prompt
from .tools import READ_ONLY, REGISTRY, Tool, ToolResult, Workspace
from .tools.base import RESULT_CHARS
from .tools.router import EmbeddingRouter, all_tools, hidden_app_tools, route
from .tracing import TraceWriter

MAX_STEPS = 15
THOUGHT_CHARS = 300
STATE_RESULT_CHARS = RESULT_CHARS
ANSWER_RESULTS_CHARS = 6000  # up to the last four results, together, for the final answer

ALWAYS_ASK, ASK_DANGEROUS, YOLO = "always", "dangerous", "yolo"
PERMISSION_MODES = {
    ALWAYS_ASK: "always ask before any action",
    ASK_DANGEROUS: "ask before actions that change something",
    YOLO: "never ask (yolo)",
}


class AgentUI(Protocol):
    """What the agent needs from the screen. Called from the agent's worker thread."""
    def thinking(self) -> None: ...
    def tool_started(self, tool: str, arg: str) -> object: ...
    def tool_finished(self, handle: object, ok: bool, summary: str, output: str) -> None: ...
    def confirm(self, tool: Tool, args: dict, consequence: str) -> str: ...   # "allow" | "always" | "deny"
    def ask_user(self, question: str, options: list[str] = ...) -> Optional[str]: ...
    def answer_token(self, piece: str) -> None: ...


class Permissions:
    def __init__(self, mode: str = ASK_DANGEROUS) -> None:
        self.mode = mode if mode in PERMISSION_MODES else ASK_DANGEROUS
        self.always_allowed: set[str] = set()

    def needs_confirmation(self, tool: Tool, risk: Optional[str] = None) -> bool:
        if self.mode == YOLO or tool.name in self.always_allowed:
            return False
        if self.mode == ALWAYS_ASK:
            return True
        return (risk or tool.risk) != READ_ONLY


@dataclass
class Step:
    tool: str
    args: dict
    thought: str
    ok: bool
    summary: str
    output: str


@dataclass
class Outcome:
    answer: str = ""
    steps: list[Step] = field(default_factory=list)
    stopped: bool = False
    failed: bool = False
    error: Optional[str] = None
    usage: Optional[Usage] = None


def action_schema(tools: list[Tool], more_tools: bool = False, pickable: Optional[list[str]] = None) -> dict:
    """One JSON object per step: a short thought, a tool name and its arguments."""
    def option(name: str, args: dict) -> dict:
        return {
            "type": "object",
            "properties": {
                "thought": {"type": "string", "maxLength": THOUGHT_CHARS},
                "tool": {"const": name},
                "args": args,
            },
            "required": ["thought", "tool", "args"],
            "additionalProperties": False,
        }
    options = [option(t.name, t.args_schema()) for t in tools]
    options.append(option("ask_user", {"type": "object", "properties": {
                                           "question": {"type": "string"},
                                           "options": {"type": "array", "maxItems": MAX_OPTIONS,
                                                       "items": {"type": "string", "maxLength": 80}}},
                                       "required": ["question"], "additionalProperties": False}))
    options.append(option("answer", {"type": "object", "properties": {}, "additionalProperties": False}))
    if more_tools:
        options.append(option("more_tools", {"type": "object", "properties": {}, "additionalProperties": False}))
    if pickable:
        options.append(option("pick_tools", {
            "type": "object",
            "properties": {"names": {"type": "array", "items": {"enum": pickable}, "minItems": 1, "maxItems": 4}},
            "required": ["names"], "additionalProperties": False}))
    return {"anyOf": options}


def tool_list(tools: list[Tool], more_tools: bool, hidden: Optional[dict[str, list[str]]] = None) -> str:
    lines = [f"- {t.signature()}: {t.description}" for t in tools]
    if more_tools:
        lines.append("- more_tools(): none of these fit; show all tools.")
    text = "Tools for this request:\n" + "\n".join(lines)
    notes = {}
    for tool in tools:  # what a connected app says about using its tools (MCP "instructions")
        note = getattr(tool, "mcp_note", "")
        if note:
            notes[tool.mcp_server] = note
    for server, note in notes.items():
        text += f"\n\nAbout the {server} app: {note}"
    for server, names in (hidden or {}).items():
        text += (f"\n\nMore tools of the {server} app (only names; choose pick_tools with up to 4 names to "
                 f"get them with their arguments): " + ", ".join(names))
    return text


def format_args(args: dict) -> str:
    parts = []
    for key, value in args.items():
        text = json.dumps(value, ensure_ascii=False)
        if len(text) > 60:
            text = text[:57] + '…"'
        parts.append(f"{key}={text}")
    return ", ".join(parts)


class Agent:
    def __init__(self, workspace: Workspace, server_url: str, model: str, budget: int,
                 permissions: Permissions, trace: Optional[TraceWriter] = None) -> None:
        self.workspace = workspace
        self.server_url = server_url
        self.model = model
        self.budget = budget
        self.permissions = permissions
        self.trace = trace
        self.thinking = False
        self.strict_json = True   # False: the server does not enforce the action format (Strata)
        self._schemas: dict = {}
        self.embedder: Optional[EmbeddingRouter] = None  # set when /tool_embeddings is on
        # Places looked at in earlier tasks of this conversation. Tool results never enter the chat
        # history, so without this the model forgets where things were found (e.g. Desktop/FER).
        self.explored: list[str] = []
        self.recent_apps: set[str] = set()  # MCP apps used in the last request, offered again for follow-ups

    # --- one model call, traced

    def _call(self, caller: str, messages: list[dict], extra: dict,
              on_token: Optional[Callable[[str], None]] = None,
              should_stop: Optional[Callable[[], bool]] = None) -> ChatResult:
        started = time.monotonic()
        result, error = None, None
        try:
            result = chat_stream(self.server_url, self.model, messages, on_token=on_token,
                                 should_stop=should_stop, extra_body=extra)
            return result
        except LLMError as exc:
            error = str(exc)
            raise
        finally:
            if self.trace is not None:
                try:
                    self.trace.write(
                        caller=caller, model=self.model, messages=messages,
                        reply=result.answer if result else "", reasoning=result.reasoning if result else "",
                        prompt_tokens=result.usage.prompt_tokens if result else 0,
                        completion_tokens=result.usage.completion_tokens if result else 0,
                        duration_s=time.monotonic() - started, stopped=result.stopped if result else False,
                        error=error)
                except OSError:
                    pass

    def _thinking_body(self) -> dict:
        return {"chat_template_kwargs": {"enable_thinking": self.thinking}}

    # --- state block appended to the user's message during a task

    @staticmethod
    def _log(steps: list[Step]) -> str:
        lines = []
        for i, step in enumerate(steps, 1):
            mark = "" if step.ok else " (failed)"
            lines.append(f"{i}. {step.tool}({format_args(step.args)}) → {step.summary}{mark}")
        return "\n".join(lines)

    def _with_state(self, messages: list[dict], block: str) -> list[dict]:
        messages = [dict(m) for m in messages]
        for m in reversed(messages):
            if m["role"] == "user":
                m["content"] = m["content"] + "\n\n---\n" + block
                break
        return messages

    def _remember(self, step: Step) -> None:
        if not step.ok or step.tool not in ("list_files", "read_file", "open_page", "click", "go_back", "login", "type_text"):
            return
        if step.tool in ("open_page", "click", "go_back", "login", "type_text"):
            lines = step.output.splitlines()
            title = next((l[6:] for l in lines if l.startswith("Page: ")), "")
            url = next((l[5:] for l in lines if l.startswith("URL: ")), "")
            note = f'visited "{title[:60]}" ({url})'
        elif step.tool == "list_files":
            entries = [l.split("  (")[0] for l in step.output.splitlines()[1:] if l and not l.startswith("...")]
            shown = ", ".join(entries[:8]) + (", …" if len(entries) > 8 else "")
            note = f"listed {step.args.get('path', '.')}: {shown}"
        else:
            note = f"read {step.args.get('path')} ({step.summary})"
        if note in self.explored:
            self.explored.remove(note)
        self.explored.append(note)
        del self.explored[:-6]

    def _explored_block(self) -> str:
        earlier = getattr(self, "_earlier", self.explored)
        if not earlier:
            return ""
        return "Earlier in this conversation you already:\n" + "\n".join(f"- {n}" for n in earlier) + "\n\n"

    def _schema(self, tools: list[Tool], more: bool, pickable: Optional[list[str]] = None) -> dict:
        key = (tuple(t.name for t in tools), more, tuple(pickable or ()))
        if key not in self._schemas:
            self._schemas[key] = action_schema(tools, more, pickable)
        return self._schemas[key]

    def _step_block(self, steps: list[Step], warning: str, tools_text: str = "") -> str:
        head = (tools_text + "\n\n") if tools_text else ""
        if not steps:
            return head + self._explored_block() + 'Choose the first action. If no tool is needed, choose "answer".'
        latest = steps[-1]
        output = latest.output
        if len(output) > STATE_RESULT_CHARS:
            output = output[:STATE_RESULT_CHARS] + f"\n[... {len(latest.output) - STATE_RESULT_CHARS} more characters cut]"
        memory = self._explored_block()
        parts = ([tools_text, ""] if tools_text else []) + ([memory.rstrip(), ""] if memory else []) + ["Work on this request so far:", self._log(steps), "",
                 f"Latest result (step {len(steps)}):", output, ""]
        if warning:
            parts += [warning, ""]
        parts.append('Choose the next action. If you have what you need, choose "answer".')
        return "\n".join(parts)

    def _answer_block(self, steps: list[Step], stop_reason: str) -> str:
        parts = []
        if steps:
            parts += ["Work done for this request:", self._log(steps), ""]
            # The answer may need several results (MRR of three projects), not only the last one.
            useful = [(i, s) for i, s in enumerate(steps, 1)
                      if s.ok and s.tool not in ("more_tools", "pick_tools", "ask_user")]
            seen_outputs, budget, shown = set(), ANSWER_RESULTS_CHARS, []
            for i, step in reversed(useful[-4:]):
                if step.output in seen_outputs:
                    continue
                seen_outputs.add(step.output)
                piece = step.output[:min(budget, STATE_RESULT_CHARS)]
                if not piece:
                    break
                shown.append(f"Result of step {i} ({step.tool}):\n{piece}")
                budget -= len(piece)
            if not shown:
                shown = [f"Latest result (step {len(steps)}):\n{steps[-1].output[:STATE_RESULT_CHARS]}"]
            parts += list(reversed(shown)) + [""]
        failed = [f"{s.tool}({format_args(s.args)})" for s in steps if not s.ok]
        if failed:
            parts += ["These actions failed, so you do not know their results; do not describe them as if "
                      "they worked: " + "; ".join(failed), ""]
        if stop_reason:
            parts += [f"You had to stop before finishing: {stop_reason}. Tell the user honestly what you "
                      "tried, what failed and what you found.", ""]
        parts.append("Now reply to the user in plain text.")
        return "\n".join(parts)

    # --- the loop

    def run(self, conversation: Conversation, ui: AgentUI, should_stop: Callable[[], bool]) -> Outcome:
        outcome = Outcome()
        steps = outcome.steps
        self.workspace.ask = ui.ask_user  # lets a tool (login) wait for the user
        self._earlier = list(self.explored)  # places from earlier tasks, shown at every step of this one
        seen: dict[str, int] = {}
        warning = ""
        stop_reason = ""
        request = conversation.turns[-1].content if conversation.turns else ""
        chosen = route(request, self.embedder, tuple(self.recent_apps))
        conversation.add("route", json.dumps(chosen.as_log(), ensure_ascii=False))  # for measuring the router
        tools = chosen.tools
        more = len(tools) < len(REGISTRY)
        hidden = hidden_app_tools(tools)
        used_apps: set[str] = set()

        self.workspace.whole = {}  # files read in an earlier task are no longer in front of the model
        shown_steps = 0

        while True:
            if should_stop():
                outcome.stopped = True
                return outcome
            if len(steps) != shown_steps:
                self.workspace.next_result()
                shown_steps = len(steps)
            if len(steps) >= MAX_STEPS:
                stop_reason = f"the step limit of {MAX_STEPS} actions was reached"
                break

            ui.thinking()
            base = build_prompt(conversation, self.budget)
            messages = self._with_state(base, self._step_block(steps, warning, tool_list(tools, more, hidden)))
            pickable = [n for names in hidden.values() for n in names]
            if not self.strict_json:
                action, problem = self._loose_step(messages, tools, more, pickable, outcome, should_stop)
                if outcome.stopped or outcome.failed:
                    return outcome
                if action is None:
                    stop_reason = f"the model did not give a usable next action ({problem})"
                    break
            else:
                extra = {"response_format": {"type": "json_schema",
                                             "json_schema": {"name": "action",
                                                             "schema": self._schema(tools, more, pickable)}}}
                extra.update(self._thinking_body())
                try:
                    result = self._call("step", messages, extra, should_stop=should_stop)
                except LLMError as exc:
                    outcome.failed, outcome.error = True, str(exc)
                    return outcome
                outcome.usage = result.usage
                if result.stopped:
                    outcome.stopped = True
                    return outcome
                try:
                    action = json.loads(result.answer)
                except json.JSONDecodeError:
                    action = {"tool": "answer", "args": {}, "thought": ""}
            name = action.get("tool", "answer")
            args = action.get("args") or {}
            thought = str(action.get("thought", ""))[:THOUGHT_CHARS]
            warning = ""

            if name == "answer":
                break
            if name == "pick_tools":
                wanted = [n for n in args.get("names", []) if n in REGISTRY and n not in {t.name for t in tools}]
                tools = tools + [REGISTRY[n] for n in wanted]
                hidden = hidden_app_tools(tools)
                listed = ", ".join(wanted) or "nothing new"
                steps.append(Step(name, {"names": wanted}, thought, True, f"added {listed}",
                                  f"Added {listed}. They are now listed above with their arguments. Use one of them."))
                continue
            if name == "more_tools":
                tools, more, hidden = all_tools(), False, {}
                steps.append(Step(name, {}, thought, True, "all tools are now available",
                                  "All tools are now listed above. Choose the one you need."))
                continue

            key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= 3:
                stop_reason = f"it kept repeating the same action ({name})"
                break

            conversation.add("tool_call", json.dumps({"tool": name, "args": args}, ensure_ascii=False),
                             thought=thought)

            if name == "ask_user":
                question = str(args.get("question", "")).strip() or "Could you tell me more?"
                handle = ui.tool_started("ask_user", question)
                reply = ui.ask_user(question, clean_options(args.get("options")))
                if reply is None:
                    outcome.stopped = True
                    ui.tool_finished(handle, False, "no answer", "")
                    return outcome
                if reply == SKIPPED:
                    step = Step(name, args, thought, True, "the user skipped the question",
                                "The user skipped this question. Do not ask it again. Continue without that "
                                "information if you can; if you cannot, choose \"answer\" and say what is missing.")
                    ui.tool_finished(handle, True, "skipped", "")
                else:
                    step = Step(name, args, thought, True, f'user answered: "{reply[:60]}"',
                                f"The user answered: {reply}")
                    ui.tool_finished(handle, True, f'"{reply[:60]}"', reply)
            else:
                tool = REGISTRY.get(name)
                if tool is None:  # cannot happen with the schema, but never trust a model
                    step = Step(name, args, thought, False, "unknown tool", f"Error: there is no tool called {name}.")
                else:
                    step = self._run_tool(tool, args, thought, ui)
                    if step is None:
                        outcome.stopped = True
                        return outcome
                    if getattr(tool, "mcp_server", None):
                        used_apps.add(tool.mcp_server)
            steps.append(step)
            self._remember(step)
            conversation.add("tool_result", step.output, tool=name, ok=step.ok, stub=step.summary)
            if seen[key] == 2:
                warning = (f"Warning: you already did exactly this action ({name} with the same arguments). "
                           "Its result will not change. Do something different, or choose \"answer\".")

        # A follow-up ("and for Tandem?") rarely names the app again, so the next request offers it too.
        self.recent_apps = used_apps or self.recent_apps

        # Final answer, streamed.
        ui.thinking()
        messages = self._with_state(build_prompt(conversation, self.budget), self._answer_block(steps, stop_reason))
        try:
            result = self._call("answer", messages, self._thinking_body(),
                                on_token=ui.answer_token, should_stop=should_stop)
        except LLMError as exc:
            outcome.failed, outcome.error = True, str(exc)
            return outcome
        outcome.answer, outcome.stopped, outcome.usage = result.answer, result.stopped, result.usage
        return outcome

    def _loose_step(self, messages: list[dict], tools: list[Tool], more: bool, pickable: list[str],
                    outcome: Outcome, should_stop: Callable[[], bool]) -> tuple[Optional[dict], str]:
        """One step on a server that does not enforce the action format: show the format, check the
        reply, and let the model correct itself. Returns (action, "") or (None, what stayed wrong)."""
        last = messages[-1]
        messages = messages[:-1] + [{**last, "content": last["content"] + "\n\n" + FORMAT}]
        problem, wrote_json = "", False
        for _ in range(1 + RETRIES):
            try:
                result = self._call("step", messages, self._thinking_body(), should_stop=should_stop)
            except LLMError as exc:
                outcome.failed, outcome.error = True, str(exc)
                return None, ""
            outcome.usage = result.usage
            if result.stopped:
                outcome.stopped = True
                return None, ""
            action, problem = read_action(result.answer, tools, more, pickable)
            if action is not None:
                return action, ""
            wrote_json = wrote_json or "{" in result.answer
            messages = messages + [
                {"role": "assistant", "content": result.answer[:1500] or "(empty reply)"},
                {"role": "user", "content": f"That reply cannot be used: {problem}.\n{FORMAT}"}]
        if not wrote_json:  # it only wants to talk: let it write its answer
            return {"thought": "", "tool": "answer", "args": {}}, ""
        return None, problem

    def _run_tool(self, tool: Tool, args: dict, thought: str, ui: AgentUI) -> Optional[Step]:
        arg_text = tool.shown(args)
        if self.permissions.needs_confirmation(tool, tool.risk_of(self.workspace, args)):
            consequence = ""
            if tool.describe_risk:
                try:
                    consequence = tool.describe_risk(self.workspace, **args)
                except TypeError:
                    consequence = ""
            choice = ui.confirm(tool, args, consequence)
            if choice == "stop":
                return None
            if choice == "deny":
                handle = ui.tool_started(tool.name, arg_text)
                ui.tool_finished(handle, False, "denied by the user", "")
                return Step(tool.name, args, thought, False, "denied by the user",
                            "The user did not allow this action. Do not try it again; find another way or answer.")
            if choice == "always":
                self.permissions.always_allowed.add(tool.name)
        handle = ui.tool_started(tool.name, arg_text)
        try:
            result: ToolResult = tool.func(self.workspace, **args)
        except TypeError as exc:
            result = ToolResult(False, f"Error: wrong arguments for {tool.name}: {exc}.", "wrong arguments")
        except Exception as exc:  # a tool must never crash the app
            result = ToolResult(False, f"Error: {tool.name} failed: {exc}.", "failed")
        ui.tool_finished(handle, result.ok, result.summary, result.output)
        return Step(tool.name, args, thought, result.ok, result.summary, result.output)
