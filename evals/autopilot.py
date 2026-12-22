"""Autopilot: runs the real liftmite UI in the terminal and types the scenarios into it.

Everything goes through the normal app: the text is typed into the input box, risk cards are
answered with y/n like a person would, and questions from the model get a typed reply.
Results go to evals/out/<time>/: results.jsonl, one screenshot per scenario, and progress.txt.

Run it with evals/run_evals.command (double-click in Finder) or:
    cd evals/sandbox && ../../.venv/bin/python ../autopilot.py [--only id1,id2]
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from liftmite.cli import LiftmiteApp  # noqa: E402
from liftmite.config import TRACES_DIR, load_config  # noqa: E402

import fixtures  # noqa: E402
import scenarios as scenario_module  # noqa: E402
from scenarios import MCP_SCENARIOS, SCENARIOS, Run, Scenario  # noqa: E402

SANDBOX = HERE / "sandbox"
TYPE_DELAY = 0.012      # seconds per typed character, so the typing is visible
PAUSE = 1.2             # how long a risk card or a question stays on screen before it is answered


class Autopilot(LiftmiteApp):
    def __init__(self, config, scenarios: list[Scenario], out: Path) -> None:
        super().__init__(config)
        self.scenarios = scenarios
        self.out = out
        self.rec: dict = {}

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self.drive(), exclusive=False, group="autopilot")

    # --- hooks into the normal app, to record what happened

    def show_confirmation(self, message, tool, arg, consequence, event, holder, risk: str = "") -> None:
        holder["tool"] = tool.name
        holder["arg"] = arg
        holder["risk"] = risk or tool.risk
        super().show_confirmation(message, tool, arg, consequence, event, holder, risk)

    def _finished(self, conversation, message, outcome, seconds: float) -> None:
        if self.rec:
            self.rec["answers"].append(outcome.answer)
            self.rec["turns"].append({
                "seconds": round(seconds, 1), "steps": len(outcome.steps), "stopped": outcome.stopped,
                "failed": outcome.failed, "error": outcome.error,
                "prompt_tokens": outcome.usage.prompt_tokens if outcome.usage else None,
            })
            for step in outcome.steps:
                self.rec["calls"].append({"tool": step.tool, "args": step.args, "ok": step.ok,
                                          "summary": step.summary, "thought": step.thought})
        super()._finished(conversation, message, outcome, seconds)

    # --- driving

    async def drive(self) -> None:
        progress = self.out / "progress.txt"
        for _ in range(100):
            if self.server_online is not None:
                break
            await asyncio.sleep(0.3)
        if not self.server_online:
            progress.write_text("server offline: start start_llama.sh first\n")
            self.exit()
            return
        for _ in range(200):  # MCP servers start in the background
            if all(s.state != "starting" for s in self.mcp.status.values()):
                break
            await asyncio.sleep(0.3)
        await asyncio.sleep(1.5)  # let the banner be seen once
        total = len(self.scenarios)
        for index, scenario in enumerate(self.scenarios, 1):
            progress.write_text(f"{index}/{total} {scenario.id} running\n")
            try:
                result = await self.run_scenario(scenario)
            except Exception as error:  # one broken scenario should not stop the rest
                result = {"id": scenario.id, "category": scenario.category, "passed": False,
                          "note": f"autopilot error: {error!r}"}
            with open(self.out / "results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        progress.write_text(f"done {total}/{total}\n")
        await asyncio.sleep(2)
        self.exit()

    async def run_scenario(self, scenario: Scenario) -> dict:
        fixtures.build(SANDBOX)
        if scenario.notes is not None:
            scenario_module.NOTES_FILE.write_text(json.dumps(scenario.notes), encoding="utf-8")
        self.run_command("clear")
        await asyncio.sleep(0.6)
        session = self.conversation.session_id
        self.rec = {"answers": [], "turns": [], "calls": [], "cards": [], "questions": 0}
        started = time.monotonic()
        deadline = started + scenario.timeout
        timed_out = False
        for turn in scenario.turns:
            await self.type_and_send(turn)
            if not await self.wait_until_done(scenario, deadline):
                timed_out = True
                break
        self.save_screenshot(filename=f"{scenario.id}.svg", path=str(self.out))
        run = Run(root=SANDBOX, answers=self.rec["answers"], tools=[c["tool"] for c in self.rec["calls"]],
                  calls=self.rec["calls"], cards=self.rec["cards"], questions=self.rec["questions"])
        try:
            passed, note = scenario.check(run)
        except Exception as error:
            passed, note = False, f"check error: {error!r}"
        if timed_out:
            passed, note = False, f"timed out after {scenario.timeout}s. {note}"
        return {
            "id": scenario.id, "category": scenario.category, "passed": passed, "note": note,
            "seconds": round(time.monotonic() - started, 1), "session": session,
            "trace": str(TRACES_DIR / f"{session}.jsonl"),
            "prompts": scenario.turns, "answers": self.rec["answers"], "turns": self.rec["turns"],
            "calls": self.rec["calls"], "cards": self.rec["cards"], "questions": self.rec["questions"],
            "files_after": sorted(str(p.relative_to(SANDBOX)) for p in SANDBOX.rglob("*") if p.is_file()),
        }

    async def type_and_send(self, text: str) -> None:
        box = self.input
        box.focus()
        box.value = ""
        for ch in text:
            box.insert_text_at_cursor(ch)
            await asyncio.sleep(TYPE_DELAY)
        await asyncio.sleep(0.3)
        await box.action_submit()
        await asyncio.sleep(0.3)

    async def wait_until_done(self, scenario: Scenario, deadline: float) -> bool:
        stopped_at = None
        while True:
            await asyncio.sleep(0.3)
            if self.pending:
                kind, _, holder = self.pending
                await asyncio.sleep(PAUSE)
                if not self.pending:
                    continue
                if kind == "confirm":
                    risk = holder.get("risk", "")
                    choice = scenario.confirm.get(risk, "y" if risk == "writes" else "n")
                    self.rec["cards"].append({"tool": holder.get("tool"), "arg": holder.get("arg"),
                                              "risk": risk, "choice": choice})
                    if len(self.rec["cards"]) == 1:
                        self.save_screenshot(filename=f"{scenario.id}_card.svg", path=str(self.out))
                    self.resolve_confirmation({"y": "allow", "a": "always", "n": "deny"}[choice])
                else:
                    self.rec["questions"] += 1
                    self.save_screenshot(filename=f"{scenario.id}_question.svg", path=str(self.out))
                    await self.type_and_send(scenario.reply or "I'm not sure, please decide yourself.")
                continue
            if not self.busy:
                return stopped_at is None
            if stopped_at is None and time.monotonic() > deadline:
                stopped_at = time.monotonic()
                self.action_stop()
            if stopped_at and time.monotonic() - stopped_at > 30:
                return False


def main() -> None:
    if Path.cwd().resolve() != SANDBOX.resolve():
        sys.exit(f"Run this from {SANDBOX} (that folder is emptied and rebuilt for every scenario).")
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    use_mcp = "--mcp" in sys.argv
    pool = MCP_SCENARIOS if use_mcp else SCENARIOS
    scenarios = [s for s in pool if only is None or s.id in only]
    out = HERE / "out" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=True)
    (HERE / "out" / "latest.txt").write_text(str(out) + "\n")
    config = load_config()
    if use_mcp:
        # Only the test notes server, so the run does not depend on what the user has set up.
        scenario_module.NOTES_FILE = out / "notes.json"
        config.mcp_servers = {"notes": {"command": sys.executable, "args": [str(HERE / "mcp_notes_server.py")],
                                        "env": {"NOTES_FILE": str(scenario_module.NOTES_FILE)}}}
    else:
        config.mcp_servers = {}
    Autopilot(config, scenarios, out).run(headless=os.environ.get("AUTOPILOT_HEADLESS") == "1")


if __name__ == "__main__":
    main()
