"""Replay one model call from a trace, optionally with an edited prompt.

    liftmite replay                      # last call of the newest trace
    liftmite replay FILE --call 3        # call 3 of a given trace
    liftmite replay --edit               # edit the messages in $EDITOR first
    liftmite replay --times 5            # run it 5 times to see how stable the answer is

Lets you iterate on one failing step without re-running the whole task.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .config import TRACES_DIR, load_config
from .llm import LLMError, chat_stream
from .tracing import read_trace

DIM, BOLD, TEAL, RESET = "\033[2m", "\033[1m", "\033[38;2;93;202;165m", "\033[0m"


def newest_trace() -> Path | None:
    traces = sorted(TRACES_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return traces[-1] if traces else None


def edit_messages(messages: list[dict]) -> list[dict]:
    editor = os.environ.get("EDITOR", "nano")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as file:
        json.dump(messages, file, indent=2, ensure_ascii=False)
        path = file.name
    try:
        subprocess.call([editor, path])
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    finally:
        os.unlink(path)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="liftmite replay", description="Replay one model call from a trace.")
    parser.add_argument("trace", nargs="?", help="trace file (default: the newest in ~/.liftmite/chat_traces)")
    parser.add_argument("--call", type=int, default=0, help="which call to replay, 1-based (default: the last)")
    parser.add_argument("--edit", action="store_true", help="edit the messages in $EDITOR before sending")
    parser.add_argument("--times", type=int, default=1, help="how many times to run it")
    args = parser.parse_args(argv)

    config = load_config()
    path = Path(args.trace).expanduser() if args.trace else newest_trace()
    if path is None or not path.exists():
        print("No trace found. Chat with liftmite first; traces go to ~/.liftmite/chat_traces/.")
        return 1
    calls = read_trace(path)
    if not calls:
        print(f"{path} has no calls.")
        return 1
    index = (args.call - 1) if args.call > 0 else len(calls) - 1
    if not 0 <= index < len(calls):
        print(f"{path.name} has {len(calls)} calls; --call must be between 1 and {len(calls)}.")
        return 1
    original = calls[index]
    messages = original["messages"]
    if args.edit:
        messages = edit_messages(messages)

    print(f"{DIM}{path.name} · call {index + 1} of {len(calls)} · {len(messages)} messages{RESET}")
    print(f"{DIM}original reply:{RESET} {original['reply']}\n")
    for run in range(1, args.times + 1):
        label = f"run {run}/{args.times}" if args.times > 1 else "replay"
        print(f"{TEAL}{BOLD}{label}{RESET} ", end="", flush=True)
        started = time.monotonic()
        try:
            result = chat_stream(config.server_url, config.model, messages,
                                 on_token=lambda piece: print(piece, end="", flush=True))
        except LLMError as error:
            print(f"\n✗ {error}")
            return 1
        except KeyboardInterrupt:
            print("\n[interrupted]")
            return 130
        print(f"\n{DIM}{result.usage.prompt_tokens}+{result.usage.completion_tokens} tokens · "
              f"{time.monotonic() - started:.1f}s{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
