#!/bin/bash
# Double-click in Finder: records the README demo (evals/out/demo/frames.jsonl) with the real model.
EVALS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$EVALS")"
printf '\e[8;34;104t'   # resize the window to 104x34 so the GIF has a good shape
sleep 0.5
mkdir -p "$EVALS/out" "$EVALS/sandbox"
if ! curl -s http://127.0.0.1:8091/health | grep -q ok; then
  echo "Starting the model server…"
  nohup bash "$(dirname "$ROOT")/start_llama.sh" > "$EVALS/out/llama.log" 2>&1 &
  for i in $(seq 1 180); do curl -s http://127.0.0.1:8091/health | grep -q ok && break; sleep 1; done
fi
cd "$EVALS/sandbox" && "$ROOT/.venv/bin/python" ../demo.py
echo "Demo recorded: $EVALS/out/demo/frames.jsonl. You can close this window."
