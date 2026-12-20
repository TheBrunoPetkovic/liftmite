#!/bin/bash
# Double-click in Finder: starts the model server if needed, then runs liftmite on autopilot.
# Extra arguments go to autopilot.py, e.g.  ./run_evals.command --only chat_math,read_list
EVALS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$EVALS")"
DIPLOMSKI="$(dirname "$ROOT")"
mkdir -p "$EVALS/out" "$EVALS/sandbox"
if ! curl -s http://127.0.0.1:8091/health | grep -q ok; then
  echo "Starting the model server (start_llama.sh)…"
  nohup bash "$DIPLOMSKI/start_llama.sh" > "$EVALS/out/llama.log" 2>&1 &
  echo $! > "$EVALS/out/llama.pid"
  for i in $(seq 1 180); do
    curl -s http://127.0.0.1:8091/health | grep -q ok && break
    sleep 1
  done
fi
cd "$EVALS/sandbox" && "$ROOT/.venv/bin/python" ../autopilot.py "$@"
echo
echo "Autopilot finished. Results: $(cat "$EVALS/out/latest.txt" 2>/dev/null)"
echo "You can close this window."
