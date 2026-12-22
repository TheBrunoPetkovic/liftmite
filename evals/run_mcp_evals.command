#!/bin/bash
# Double-click in Finder: checks MCP tool schemas against llama-server, then runs the MCP scenarios.
EVALS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$EVALS")"
mkdir -p "$EVALS/out" "$EVALS/sandbox"
if ! curl -s http://127.0.0.1:8091/health | grep -q ok; then
  echo "Starting the model server…"
  nohup bash "$(dirname "$ROOT")/start_llama.sh" > "$EVALS/out/llama.log" 2>&1 &
  for i in $(seq 1 180); do curl -s http://127.0.0.1:8091/health | grep -q ok && break; sleep 1; done
fi
"$ROOT/.venv/bin/python" "$EVALS/check_mcp_schemas.py"
cd "$EVALS/sandbox" && "$ROOT/.venv/bin/python" ../autopilot.py --mcp "$@"
echo "Done: $(cat "$EVALS/out/latest.txt"). You can close this window."
