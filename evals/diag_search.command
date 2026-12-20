#!/bin/bash
EVALS="$(cd "$(dirname "$0")" && pwd)"
"$EVALS/../.venv/bin/python" "$EVALS/diag_search.py"
echo "Done. You can close this window."
