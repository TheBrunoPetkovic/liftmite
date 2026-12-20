#!/bin/bash
# Double-click in Finder: opens Ghostty and runs the autopilot there (run_evals.command does the work).
EVALS="$(cd "$(dirname "$0")" && pwd)"
open -na Ghostty.app --args -e "$EVALS/run_evals.command" "$@"
osascript -e 'tell application "Terminal" to close (every window whose name contains "run_evals_ghostty")' >/dev/null 2>&1 &
exit 0
