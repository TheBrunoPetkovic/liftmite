#!/bin/bash
# Runs only the web scenarios.
EVALS="$(cd "$(dirname "$0")" && pwd)"
exec "$EVALS/run_evals.command" --only web_python,web_weather,web_open_url,web_tesla,web_croatian
