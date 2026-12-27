#!/bin/sh
# Starts the dashboard. Uses the .venv folder if there is one.
cd "$(dirname "$0")" || exit 1
[ -f .venv/bin/activate ] && . .venv/bin/activate
exec python app.py "$@"
