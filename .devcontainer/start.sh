#!/bin/sh
# Starts the dashboard in the background unless it is already answering on port 5000.
cd "$(dirname "$0")/.." || exit 1
if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/api/health', timeout=1)" 2>/dev/null; then
  exit 0
fi
setsid nohup python app.py --host 0.0.0.0 > /tmp/dashboard.log 2>&1 < /dev/null &
