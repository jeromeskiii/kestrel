#!/bin/bash
# Keeps the champion `serve` daemon (state/) alive. Restarts it only when no
# serve python process exists; a healthy one is never touched, so the live
# testnet position is not disturbed. Silent when healthy, so the loop only
# speaks on a restart, a failed restart, or a daemon that has stopped logging.
set -u

REPO="${KESTREL_REPO:-/Users/ohmskiii/Builds/ProjectBuilds/kestrel}"
MATCH="${WATCHDOG_MATCH:--m kestrel serve --state state --}"
LOG="${WATCHDOG_LOG:-$REPO/state/serve.log}"
# A 24h cycle logs once a day; 26h of silence means the loop is stuck, not just sleeping.
MAX_LOG_AGE="${WATCHDOG_MAX_LOG_AGE:-93600}"
DRY="${WATCHDOG_DRY_RUN:-0}"
PY=/usr/local/bin/python3

cd "$REPO" || { echo "watchdog: cannot cd to $REPO"; exit 1; }

# Python process only: the bash wrapper that launched serve carries the same text,
# and counting it would hide a dead daemon behind a live shell.
running() {
  ps -axo pid=,command= | awk -v m="$MATCH" 'index($0, m) && tolower($0) ~ /python/ && !/bash/ {print $1; exit}'
}

pid=$(running)

if [ -z "$pid" ]; then
  if [ "$DRY" = 1 ]; then
    echo "watchdog: serve not running; would restart (dry run)"
    exit 1
  fi
  # Same env as the original launch: .env holds the Hyperliquid credentials.
  set -a
  . ./.env || { echo "watchdog: cannot load .env"; exit 1; }
  set +a
  nohup "$PY" -u -m kestrel serve --state state --interval-hours 24 >> "$LOG" 2>&1 &
  new=$!
  disown "$new" 2>/dev/null
  # serve exits fast on bad data or a stale lock; give it time to show that.
  sleep 20
  if kill -0 "$new" 2>/dev/null && [ -n "$(running)" ]; then
    echo "watchdog: serve was not running; restarted (pid $new)"
    exit 0
  fi
  echo "watchdog: serve restart failed; last log lines:"
  tail -n 8 "$LOG"
  exit 1
fi

if [ -f "$LOG" ]; then
  age=$(( $(date +%s) - $(stat -f %m "$LOG") ))
  if [ "$age" -gt "$MAX_LOG_AGE" ]; then
    echo "WARNING: serve pid $pid is alive but $LOG has been silent for ${age}s. It may be hung; not restarting it automatically."
    exit 1
  fi
fi
exit 0
