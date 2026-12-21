#!/bin/bash
# Daily forward step for the delta-neutral funding-carry paper challenger
# (state-carry). Refreshes BTC funding from Hyperliquid, advances the frozen
# carry ledger, and stays silent unless a prereg checkpoint, verdict, or error
# needs attention. Safe to run any number of times a day (idempotent).
set -u

REPO="${KESTREL_REPO:-/Users/ohmskiii/Builds/ProjectBuilds/kestrel}"
PY="${KESTREL_PY:-/usr/local/bin/python3}"
STATE="${KESTREL_CARRY_STATE:-$REPO/state-carry}"
FUNDING="${KESTREL_FUNDING_CSV:-$REPO/data/funding_btc.csv}"

cd "$REPO" || { echo "carry-daily: cannot cd to $REPO"; exit 1; }

# 1) Merge new Hyperliquid funding days into the local CSV.
"$PY" - "$FUNDING" <<'PYEOF'
import sys
from datetime import datetime, timezone
from kestrel.funding import (
    aggregate_daily_funding,
    fetch_hyperliquid_funding,
    load_daily_funding,
    write_daily_funding,
)

path = sys.argv[1]
daily = load_daily_funding(path)
if not daily:
    print("carry-daily: funding CSV is empty")
    sys.exit(1)
last = max(daily)
start_ms = int(
    datetime.strptime(last, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000
)
rows = fetch_hyperliquid_funding("BTC", start_ms)
if rows:
    daily.update(aggregate_daily_funding(rows))
    write_daily_funding(daily, path)
PYEOF
fetch_rc=$?
if [ "$fetch_rc" -ne 0 ]; then
  echo "carry-daily: funding refresh failed (rc=$fetch_rc)"
  exit "$fetch_rc"
fi

# 2) Advance the carry ledger and report only on checkpoints or verdicts.
out=$("$PY" -m kestrel.cli carry --state "$STATE" --json)
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "carry-daily: carry step failed (rc=$rc): $out"
  exit "$rc"
fi

KESTREL_CARRY_JSON="$out" "$PY" - <<'PYEOF'
import json
import os

r = json.loads(os.environ["KESTREL_CARRY_JSON"])
days = r["days"]
verdict = r["verdict"]
if verdict != "pending" or days in (30, 90, 180):
    print(
        f"carry {r.get('state', '')}: days={days} "
        f"mean={r['mean_net_bps']:.4f} bps/day t={r['t']:.2f} "
        f"cum={r['cum_net_bps']:.2f} bps ann={r['ann_pct']:.2f}% "
        f"stress2x_mean={r['cost_stress_mean_bps']:.4f} bps/day"
    )
    print(f"verdict: {verdict} - {r['reason']}")
PYEOF
