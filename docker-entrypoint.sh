#!/bin/sh
set -eu

STATE_DIR="${KESTREL_STATE_DIR:-state}"
DATA_FILE="${KESTREL_DATA_FILE:-data/hl_btc.csv}"
SYMBOL="${KESTREL_SYMBOL:-BTC}"
INTERVAL="${KESTREL_INTERVAL:-1d}"
SOURCE="${KESTREL_SOURCE:-hyperliquid}"
VENUE="${KESTREL_VENUE:-hyperliquid}"
NETWORK="${KESTREL_HYPERLIQUID_NETWORK:-testnet}"

mkdir -p data

if [ ! -f "$DATA_FILE" ]; then
  python -m kestrel fetch "$SYMBOL" \
    --interval "$INTERVAL" \
    --limit "${KESTREL_FETCH_LIMIT:-2000}" \
    --out "$DATA_FILE" \
    --source "$SOURCE"
fi

if [ ! -f "$STATE_DIR/config.json" ]; then
  if [ -n "${KESTREL_IP_ALLOWLIST:-}" ]; then
    python -m kestrel init \
      --state "$STATE_DIR" \
      --data "$DATA_FILE" \
      --source "$SOURCE" \
      --symbol "$SYMBOL" \
      --interval "$INTERVAL" \
      --refresh \
      --venue "$VENUE" \
      --hyperliquid-network "$NETWORK" \
      --tiny \
      --ip-allowlist "$KESTREL_IP_ALLOWLIST"
  else
    python -m kestrel init \
      --state "$STATE_DIR" \
      --data "$DATA_FILE" \
      --source "$SOURCE" \
      --symbol "$SYMBOL" \
      --interval "$INTERVAL" \
      --refresh \
      --venue "$VENUE" \
      --hyperliquid-network "$NETWORK" \
      --tiny
  fi
fi

exec "$@"
