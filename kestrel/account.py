from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import timedelta

from .config import save_config, state_paths, utc_now
from .data import _parse_ts as parse_timestamp, utc_now_dt

FILL_FIELDS = [
    "fill_id",
    "ts",
    "order_id",
    "client_order_id",
    "symbol",
    "side",
    "quantity",
    "price",
    "fee",
    "purpose",
    "reduce_only",
    "source",
]
ACCOUNT_VERSION = 1
DEFAULT_INITIAL_CAPITAL = 10000.0
_EPS = 1e-12


class AccountError(Exception):
    """Raised when the persisted account/fill journal is corrupt."""


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def _parse_fill_time(ts) -> tuple:
    try:
        return (parse_timestamp(str(ts)), True)
    except Exception:  # noqa: BLE001
        return (None, False)


def _normalize_fill(fill, source: str | None = None) -> dict:
    if isinstance(fill, dict):
        data = dict(fill)
    else:
        data = {
            "fill_id": getattr(fill, "fill_id", None),
            "ts": getattr(fill, "ts", None),
            "order_id": getattr(fill, "order_id", None),
            "client_order_id": getattr(fill, "client_order_id", None),
            "symbol": getattr(fill, "symbol", None),
            "side": getattr(fill, "side", None),
            "quantity": getattr(fill, "quantity", None),
            "price": getattr(fill, "price", None),
            "fee": getattr(fill, "fee", 0.0),
            "purpose": getattr(fill, "purpose", None),
            "reduce_only": getattr(fill, "reduce_only", False),
            "source": getattr(fill, "source", None),
        }
    if not data.get("fill_id"):
        seed = "|".join(
            str(data.get(k, ""))
            for k in (
                "ts",
                "order_id",
                "client_order_id",
                "symbol",
                "side",
                "quantity",
                "price",
            )
        )
        data["fill_id"] = "auto-" + hashlib.sha256(seed.encode()).hexdigest()[:16]
    data["ts"] = str(data.get("ts") or utc_now())
    data["symbol"] = str(data.get("symbol") or "").upper()
    data["side"] = str(data.get("side") or "").lower()
    data["quantity"] = float(data.get("quantity") or 0.0)
    data["price"] = float(data.get("price") or 0.0)
    data["fee"] = float(data.get("fee") or 0.0)
    data["reduce_only"] = _as_bool(data.get("reduce_only"))
    if source and not data.get("source"):
        data["source"] = source
    data.setdefault("source", "")
    data.setdefault("purpose", "")
    data.setdefault("order_id", "")
    data.setdefault("client_order_id", "")
    return data


def load_fills(state_dir) -> list[dict]:
    p = state_paths(state_dir)["fills"]
    if not p.exists():
        return []
    rows: list[dict] = []
    try:
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                if not row:
                    continue
                item = {k: (v if v is not None else "") for k, v in row.items()}
                for key in ("quantity", "price", "fee"):
                    try:
                        item[key] = float(item.get(key) or 0.0)
                    except (TypeError, ValueError):
                        item[key] = 0.0
                item["reduce_only"] = _as_bool(item.get("reduce_only"))
                rows.append(item)
    except (OSError, csv.Error) as exc:
        raise AccountError(f"failed to read fills journal {p}: {exc}") from exc
    return rows


def load_account(state_dir) -> dict | None:
    p = state_paths(state_dir)["account"]
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError) as exc:
        raise AccountError(f"invalid account state {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise AccountError(f"invalid account state {p}: expected object")
    return data


def _save_account(state_dir, account: dict) -> None:
    p = state_paths(state_dir)["account"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(account, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def _sorted_fills(fills: list[dict]) -> list[dict]:
    def key(item):
        idx, fill = item
        dt, ok = _parse_fill_time(fill.get("ts"))
        return (0 if ok else 1, dt or utc_now_dt(), idx)

    return [fill for _, fill in sorted(enumerate(fills), key=key)]


def _new_ledger_state(initial: float) -> dict:
    return {
        "cash": float(initial),
        "positions": {},
        "realized_pnl": 0.0,
        "fees_paid": 0.0,
        "funding_paid": 0.0,
        "trade_pnls": [],
        "fill_count": 0,
    }


def _apply_fill_state(state: dict, fill: dict) -> bool:
    symbol = str(fill.get("symbol") or "").upper()
    side = str(fill.get("side") or "").lower()
    qty = float(fill.get("quantity") or 0.0)
    price = float(fill.get("price") or 0.0)
    fee = float(fill.get("fee") or 0.0)
    if not symbol or side not in ("buy", "sell") or qty <= 0:
        return False
    state["fill_count"] += 1
    notional = qty * price
    if side == "buy":
        state["cash"] -= notional + fee
        delta = qty
    else:
        state["cash"] += notional - fee
        delta = -qty
    state["fees_paid"] += fee
    positions = state["positions"]
    pos = positions.get(symbol) or {"quantity": 0.0, "avg_price": 0.0}
    old_qty = float(pos["quantity"])
    old_avg = float(pos["avg_price"])
    if abs(old_qty) <= _EPS:
        new_qty = delta
        new_avg = price if abs(new_qty) > _EPS else 0.0
    elif (old_qty > 0 and delta > 0) or (old_qty < 0 and delta < 0):
        new_qty = old_qty + delta
        new_avg = (abs(old_qty) * old_avg + qty * price) / abs(new_qty)
    else:
        closing = min(qty, abs(old_qty))
        direction = 1 if old_qty > 0 else -1
        closed_pnl = (price - old_avg) * closing * direction
        state["realized_pnl"] += closed_pnl
        state["trade_pnls"].append(closed_pnl - fee)
        new_qty = old_qty + delta
        if abs(new_qty) <= _EPS:
            new_qty = 0.0
            new_avg = 0.0
        elif (new_qty > 0) == (old_qty > 0):
            new_avg = old_avg
        else:
            new_avg = price
    if abs(new_qty) <= _EPS:
        positions.pop(symbol, None)
    else:
        positions[symbol] = {"quantity": new_qty, "avg_price": new_avg}
    return True


def _apply_funding_state(state: dict, cost: float) -> None:
    if not cost:
        return
    state["cash"] -= float(cost)
    state["funding_paid"] = float(state.get("funding_paid", 0.0)) + float(cost)


def _build_account_dict(
    state: dict,
    initial: float,
    mark_prices: dict[str, float] | None,
    *,
    curve: list | None = None,
    funding_events: list | None = None,
) -> dict:
    marks = {
        str(sym).upper(): float(px)
        for sym, px in (mark_prices or {}).items()
        if px is not None
    }
    positions_out: dict[str, dict] = {}
    unrealized_total = 0.0
    market_value = 0.0
    for symbol, pos in sorted(state["positions"].items()):
        qty = float(pos["quantity"])
        avg = float(pos["avg_price"])
        mark = float(marks.get(symbol, avg))
        if mark <= 0:
            mark = avg
        unrealized = (mark - avg) * qty
        unrealized_total += unrealized
        market_value += mark * qty
        positions_out[symbol] = {
            "symbol": symbol,
            "quantity": qty,
            "avg_price": round(avg, 8),
            "mark_price": round(mark, 8),
            "unrealized_pnl": round(unrealized, 8),
            "market_value": round(mark * qty, 8),
        }
    cash = float(state["cash"])
    realized = float(state["realized_pnl"])
    fees = float(state["fees_paid"])
    funding_paid = float(state.get("funding_paid", 0.0))
    equity = cash + market_value
    now = utc_now()
    return {
        "version": ACCOUNT_VERSION,
        "created_at": now,
        "updated_at": now,
        "initial_capital": float(initial),
        "fills": int(state["fill_count"]),
        "cash": round(cash, 8),
        "positions": positions_out,
        "realized_pnl": round(realized, 8),
        "realized_net_pnl": round(realized - fees, 8),
        "unrealized_pnl": round(unrealized_total, 8),
        "fees_paid": round(fees, 8),
        "funding_paid": round(funding_paid, 8),
        "equity": round(equity, 8),
        "net_pnl": round(equity - float(initial), 8),
        "trade_pnls": [round(x, 8) for x in state["trade_pnls"]],
        "mark_prices": {sym: round(px, 8) for sym, px in sorted(marks.items())},
        "funding_events": list(funding_events or []),
        "equity_curve": list(curve or []),
    }


def _adopt_broker_snapshot(account: dict, snapshot: dict) -> dict:
    """Perp collateral is already marked to market; do not add position notional."""
    balance = snapshot["balance"]
    account["broker_snapshot"] = snapshot
    account["cash"] = round(float(balance["free"]), 8)
    account["equity"] = round(float(balance["total"]), 8)
    account["net_pnl"] = round(account["equity"] - account["initial_capital"], 8)
    positions = {}
    unrealized = 0.0
    for symbol, pos in snapshot["positions"].items():
        qty = float(pos["quantity"])
        avg = float(pos["avg_price"])
        mark = float(account["mark_prices"].get(symbol, avg))
        pnl = (mark - avg) * qty
        unrealized += pnl
        positions[symbol] = {
            "symbol": symbol,
            "quantity": qty,
            "avg_price": round(avg, 8),
            "mark_price": round(mark, 8),
            "unrealized_pnl": round(pnl, 8),
            "market_value": round(mark * qty, 8),
        }
    account["positions"] = positions
    account["unrealized_pnl"] = round(unrealized, 8)
    return account


def _state_from_fills_and_funding(
    fills: list[dict],
    initial: float,
    funding_events: list | None = None,
) -> dict:
    state = _new_ledger_state(initial)
    for fill in _sorted_fills(fills):
        _apply_fill_state(state, fill)
    for event in funding_events or []:
        if isinstance(event, dict):
            try:
                _apply_funding_state(state, float(event.get("cost", 0.0)))
            except (TypeError, ValueError):
                continue
    return state


def compute_account_from_fills(
    fills: list[dict],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    mark_prices: dict[str, float] | None = None,
) -> dict:
    """Build a continuous account snapshot from broker fills.

    Cash is the full account cash balance (buys pay notional + fee; sells
    receive notional - fee), positions carry signed quantities and average cost,
    realized PnL is recognized on reducing fills, and equity is
    cash + sum(quantity * mark_price). There is exactly one account, so
    overlapping/unrealized PnL is never double-counted.
    """
    initial = float(initial_capital)
    state = _state_from_fills_and_funding(fills, initial)
    return _build_account_dict(state, initial, mark_prices)


def _rebuild_account_file(
    state_dir, fills: list[dict], initial_capital: float | None = None
) -> dict:
    existing = load_account(state_dir) or {}
    initial = float(
        initial_capital
        if initial_capital is not None
        else existing.get("initial_capital", DEFAULT_INITIAL_CAPITAL)
    )
    marks = dict(existing.get("mark_prices") or {})
    funding_events = list(existing.get("funding_events") or [])
    state = _state_from_fills_and_funding(fills, initial, funding_events)
    account = _build_account_dict(
        state, initial, marks, funding_events=funding_events
    )
    account["created_at"] = existing.get("created_at") or account["created_at"]
    account["equity_curve"] = list(existing.get("equity_curve") or [])
    if existing.get("broker_snapshot"):
        _adopt_broker_snapshot(account, existing["broker_snapshot"])
    _save_account(state_dir, account)
    return account


def _append_fill_rows(state_dir, rows: list[dict]) -> None:
    if not rows:
        return
    p = state_paths(state_dir)["fills"]
    p.parent.mkdir(parents=True, exist_ok=True)
    new_file = not p.exists()
    with open(p, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FILL_FIELDS)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        ("true" if row.get(k) else "false")
                        if k == "reduce_only"
                        else ("" if row.get(k) is None else row.get(k))
                    )
                    for k in FILL_FIELDS
                }
            )


def record_fills(
    state_dir,
    fills,
    *,
    source: str | None = None,
    initial_capital: float | None = None,
) -> int:
    """Append broker fills to the fill journal (idempotent by fill_id) and
    rebuild the continuous account snapshot."""
    fills = list(fills or [])
    if not fills:
        if not state_paths(state_dir)["account"].exists():
            _rebuild_account_file(state_dir, load_fills(state_dir), initial_capital)
        return 0
    existing = load_fills(state_dir)
    seen = {str(row.get("fill_id")) for row in existing}
    new_rows: list[dict] = []
    for fill in fills:
        row = _normalize_fill(fill, source=source)
        if row["fill_id"] in seen:
            continue
        seen.add(row["fill_id"])
        new_rows.append(row)
    if not new_rows:
        if not state_paths(state_dir)["account"].exists():
            _rebuild_account_file(state_dir, existing, initial_capital)
        return 0
    _append_fill_rows(state_dir, new_rows)
    _rebuild_account_file(state_dir, existing + new_rows, initial_capital)
    return len(new_rows)


def mark_account(
    state_dir,
    marks: dict[str, float] | None = None,
    *,
    ts=None,
    initial_capital: float | None = None,
) -> dict:
    """Update mark prices, recompute equity and append an equity-curve point."""
    existing = load_account(state_dir) or {}
    initial = float(
        initial_capital
        if initial_capital is not None
        else existing.get("initial_capital", DEFAULT_INITIAL_CAPITAL)
    )
    fills = load_fills(state_dir)
    merged_marks = dict(existing.get("mark_prices") or {})
    for sym, px in (marks or {}).items():
        if px is not None:
            merged_marks[str(sym).upper()] = float(px)
    funding_events = list(existing.get("funding_events") or [])
    state = _state_from_fills_and_funding(fills, initial, funding_events)
    account = _build_account_dict(
        state, initial, merged_marks, funding_events=funding_events
    )
    account["created_at"] = existing.get("created_at") or account["created_at"]
    curve = list(existing.get("equity_curve") or [])
    ts_str = str(ts) if ts is not None else utc_now()
    point = {
        "ts": ts_str,
        "equity": account["equity"],
        "cash": account["cash"],
        "realized_pnl": account["realized_pnl"],
        "unrealized_pnl": account["unrealized_pnl"],
        "fees_paid": account["fees_paid"],
    }
    replaced = False
    cleaned = []
    for existing_point in curve:
        if isinstance(existing_point, dict) and str(existing_point.get("ts")) == ts_str:
            cleaned.append(point)
            replaced = True
        else:
            cleaned.append(existing_point)
    if not replaced:
        cleaned.append(point)

    def curve_key(item):
        if not isinstance(item, dict):
            return (1, utc_now_dt())
        dt, ok = _parse_fill_time(item.get("ts"))
        return (0 if ok else 1, dt or utc_now_dt())

    cleaned.sort(key=curve_key)
    account["equity_curve"] = cleaned
    if existing.get("broker_snapshot"):
        _adopt_broker_snapshot(account, existing["broker_snapshot"])
        point.update(equity=account["equity"], cash=account["cash"])
    _save_account(state_dir, account)
    return account


def record_account_events(
    state_dir,
    events,
    *,
    source: str | None = None,
    initial_capital: float | None = None,
) -> dict:
    """Batch-record per-bar fills + marks and rebuild the account once.

    Each event is {"ts", "fills", "marks"}; fills at a timestamp are applied
    before that timestamp's mark snapshot. Existing curve points for other
    timestamps are preserved.
    """
    events = [e for e in (events or []) if isinstance(e, dict)]
    if not events:
        existing = load_account(state_dir)
        if existing is not None:
            return existing
        return _rebuild_account_file(
            state_dir, load_fills(state_dir), initial_capital
        )

    existing_rows = load_fills(state_dir)
    seen = {str(row.get("fill_id")) for row in existing_rows}
    new_rows: list[dict] = []
    normalized_events: list[dict] = []
    for event in events:
        ev_fills = []
        for fill in event.get("fills") or []:
            row = _normalize_fill(fill, source=source)
            ev_fills.append(row)
            if row["fill_id"] not in seen:
                seen.add(row["fill_id"])
                new_rows.append(row)
        marks = {
            str(k).upper(): float(v)
            for k, v in (event.get("marks") or {}).items()
            if v is not None
        }
        normalized_events.append(
            {
                "ts": str(event.get("ts") or utc_now()),
                "fills": ev_fills,
                "marks": marks,
                "funding_cost": float(event.get("funding_cost", 0.0) or 0.0),
            }
        )
    if new_rows:
        _append_fill_rows(state_dir, new_rows)
    all_fills = existing_rows + new_rows
    existing_account = load_account(state_dir) or {}
    initial = float(
        initial_capital
        if initial_capital is not None
        else existing_account.get("initial_capital", DEFAULT_INITIAL_CAPITAL)
    )

    funding_by_ts: dict[str, float] = {}
    for event in existing_account.get("funding_events") or []:
        if not isinstance(event, dict):
            continue
        ts = str(event.get("ts"))
        try:
            funding_by_ts[ts] = float(event.get("cost", 0.0))
        except (TypeError, ValueError):
            continue
    for event in normalized_events:
        ts = event["ts"]
        cost = float(event.get("funding_cost", 0.0) or 0.0)
        if cost and ts not in funding_by_ts:
            funding_by_ts[ts] = cost
    funding_events = [
        {"ts": ts, "cost": cost} for ts, cost in sorted(funding_by_ts.items())
    ]

    timeline: list[tuple] = []
    for idx, fill in enumerate(_sorted_fills(all_fills)):
        dt, _ok = _parse_fill_time(fill.get("ts"))
        timeline.append((dt or utc_now_dt(), 0, idx, "fill", fill))
    for idx, event in enumerate(funding_events):
        dt, _ok = _parse_fill_time(event["ts"])
        timeline.append((dt or utc_now_dt(), 1, idx, "funding", event))
    for idx, event in enumerate(normalized_events):
        dt, _ok = _parse_fill_time(event["ts"])
        timeline.append((dt or utc_now_dt(), 2, idx, "mark", event))
    timeline.sort(key=lambda item: (item[0], item[1], item[2]))

    state = _new_ledger_state(initial)
    marks = {
        str(k).upper(): float(v)
        for k, v in (existing_account.get("mark_prices") or {}).items()
    }
    event_ts = {str(e["ts"]) for e in normalized_events}
    computed_points: dict[str, dict] = {}
    for _dt, _kind, _idx, typ, payload in timeline:
        if typ == "fill":
            _apply_fill_state(state, payload)
        elif typ == "funding":
            _apply_funding_state(state, float(payload.get("cost", 0.0)))
        else:
            marks.update(payload["marks"])
            snap = _build_account_dict(state, initial, marks)
            ts = payload["ts"]
            computed_points[ts] = {
                "ts": ts,
                "equity": snap["equity"],
                "cash": snap["cash"],
                "realized_pnl": snap["realized_pnl"],
                "unrealized_pnl": snap["unrealized_pnl"],
                "fees_paid": snap["fees_paid"],
                "funding_paid": snap["funding_paid"],
            }
    account = _build_account_dict(
        state, initial, marks, funding_events=funding_events
    )
    account["created_at"] = existing_account.get("created_at") or account["created_at"]
    curve = [
        point
        for point in (existing_account.get("equity_curve") or [])
        if isinstance(point, dict) and str(point.get("ts")) not in event_ts
    ]
    curve.extend(computed_points.values())

    def curve_key(item):
        dt, ok = _parse_fill_time(item.get("ts"))
        return (0 if ok else 1, dt or utc_now_dt())

    curve.sort(key=curve_key)
    account["equity_curve"] = curve
    if existing_account.get("broker_snapshot"):
        _adopt_broker_snapshot(account, existing_account["broker_snapshot"])
    _save_account(state_dir, account)
    return account


def sync_account_from_broker(
    state_dir,
    cfg: dict,
    adapter,
    *,
    ts=None,
    marks: dict[str, float] | None = None,
) -> dict:
    """Ingest fills and, for mark-to-market perps, adopt broker equity."""
    mtm = bool(getattr(adapter, "balances_mark_to_market", False))
    snapshot = None
    if mtm:
        quote = str(
            (cfg.get("execution") or {}).get("quote_currency", "USDC")
        ).upper()
        balance = (adapter.get_balances() or {}).get(quote)
        if not isinstance(balance, dict):
            raise AccountError(f"missing broker {quote} balance")
        try:
            free = float(balance["free"])
            total = float(balance["total"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AccountError("invalid broker balance") from exc
        if (
            not all(math.isfinite(v) and v >= 0 for v in (free, total))
            or free > total + 1e-8
        ):
            raise AccountError("invalid broker balance")
        snapshot = {"balance": {"free": free, "total": total}, "positions": {}}
    initial = float(cfg.get("initial_capital", DEFAULT_INITIAL_CAPITAL))
    fills = []
    get_fills = getattr(adapter, "get_fills", None)
    if callable(get_fills):
        try:
            fills = list(get_fills() or [])
        except Exception:  # noqa: BLE001
            if mtm:
                raise
            fills = []
    cutoff_raw = (
        (cfg.get("execution") or {}).get("account_fills_since") if mtm else None
    )
    if cutoff_raw:
        try:
            cutoff = parse_timestamp(str(cutoff_raw))
            fills = [
                f for f in fills
                if parse_timestamp(str(
                    f.get("ts") if isinstance(f, dict) else f.ts
                )) >= cutoff
            ]
        except (TypeError, ValueError, AttributeError) as exc:
            raise AccountError("invalid broker fill baseline timestamp") from exc
    try:
        positions = adapter.get_positions() or {}
    except Exception:  # noqa: BLE001
        if mtm:
            raise
        positions = {}
    # Only after broker reads and timestamp validation succeed do we initialize
    # a new MTM baseline. Existing account epochs retain their baseline.
    if mtm and load_account(state_dir) is None:
        initial = float(snapshot["balance"]["total"])
        cfg["initial_capital"] = initial
        save_config(state_dir, cfg)
    record_fills(state_dir, fills, source="broker", initial_capital=initial)
    merged_marks = dict(marks or {})
    for symbol, pos in positions.items():
        if snapshot is not None:
            snapshot["positions"][str(symbol).upper()] = {
                "quantity": float(pos.quantity),
                "avg_price": float(pos.avg_price),
            }
        try:
            px = adapter.get_market_price(symbol)
        except Exception:  # noqa: BLE001
            px = None
        if px is not None:
            merged_marks[str(symbol).upper()] = float(px)
    existing = load_account(state_dir) or {}
    for symbol in (existing.get("positions") or {}):
        if symbol in merged_marks:
            continue
        try:
            px = adapter.get_market_price(symbol)
        except Exception:  # noqa: BLE001
            px = None
        if px is not None:
            merged_marks[symbol] = float(px)
    mark_ts = ts if ts is not None else utc_now()
    if merged_marks:
        account = mark_account(
            state_dir, merged_marks, ts=mark_ts, initial_capital=initial
        )
    else:
        account = existing or compute_account_from_fills([], initial, {})
    if snapshot is not None:
        _adopt_broker_snapshot(account, snapshot)
        if merged_marks:
            for point in account["equity_curve"]:
                if str(point.get("ts")) == str(mark_ts):
                    point.update(equity=account["equity"], cash=account["cash"])
        _save_account(state_dir, account)
    return account


def account_summary(state_dir, initial_capital: float | None = None) -> dict:
    """Continuous-account performance metrics used by goals and review."""
    account = load_account(state_dir)
    if account is None:
        fills = load_fills(state_dir)
        if fills:
            account = compute_account_from_fills(
                fills,
                float(initial_capital or DEFAULT_INITIAL_CAPITAL),
                {},
            )
        elif initial_capital is not None:
            account = compute_account_from_fills(
                [], float(initial_capital), {}
            )
        else:
            account = compute_account_from_fills([], DEFAULT_INITIAL_CAPITAL, {})
    initial = float(
        initial_capital
        if initial_capital is not None
        else account.get("initial_capital", DEFAULT_INITIAL_CAPITAL)
    )
    equity = float(account.get("equity", initial))
    cash = float(account.get("cash", initial))
    realized = float(account.get("realized_pnl", 0.0))
    unrealized = float(account.get("unrealized_pnl", 0.0))
    fees = float(account.get("fees_paid", 0.0))

    curve: list[tuple] = []
    for point in account.get("equity_curve") or []:
        if not isinstance(point, dict):
            continue
        dt, ok = _parse_fill_time(point.get("ts"))
        if not ok:
            continue
        try:
            eq = float(point.get("equity"))
        except (TypeError, ValueError):
            continue
        curve.append((dt, eq))
    curve.sort(key=lambda item: item[0])

    total_return_pct = (
        (equity / initial - 1.0) * 100.0 if initial > 0 else 0.0
    )
    last_ts = curve[-1][0] if curve else utc_now_dt()
    cutoff = last_ts - timedelta(days=30)
    start_eq = initial
    for dt, eq in curve:
        if dt <= cutoff:
            start_eq = eq
        else:
            break
    return_30d_pct = (
        (equity / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
    )

    peak = initial
    max_dd = 0.0
    for eq in [initial] + [eq for _, eq in curve] + [equity]:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd

    sharpe = 0.0
    if len(curve) >= 3:
        eqs = [eq for _, eq in curve]
        rets = [
            eqs[i] / eqs[i - 1] - 1.0
            for i in range(1, len(eqs))
            if eqs[i - 1] > 0
        ]
        if len(rets) >= 2:
            mean = sum(rets) / len(rets)
            var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
            std = math.sqrt(var)
            deltas = [
                (curve[i][0] - curve[i - 1][0]).total_seconds()
                for i in range(1, len(curve))
            ]
            deltas = [d for d in deltas if d > 0]
            if std > 0 and deltas:
                deltas.sort()
                median = deltas[len(deltas) // 2]
                ppy = 365.25 * 24 * 3600 / median if median > 0 else 365.25
                sharpe = mean / std * math.sqrt(ppy)

    trade_pnls = [float(x) for x in (account.get("trade_pnls") or [])]
    wins = [x for x in trade_pnls if x > 0]
    losses = [x for x in trade_pnls if x <= 0]
    win_rate = (len(wins) / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    profit_factor = None
    if losses:
        profit_factor = sum(wins) / abs(sum(losses))
    net_pnl = equity - initial
    return {
        "fills": int(account.get("fills", 0)),
        "trades": len(trade_pnls),
        "positions": account.get("positions", {}),
        "cash": round(cash, 4),
        "equity": round(equity, 4),
        "final_equity": round(equity, 4),
        "initial_capital": round(initial, 4),
        "net_pnl": round(net_pnl, 4),
        "total_return_pct": round(total_return_pct, 4),
        "return_last_30d_pct": round(return_30d_pct, 4),
        "return_30d_pct": round(return_30d_pct, 4),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 4),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": (
            None if profit_factor is None else round(profit_factor, 3)
        ),
        "total_fees": round(fees, 4),
        "total_funding": round(float(account.get("funding_paid", 0.0)), 4),
        "realized_pnl": round(realized, 4),
        "realized_net_pnl": round(realized - fees, 4),
        "unrealized_pnl": round(unrealized, 4),
        "equity_points": len(curve),
        "updated_at": account.get("updated_at"),
    }
