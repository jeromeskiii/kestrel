from __future__ import annotations

import csv
from datetime import datetime, timedelta

from .config import state_paths, utc_now

FIELDS = [
    "run_id",
    "logged_at",
    "entry_time",
    "exit_time",
    "side",
    "entry_price",
    "exit_price",
    "units",
    "pnl",
    "fees",
    "exit_reason",
]


def _trade_key(entry_time, exit_time, side, entry_price, exit_price, units) -> tuple:
    """Stable trade identity used to keep ledger appends idempotent."""
    return (
        str(entry_time),
        str(exit_time),
        str(side),
        f"{float(entry_price):.6f}",
        f"{float(exit_price):.6f}",
        f"{float(units):.6f}",
    )


def append_trades(state_dir, trades, run_id: str | None = None) -> int:
    """Append closed trades to the ledger, skipping trades already recorded.

    Identity is (entry_time, exit_time, side, entry_price, exit_price, units);
    re-running the same paper/serve window therefore appends nothing. Returns
    the number of rows actually appended.
    """
    if not trades:
        return 0
    p = state_paths(state_dir)["ledger"]
    p.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    for row in load_ledger(state_dir):
        try:
            seen.add(
                _trade_key(
                    row["entry_time"],
                    row["exit_time"],
                    row["side"],
                    row["entry_price"],
                    row["exit_price"],
                    row["units"],
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    new_trades = []
    for tr in trades:
        key = _trade_key(
            tr.entry_time, tr.exit_time, tr.side, tr.entry_price, tr.exit_price, tr.units
        )
        if key in seen:
            continue
        seen.add(key)
        new_trades.append(tr)
    if not new_trades:
        return 0

    run_id = run_id or utc_now()
    new_file = not p.exists()
    logged = utc_now()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for tr in new_trades:
            w.writerow(
                {
                    "run_id": run_id,
                    "logged_at": logged,
                    "entry_time": tr.entry_time,
                    "exit_time": tr.exit_time,
                    "side": tr.side,
                    "entry_price": f"{tr.entry_price:.6f}",
                    "exit_price": f"{tr.exit_price:.6f}",
                    "units": f"{tr.units:.6f}",
                    "pnl": f"{tr.pnl:.4f}",
                    "fees": f"{tr.fees:.4f}",
                    "exit_reason": tr.exit_reason,
                }
            )
    return len(new_trades)


def load_ledger(state_dir) -> list[dict]:
    p = state_paths(state_dir)["ledger"]
    if not p.exists():
        return []
    rows: list[dict] = []
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            for key in ("entry_price", "exit_price", "units", "pnl", "fees"):
                try:
                    row[key] = float(row[key])
                except (KeyError, TypeError, ValueError):
                    pass
            rows.append(row)
    return rows


def ledger_summary(rows: list[dict], initial_capital: float) -> dict:
    summary = {
        "trades": 0,
        "net_pnl": 0.0,
        "total_return_pct": 0.0,
        "return_30d_pct": 0.0,
        "win_rate_pct": 0.0,
        "profit_factor": None,
        "total_fees": 0.0,
        "max_drawdown_pct": 0.0,
    }
    if not rows:
        return summary
    pnls = [float(r.get("pnl", 0.0) or 0.0) for r in rows]
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x <= 0]
    net = sum(pnls)
    summary["trades"] = len(rows)
    summary["net_pnl"] = round(net, 2)
    summary["total_return_pct"] = round(net / initial_capital * 100.0, 2)
    summary["win_rate_pct"] = round(len(wins) / len(rows) * 100.0, 1)
    if losses:
        summary["profit_factor"] = round(sum(wins) / abs(sum(losses)), 3)
    summary["total_fees"] = round(sum(float(r.get("fees", 0.0) or 0.0) for r in rows), 2)

    dated = []
    for r, pnl in zip(rows, pnls):
        try:
            dt = datetime.fromisoformat(str(r.get("exit_time")))
        except ValueError:
            dt = None
        dated.append((dt, pnl))
    with_dt = sorted([x for x in dated if x[0] is not None], key=lambda x: x[0])
    if with_dt:
        cum = 0.0
        peak = 0.0
        max_dd = 0.0
        for _, pnl in with_dt:
            cum += pnl
            if cum > peak:
                peak = cum
            dd = peak - cum
            if dd > max_dd:
                max_dd = dd
        summary["max_drawdown_pct"] = round(max_dd / initial_capital * 100.0, 2)
        last_dt = with_dt[-1][0]
        cutoff = last_dt - timedelta(days=30)
        last30 = sum(pnl for dt, pnl in with_dt if dt > cutoff)
        summary["return_30d_pct"] = round(last30 / initial_capital * 100.0, 2)
    return summary
