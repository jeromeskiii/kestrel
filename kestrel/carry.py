"""Forward paper tracking for a delta-neutral funding-carry challenger.

Research found no validated trend edge but a persistent funding-carry signal:
delta-neutral (short perp + long spot) collects funding with near-zero price
exposure. This module freezes a registration and tracks that challenger
forward, day by day, from the day after the registered funding data.

Scope: paper only. P&L is funding income on the perp leg minus two-leg spread
costs on position changes; the spot leg is assumed to offset the perp price
move exactly (basis risk is not modelled).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

from .config import append_jsonl, load_config, state_paths, utc_now
from .funding import (
    load_daily_funding,
    target_position,
    trailing_means,
)

CARRY_CHECKPOINTS = [30, 90, 180]
PROMOTE_T = 2.2
COST_STRESS_MULTIPLE = 2.0


def carry_cfg(cfg: dict) -> dict:
    raw = cfg.get("carry")
    if not isinstance(raw, dict):
        raise ValueError("config has no carry block; run `carry-register` first")
    return {
        "symbol": str(raw.get("symbol", "BTC")).upper(),
        "funding_csv": str(raw.get("funding_csv") or ""),
        "arm": str(raw.get("arm", "dn_always")),
        "lookback": int(raw.get("lookback", 7)),
        "funding_multiple": float(raw.get("funding_multiple", 1.0)),
        "start_date": str(raw["start_date"]),
    }


def _per_side_two_leg_bps(cfg: dict, cost_multiple: float) -> float:
    costs = cfg.get("costs", {}) or {}
    per_side = float(costs.get("fee_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))
    # Two legs (perp + spot), each paying fee + slippage per side.
    return 2.0 * per_side * float(cost_multiple)


def _signal_arm(arm: str) -> str:
    if not arm.startswith("dn_"):
        return arm
    stripped = arm[3:]
    return "always_short" if stripped == "always" else stripped


def load_carry_rows(state_dir) -> list[dict]:
    p = state_paths(state_dir)["state"] / "carry.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _daily_pnl(
    days: list[str],
    daily: dict[str, float],
    arm: str,
    lookback: int,
    funding_multiple: float,
    cost_bps: float,
    start_date: str,
) -> list[dict]:
    values = [daily.get(d) for d in days]
    trail = trailing_means(values, lookback)
    signal_arm = _signal_arm(arm)
    rows: list[dict] = []
    prev_pos = 0
    for idx, day in enumerate(days):
        if day < start_date or idx == 0:
            continue
        fund = daily.get(day)
        if fund is None:
            continue
        pos = target_position(signal_arm, trail[idx - 1])
        cost = abs(pos - prev_pos) * cost_bps
        carry = -pos * float(fund) * float(funding_multiple)
        rows.append(
            {
                "date": day,
                "position": pos,
                "funding_bps": round(float(fund), 6),
                "gross_bps": round(carry, 6),
                "cost_bps": round(cost, 6),
                "net_bps": round(carry - cost, 6),
            }
        )
        prev_pos = pos
    return rows


def advance_carry(state_dir) -> dict:
    """Append newly observed days to state/carry.jsonl (idempotent)."""
    cfg = load_config(state_dir)
    c = carry_cfg(cfg)
    funding_path = c["funding_csv"]
    if not funding_path:
        raise ValueError("carry.funding_csv is not set")
    daily = load_daily_funding(funding_path)
    days = sorted(daily)
    existing = load_carry_rows(state_dir)
    last_day = existing[-1]["date"] if existing else None
    cum = float(existing[-1]["cum_net_bps"]) if existing else 0.0

    cost_bps = _per_side_two_leg_bps(cfg, 1.0)
    computed = _daily_pnl(
        days,
        daily,
        c["arm"],
        c["lookback"],
        c["funding_multiple"],
        cost_bps,
        c["start_date"],
    )
    # Positions and costs on a forward day depend only on prior funding, so the
    # regenerated rows are a superset of the persisted prefix; append the tail.
    appended = 0
    for row in computed:
        if last_day is not None and row["date"] <= last_day:
            continue
        net = float(row["gross_bps"]) - float(row["cost_bps"])
        cum += net
        entry = {
            "date": row["date"],
            "position": row["position"],
            "funding_bps": row["funding_bps"],
            "gross_bps": row["gross_bps"],
            "cost_bps": row["cost_bps"],
            "net_bps": round(net, 6),
            "cum_net_bps": round(cum, 6),
            "logged_at": utc_now(),
        }
        append_jsonl(state_paths(state_dir)["state"] / "carry.jsonl", entry)
        appended += 1
    return {
        "appended": appended,
        "days": len(existing) + appended,
        "cum_net_bps": round(cum, 6),
    }


def summarize_carry(rows: list[dict]) -> dict:
    nets = [float(r["net_bps"]) for r in rows]
    n = len(nets)
    if n == 0:
        return {
            "days": 0,
            "mean_net_bps": 0.0,
            "t": 0.0,
            "cum_net_bps": 0.0,
            "ann_pct": 0.0,
            "cost_stress_mean_bps": 0.0,
            "cost_stress_cum_bps": 0.0,
        }
    mean = sum(nets) / n
    var = sum((x - mean) ** 2 for x in nets) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    t = mean / se if se > 0 else 0.0
    stressed = [
        float(r["gross_bps"]) - COST_STRESS_MULTIPLE * float(r["cost_bps"])
        for r in rows
    ]
    stress_mean = sum(stressed) / n
    return {
        "days": n,
        "mean_net_bps": round(mean, 6),
        "t": round(t, 4),
        "cum_net_bps": round(sum(nets), 6),
        "ann_pct": round(mean * 365.0 / 100.0, 4),
        "cost_stress_mean_bps": round(stress_mean, 6),
        "cost_stress_cum_bps": round(sum(stressed), 6),
    }


def carry_verdict(summary: dict) -> dict:
    """Apply the frozen PREREG decision rules to the forward summary."""
    n = int(summary["days"])
    cum = float(summary["cum_net_bps"])
    mean = float(summary["mean_net_bps"])
    stress_mean = float(summary["cost_stress_mean_bps"])
    t = float(summary["t"])
    if n < CARRY_CHECKPOINTS[0]:
        return {
            "verdict": "pending",
            "reason": f"{n}/{CARRY_CHECKPOINTS[0]} days to first checkpoint",
        }
    if cum < 0:
        return {
            "verdict": "retire",
            "reason": f"futility stop: cumulative net {cum:.2f} bps < 0",
        }
    promote = mean > 0 and stress_mean > 0 and t >= PROMOTE_T
    if n >= CARRY_CHECKPOINTS[-1]:
        return {
            "verdict": "promote" if promote else "retire",
            "reason": (
                f"final checkpoint day {n}: mean={mean:.4f} bps "
                f"stress_mean={stress_mean:.4f} t={t:.2f} (need t>={PROMOTE_T})"
            ),
        }
    if promote and n >= CARRY_CHECKPOINTS[1]:
        return {
            "verdict": "promote",
            "reason": f"day {n}: t={t:.2f} >= {PROMOTE_T}, mean and cost-stress > 0",
        }
    return {
        "verdict": "pending",
        "reason": (
            f"day {n}: mean={mean:.4f} bps stress_mean={stress_mean:.4f} "
            f"t={t:.2f} (need t>={PROMOTE_T} at a checkpoint)"
        ),
    }


def register_carry(
    champion_state_dir,
    challenger_dir,
    *,
    name: str,
    arm: str = "dn_always",
    funding_csv: str | None = None,
    lookback: int = 7,
    funding_multiple: float = 1.0,
    start_date: str | None = None,
) -> dict:
    """Freeze a delta-neutral carry challenger and write PREREG.json."""
    dest = Path(challenger_dir)
    if (dest / "config.json").exists():
        raise ValueError(f"{dest} is already registered; registrations never overwritten")
    champion = load_config(champion_state_dir)
    symbol = str(champion.get("data", {}).get("symbol", "BTC")).upper()
    source_funding = Path(
        funding_csv or f"data/funding_{symbol.lower()}.csv"
    )
    if not source_funding.exists():
        raise ValueError(f"funding CSV not found: {source_funding}")
    daily = load_daily_funding(source_funding)
    days = sorted(daily)
    if not days:
        raise ValueError(f"funding CSV has no days: {source_funding}")
    if start_date is None:
        # First counted day is the first funding day not in the snapshot.
        from datetime import date, timedelta

        last = date.fromisoformat(days[-1])
        start_date = (last + timedelta(days=1)).isoformat()

    dest.mkdir(parents=True, exist_ok=True)
    snapshot = dest / "funding.csv"
    shutil.copyfile(source_funding, snapshot)

    cfg = json.loads(json.dumps(champion))
    cfg["mode"] = "read_only"
    cfg["execution"]["broker"] = "paper"
    cfg["carry"] = {
        "symbol": symbol,
        "funding_csv": str(source_funding),
        "arm": arm,
        "lookback": int(lookback),
        "funding_multiple": float(funding_multiple),
        "start_date": start_date,
        "registered_at": utc_now(),
    }
    from .config import save_config

    save_config(dest, cfg)

    prereg = {
        "name": name,
        "registered_at": utc_now(),
        "symbol": symbol,
        "arm": arm,
        "lookback": int(lookback),
        "funding_multiple": float(funding_multiple),
        "forward_start_date": start_date,
        "funding_snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "funding_snapshot_days": len(days),
        "funding_snapshot_last_day": days[-1],
        "costs": {
            "fee_bps": float((champion.get("costs") or {}).get("fee_bps", 0.0)),
            "slippage_bps": float(
                (champion.get("costs") or {}).get("slippage_bps", 0.0)
            ),
            "legs": 2,
        },
        "paper_only": True,
        "spot_leg_assumption": (
            "long spot leg offsets the short perp price move exactly; "
            "basis risk, exchange risk and funding-regime shifts are not modelled"
        ),
        "comparison_arm": "same forward days at 2x spread costs (cost stress)",
        "decision_rules": {
            "checkpoints_days": CARRY_CHECKPOINTS,
            "kill_if": "at any checkpoint with cumulative net bps < 0 -> retire",
            "promote_if": (
                f"at checkpoint day {CARRY_CHECKPOINTS[1]} or "
                f"{CARRY_CHECKPOINTS[-1]}: mean daily net bps > 0, "
                f"2x cost-stress mean > 0, and t >= {PROMOTE_T} (two-sided)"
            ),
            "extend_if": (
                f"at day {CARRY_CHECKPOINTS[0]} with cumulative net >= 0 -> "
                f"continue to {CARRY_CHECKPOINTS[1]}; at day "
                f"{CARRY_CHECKPOINTS[1]} with positive mean but t < {PROMOTE_T} "
                f"-> continue to {CARRY_CHECKPOINTS[-1]}; no further extension"
            ),
            "no_interim_peeking": (
                "no promote/retire judgment except at the fixed checkpoints "
                f"{CARRY_CHECKPOINTS}; interim stats may be logged only"
            ),
            "frozen": (
                "no rule changes after the first tracked day; amendments only "
                "before it, each logged in amendments"
            ),
        },
        "amendments": [],
    }
    from .config import atomic_write_text

    atomic_write_text(dest / "PREREG.json", json.dumps(prereg, indent=2) + "\n")
    return prereg
