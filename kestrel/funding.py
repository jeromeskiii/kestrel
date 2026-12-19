"""Funding-carry research (stdlib only, read-only).

Tests whether perpetual funding payments alone pay for trading costs:

- Fetch Hyperliquid hourly funding and aggregate it into daily bps.
- Signal from a trailing mean of realized daily funding (no lookahead):
  short when funding is positive (shorts receive it), long when negative.
- Simulate close-to-close with per-side costs charged on position changes.
- Report full-sample stats, walk-forward folds, block-bootstrap CIs, cost
  stress, and a cross-asset equal-weight portfolio.
"""

from __future__ import annotations

import csv
import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from .data import Bar
from .research import moving_block_bootstrap, naive_t_stat

HYPERLIQUID_API_URL = "https://api.hyperliquid.xyz"
FUNDING_PAGE_LIMIT = 500

# arm name -> (delta_neutral, signal rule)
FUNDING_ARMS = {
    "always_short": (False, "always_short"),
    "carry_sign": (False, "carry_sign"),
    "carry_short": (False, "carry_short"),
    "carry_short_1bps": (False, "carry_short_1bps"),
    "carry_short_2bps": (False, "carry_short_2bps"),
    "dn_always": (True, "always_short"),
    "dn_sign": (True, "carry_sign"),
    "dn_short": (True, "carry_short"),
    "dn_short_1bps": (True, "carry_short_1bps"),
    "dn_short_2bps": (True, "carry_short_2bps"),
}


def _utc_day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def fetch_hyperliquid_funding(
    symbol: str,
    start_ms: int,
    end_ms: int | None = None,
    *,
    base_url: str | None = None,
    max_requests: int = 500,
    timeout: int = 20,
) -> list[dict]:
    """Fetch hourly Hyperliquid funding rows for `symbol` in [start_ms, end_ms]."""
    end = (
        int(end_ms)
        if end_ms is not None
        else int(datetime.now(timezone.utc).timestamp() * 1000)
    )
    url = (base_url or HYPERLIQUID_API_URL).rstrip("/") + "/info"
    cur = int(start_ms)
    by_time: dict[int, float] = {}
    for _ in range(int(max_requests)):
        if cur > end:
            break
        body = json.dumps(
            {
                "type": "fundingHistory",
                "coin": str(symbol),
                "startTime": cur,
                "endTime": end,
            }
        ).encode()
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw = None
        for attempt in range(8):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 7:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if raw is None:
            break
        if isinstance(raw, dict):
            if raw.get("error"):
                raise RuntimeError(f"hyperliquid: {raw['error']}")
            raw = raw.get("data", raw)
        if not raw:
            break
        newest = cur
        for row in raw:
            if not isinstance(row, dict):
                continue
            t = int(row.get("time") or 0)
            if t <= 0:
                continue
            by_time[t] = float(row.get("fundingRate") or 0.0)
            if t > newest:
                newest = t
        if len(raw) < FUNDING_PAGE_LIMIT:
            break
        if newest <= cur:
            break
        cur = newest + 1
        time.sleep(0.35)
    return [{"time": t, "fundingRate": by_time[t]} for t in sorted(by_time)]


def aggregate_daily_funding(rows: Sequence[dict]) -> dict[str, float]:
    """Sum funding rows per UTC day, converted from decimal rate to bps."""
    totals: dict[str, float] = {}
    for row in rows:
        t = int(row.get("time") or 0)
        if t <= 0:
            continue
        day = _utc_day(t)
        rate = float(row.get("fundingRate") or 0.0) * 10000.0
        totals[day] = totals.get(day, 0.0) + rate
    return {day: round(totals[day], 6) for day in sorted(totals)}


def write_daily_funding(daily: dict[str, float], path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "funding_bps"])
        for day in sorted(daily):
            writer.writerow([day, f"{float(daily[day]):.6f}"])


def load_daily_funding(path) -> dict[str, float]:
    out: dict[str, float] = {}
    with Path(path).open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return out
        for row in reader:
            if not row or not row[0].strip():
                continue
            day = row[0].strip()[:10]
            out[day] = float(row[1])
    return out


def funding_for_bars(bars: Sequence[Bar], daily: dict[str, float]) -> list[float | None]:
    """Align daily funding bps to bars by UTC date (missing days are None)."""
    return [daily.get(bar.ts.strftime("%Y-%m-%d")) for bar in bars]


def trailing_means(values: Sequence[float | None], lookback: int) -> list[float | None]:
    if lookback < 1:
        raise ValueError("lookback must be at least 1")
    out: list[float | None] = [None] * len(values)
    for i in range(lookback - 1, len(values)):
        window = values[i - lookback + 1 : i + 1]
        if any(v is None for v in window):
            continue
        out[i] = sum(float(v) for v in window) / lookback
    return out


def target_position(arm: str, trailing_bps: float | None) -> int:
    """Target signed position: +1 long, -1 short, 0 flat."""
    if trailing_bps is None:
        return 0
    if arm == "always_short":
        return -1
    if arm == "carry_sign":
        if trailing_bps > 0.0:
            return -1
        if trailing_bps < 0.0:
            return 1
        return 0
    if arm == "carry_short":
        return -1 if trailing_bps > 0.0 else 0
    if arm == "carry_short_1bps":
        return -1 if trailing_bps >= 1.0 else 0
    if arm == "carry_short_2bps":
        return -1 if trailing_bps >= 2.0 else 0
    raise ValueError(f"unknown funding arm: {arm!r}")


def simulate_funding_carry(
    bars: Sequence[Bar],
    funding_bps: Sequence[float | None],
    arm: str,
    costs: dict,
    *,
    lookback: int = 7,
    cost_multiple: float = 1.0,
    funding_multiple: float = 1.0,
    delta_neutral: bool = False,
) -> dict:
    """Simulate a carry position with close-to-close returns and daily funding.

    Signal at bar `i` uses funding through day `i` and positions for the return
    from `close[i]` to `close[i+1]`, earning funding of bar `i+1`. Costs (fee +
    slippage per side) are charged on position changes and on final close.

    With `delta_neutral=True`, a spot leg exactly offsets the perp price move
    (spot price proxied by the perp close) and both legs pay costs; only
    funding remains as gross P&L.
    """
    if len(bars) < 2:
        raise ValueError("need at least 2 bars")
    if len(funding_bps) != len(bars):
        raise ValueError("funding_bps must align with bars")
    per_side = (
        float(costs.get("fee_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))
    ) * float(cost_multiple)
    leg_factor = 2.0 if delta_neutral else 1.0
    per_side_eff = per_side * leg_factor
    trail = trailing_means(funding_bps, lookback)

    daily: list[dict] = []
    episodes: list[dict] = []
    current: dict | None = None
    prev_pos = 0

    for i in range(len(bars) - 1):
        trail_i = trail[i]
        if trail_i is None:
            prev_pos = 0
            continue
        pos = target_position(arm, trail_i)
        cost_today = abs(pos - prev_pos) * per_side_eff

        if prev_pos != 0 and pos != prev_pos and current is not None:
            current["cost_bps"] += abs(prev_pos) * per_side_eff
            current["exit_idx"] = i
            current["exit_time"] = bars[i].ts.isoformat()
            current["net_bps"] = (
                current["gross_price_bps"]
                + current["funding_bps"]
                - current["cost_bps"]
            )
            episodes.append(current)
            current = None
        if pos != 0 and pos != prev_pos:
            current = {
                "entry_idx": i,
                "entry_time": bars[i].ts.isoformat(),
                "side": "short" if pos < 0 else "long",
                "position": pos,
                "gross_price_bps": 0.0,
                "funding_bps": 0.0,
                "cost_bps": abs(pos) * per_side_eff,
            }

        prev_close = bars[i].close
        next_close = bars[i + 1].close
        price_ret_bps = (
            (next_close / prev_close - 1.0) * 10000.0 if prev_close > 0 else 0.0
        )
        day_funding = funding_bps[i + 1]
        fund = 0.0 if day_funding is None else float(day_funding)
        gross = 0.0 if delta_neutral else pos * price_ret_bps
        carry = -pos * fund * float(funding_multiple)
        net = gross + carry - cost_today
        daily.append(
            {
                "idx": i + 1,
                "time": bars[i + 1].ts.isoformat(),
                "position": pos,
                "price_bps": round(gross, 6),
                "funding_bps": round(carry, 6),
                "cost_bps": round(cost_today, 6),
                "net_bps": round(net, 6),
            }
        )
        if current is not None:
            current["gross_price_bps"] += gross
            current["funding_bps"] += carry
        prev_pos = pos

    if prev_pos != 0 and current is not None and daily:
        close_cost = abs(prev_pos) * per_side_eff
        daily[-1]["cost_bps"] = round(daily[-1]["cost_bps"] + close_cost, 6)
        daily[-1]["net_bps"] = round(daily[-1]["net_bps"] - close_cost, 6)
        current["cost_bps"] += close_cost
        current["exit_idx"] = len(bars) - 1
        current["exit_time"] = bars[-1].ts.isoformat()
        current["net_bps"] = (
            current["gross_price_bps"] + current["funding_bps"] - current["cost_bps"]
        )
        episodes.append(current)

    return {"daily": daily, "episodes": episodes}


def summarize_returns(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    block_size: int = 20,
) -> dict:
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "days": 0,
            "mean_daily_bps": 0.0,
            "ann_return_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "naive_t": 0.0,
            "boot_t": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci95_low_ann_pct": 0.0,
            "ci95_high_ann_pct": 0.0,
        }
    mean = sum(vals) / n
    if n >= 2:
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    sharpe = mean / std * math.sqrt(365.0) if std > 0.0 else 0.0
    naive_t = mean / std * math.sqrt(n) if std > 0.0 else 0.0
    boot = moving_block_bootstrap(
        vals,
        block_size=min(int(block_size), max(n, 1)),
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "days": n,
        "mean_daily_bps": round(mean, 3),
        "ann_return_pct": round(mean * 365.0 / 100.0, 2),
        "ann_vol_pct": round(std * math.sqrt(365.0) / 100.0, 2),
        "sharpe": round(sharpe, 3),
        "naive_t": round(naive_t, 3),
        "boot_t": round(boot["boot_t"], 3),
        "ci95_low": round(boot["ci95_low"], 3),
        "ci95_high": round(boot["ci95_high"], 3),
        "ci95_low_ann_pct": round(boot["ci95_low"] * 365.0 / 100.0, 2),
        "ci95_high_ann_pct": round(boot["ci95_high"] * 365.0 / 100.0, 2),
    }


def summarize_episodes(episodes: Sequence[dict]) -> dict:
    n = len(episodes)
    if n == 0:
        return {
            "trades": 0,
            "avg_net_bps": 0.0,
            "avg_price_bps": 0.0,
            "avg_funding_bps": 0.0,
            "avg_cost_bps": 0.0,
            "win_rate_pct": 0.0,
            "naive_t": 0.0,
        }
    nets = [float(e["net_bps"]) for e in episodes]
    return {
        "trades": n,
        "avg_net_bps": round(sum(nets) / n, 2),
        "avg_price_bps": round(sum(float(e["gross_price_bps"]) for e in episodes) / n, 2),
        "avg_funding_bps": round(sum(float(e["funding_bps"]) for e in episodes) / n, 2),
        "avg_cost_bps": round(sum(float(e["cost_bps"]) for e in episodes) / n, 2),
        "win_rate_pct": round(sum(1 for v in nets if v > 0.0) / n * 100.0, 1),
        "naive_t": round(naive_t_stat(nets), 3),
    }


def _slice_result(result: dict, pos_start: int, pos_end: int) -> tuple[list[dict], list[dict]]:
    daily = result["daily"][pos_start:pos_end]
    if not daily:
        return [], []
    lo = daily[0]["idx"]
    hi = daily[-1]["idx"] + 1
    episodes = [
        e for e in result["episodes"] if lo <= int(e["entry_idx"]) < hi
    ]
    return daily, episodes


def evaluate_funding_asset(
    name: str,
    bars: Sequence[Bar],
    daily_funding: dict[str, float],
    costs: dict,
    *,
    lookback: int = 7,
    n_folds: int = 4,
    cost_multiples: Sequence[float] = (1.0, 1.5, 2.0),
    funding_multiple: float = 1.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Evaluate every funding arm on one asset, with folds and cost stress."""
    if not cost_multiples:
        raise ValueError("cost_multiples must be non-empty")
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    funding = funding_for_bars(bars, daily_funding)

    arms_out: dict[str, dict] = {}
    raw_base: dict[str, list[dict]] = {}
    base_range: tuple[int, int] | None = None
    for idx, (arm, (delta_neutral, rule)) in enumerate(FUNDING_ARMS.items()):
        res = simulate_funding_carry(
            bars,
            funding,
            rule,
            costs,
            lookback=lookback,
            funding_multiple=funding_multiple,
            delta_neutral=delta_neutral,
        )
        raw_base[arm] = res["daily"]
        n_days = len(res["daily"])
        if n_days == 0:
            arms_out[arm] = {
                "full": summarize_returns([], n_boot=n_boot, seed=seed + idx),
                "episodes": summarize_episodes([]),
                "folds": [],
            }
            continue
        if base_range is None:
            base_range = (0, n_days)
        arms_out[arm] = {
            "full": summarize_returns(
                [d["net_bps"] for d in res["daily"]],
                n_boot=n_boot,
                seed=seed + idx,
            ),
            "episodes": summarize_episodes(res["episodes"]),
            "folds": [],
        }
        # Walk-forward folds over the latest 60% of days with funding coverage.
        first_test = int(n_days * 0.4)
        span = max(1, (n_days - first_test) // max(1, n_folds))
        for k in range(n_folds):
            pos_start = first_test + k * span
            pos_end = n_days if k == n_folds - 1 else min(n_days, pos_start + span)
            if pos_start >= n_days:
                break
            daily_slice, episodes_slice = _slice_result(res, pos_start, pos_end)
            arms_out[arm]["folds"].append(
                {
                    "fold": k,
                    "start": daily_slice[0]["time"] if daily_slice else None,
                    "end": daily_slice[-1]["time"] if daily_slice else None,
                    "returns": summarize_returns(
                        [d["net_bps"] for d in daily_slice],
                        n_boot=n_boot,
                        seed=seed + idx * 100 + k,
                    ),
                    "episodes": summarize_episodes(episodes_slice),
                }
            )

    cost_stress: dict[str, dict] = {}
    raw_stress: dict[str, dict[str, list[dict]]] = {}
    for mult in cost_multiples:
        key = f"{float(mult):g}x"
        raw_stress[key] = {}
        cost_stress[key] = {}
        for idx, (arm, (delta_neutral, rule)) in enumerate(FUNDING_ARMS.items()):
            if float(mult) == 1.0:
                daily = raw_base.get(arm, [])
                res_eps = None
            else:
                res = simulate_funding_carry(
                    bars,
                    funding,
                    rule,
                    costs,
                    lookback=lookback,
                    cost_multiple=float(mult),
                    funding_multiple=funding_multiple,
                    delta_neutral=delta_neutral,
                )
                daily = res["daily"]
                res_eps = res["episodes"]
            raw_stress[key][arm] = daily
            summary = summarize_returns(
                [d["net_bps"] for d in daily],
                n_boot=n_boot,
                seed=seed + idx,
            )
            summary["episodes"] = (
                summarize_episodes(res_eps)
                if res_eps is not None
                else arms_out[arm]["episodes"]
            )
            cost_stress[key][arm] = summary

    return {
        "name": name,
        "bars": len(bars),
        "funding_days": len(daily_funding),
        "lookback": int(lookback),
        "funding_multiple": float(funding_multiple),
        "arms": arms_out,
        "cost_stress": cost_stress,
        "_raw": raw_stress,
    }


def _pooled_daily(
    per_asset_raw: dict[str, dict[str, list[dict]]],
) -> dict[str, dict[str, list[float]]]:
    """Equal-weight portfolio daily net bps per cost key and arm."""
    out: dict[str, dict[str, list[float]]] = {}
    for key, arm_map in next(iter(per_asset_raw.values())).items() if per_asset_raw else []:
        out[key] = {arm: [] for arm in arm_map}
        by_date: dict[str, dict[str, list[float]]] = {arm: {} for arm in arm_map}
        for asset_raw in per_asset_raw.values():
            for arm, daily in asset_raw[key].items():
                for row in daily:
                    day = row["time"][:10]
                    by_date[arm].setdefault(day, []).append(float(row["net_bps"]))
        for arm, date_map in by_date.items():
            for day in sorted(date_map):
                vals = date_map[day]
                out[key][arm].append(sum(vals) / len(vals))
    return out


def run_funding_research(
    datasets: Sequence[tuple[str, Sequence[Bar], dict[str, float]]],
    costs: dict,
    *,
    lookback: int = 7,
    n_folds: int = 4,
    cost_multiples: Sequence[float] = (1.0, 1.5, 2.0),
    funding_multiple: float = 1.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Run funding-carry research across assets and pool an equal-weight book."""
    if not datasets:
        raise ValueError("datasets must be non-empty")
    assets: list[dict] = []
    all_raw: dict[str, dict[str, list[dict]]] = {}
    for idx, (name, bars, daily_funding) in enumerate(datasets):
        res = evaluate_funding_asset(
            name,
            bars,
            daily_funding,
            costs,
            lookback=lookback,
            n_folds=n_folds,
            cost_multiples=cost_multiples,
            funding_multiple=funding_multiple,
            n_boot=n_boot,
            seed=seed + idx * 100,
        )
        all_raw[name] = res.pop("_raw")
        assets.append(res)

    pooled_raw = _pooled_daily(all_raw)
    pooled: dict[str, dict] = {}
    for key, arm_map in pooled_raw.items():
        pooled[key] = {
            arm: summarize_returns(vals, n_boot=n_boot, seed=seed + i)
            for i, (arm, vals) in enumerate(arm_map.items())
        }
    return {
        "lookback": int(lookback),
        "n_folds": int(n_folds),
        "cost_multiples": [float(m) for m in cost_multiples],
        "funding_multiple": float(funding_multiple),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "assets": assets,
        "pooled_equal_weight": pooled,
    }
