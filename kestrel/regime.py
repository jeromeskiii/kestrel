"""Regime-conditioned trend research (stdlib only, read-only).

Tests whether the MA-crossover trend signal only earns in specific realized
volatility regimes (low / mid / high terciles) without lookahead leakage:

- Expanding-window walk-forward folds match `research.py`.
- Within each fold `[te_start, te_end)`, realized-vol tercile cutoffs are fit
  strictly on bars `< te_start` (zero threshold leakage).
- Reports two complementary out-of-sample views:
  1. Causal bar-by-bar trend return attribution by prior-bar vol tercile
     (`low`, `mid`, `high`, `all`) with vol-window block-bootstrap CIs.
  2. Walk-forward entry-gated trade arms via `run_backtest(..., entry_allowed=...)`
     across cost stress multiples (`1x`, `1.5x`, `2x`).
- Pools bucket returns and closed trades across multiple assets (read-only;
  never writes to `state/` or `state-challenger/`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .backtest import _annualized_vols, periods_per_year, run_backtest, sma
from .data import Bar, split_indices
from .research import _percentile, _scaled_costs, moving_block_bootstrap, trade_bps

BUCKETS = ("low", "mid", "high")

REGIME_ARMS: dict[str, frozenset[str]] = {
    "always": frozenset({"low", "mid", "high"}),
    "low_only": frozenset({"low"}),
    "mid_only": frozenset({"mid"}),
    "high_only": frozenset({"high"}),
    "not_high": frozenset({"low", "mid"}),
    "not_low": frozenset({"mid", "high"}),
}


def vol_terciles(vols: Sequence[float | None], end_idx: int) -> tuple[float, float]:
    """Return `(q33, q67)` realized-vol cutoffs using only bars `< end_idx`."""
    train = sorted(float(v) for v in vols[: max(0, int(end_idx))] if v is not None)
    if len(train) < 3:
        raise ValueError("not enough volatility observations in training window")
    return _percentile(train, 1.0 / 3.0), _percentile(train, 2.0 / 3.0)


def classify_vol_bucket(vol: float, q33: float, q67: float) -> str:
    """Classify a realized-vol value into `low`, `mid`, or `high`."""
    v = float(vol)
    if v <= q33:
        return "low"
    if v <= q67:
        return "mid"
    return "high"


def _std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def _summarize_daily_bps(
    values: Sequence[float],
    ppy: float,
    block_size: int,
    n_boot: int,
    seed: int,
) -> dict:
    n = len(values)
    if n == 0:
        return {
            "days": 0,
            "mean_bps": 0.0,
            "ann_pct": 0.0,
            "vol_pct": 0.0,
            "sharpe": 0.0,
            "naive_t": 0.0,
            "boot_t": 0.0,
            "ci95_low_bps": 0.0,
            "ci95_high_bps": 0.0,
        }
    mean_bps = sum(values) / n
    sd_bps = _std(values)
    ann_pct = mean_bps * ppy / 100.0
    vol_pct = sd_bps * math.sqrt(ppy) / 100.0
    sharpe = ann_pct / vol_pct if vol_pct > 0.0 else 0.0
    boot = moving_block_bootstrap(
        values,
        block_size=max(1, min(int(block_size), n)),
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "days": n,
        "mean_bps": round(mean_bps, 3),
        "ann_pct": round(ann_pct, 2),
        "vol_pct": round(vol_pct, 2),
        "sharpe": round(sharpe, 2),
        "naive_t": boot["naive_t"],
        "boot_t": boot["boot_t"],
        "ci95_low_bps": round(boot["ci95_low"], 3),
        "ci95_high_bps": round(boot["ci95_high"], 3),
    }


def _summarize_trade_bps(
    gross: Sequence[float],
    cost: Sequence[float],
    net: Sequence[float],
    n_boot: int,
    seed: int,
) -> dict:
    n = len(net)
    if n == 0:
        return {
            "trades": 0,
            "avg_gross_bps": 0.0,
            "avg_cost_bps": 0.0,
            "avg_net_bps": 0.0,
            "naive_t": 0.0,
            "boot_t": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    boot = moving_block_bootstrap(net, block_size=1, n_boot=n_boot, seed=seed)
    return {
        "trades": n,
        "avg_gross_bps": round(sum(gross) / n, 2),
        "avg_cost_bps": round(sum(cost) / n, 2),
        "avg_net_bps": round(sum(net) / n, 2),
        "naive_t": boot["naive_t"],
        "boot_t": boot["boot_t"],
        "ci95_low": round(boot["ci95_low"], 2),
        "ci95_high": round(boot["ci95_high"], 2),
    }


def _raw_trend_signals(bars: Sequence[Bar], params: dict) -> list[int]:
    """Causal MA-crossover desired side (`-1`, `0`, `+1`) known at `close[t]`."""
    fast_ma = int(params["fast_ma"])
    slow_ma = int(params["slow_ma"])
    min_momentum = float(params.get("min_momentum_pct", 0.0))
    allow_short = bool(params.get("allow_short", False))
    closes = [b.close for b in bars]
    fast = sma(closes, fast_ma)
    slow = sma(closes, slow_ma)
    out = [0] * len(bars)
    for t in range(slow_ma - 1, len(bars)):
        f = fast[t]
        s = slow[t]
        if f is None or s is None or s <= 0.0:
            continue
        gap = abs(f - s) / s
        if gap < min_momentum:
            out[t] = 0
            continue
        trend = 1 if f > s else -1
        out[t] = trend if (trend == 1 or allow_short) else 0
    return out


def _bar_attribution_fold(
    bars: Sequence[Bar],
    signals: Sequence[int],
    vols: Sequence[float | None],
    te_start: int,
    te_end: int,
    q33: float,
    q67: float,
    costs: dict,
    funding_bps_per_day: float,
) -> tuple[dict[str, list[float]], list[float]]:
    """Net close-to-close trend returns (bps) bucketed by prior-bar vol tercile."""
    per_side_bps = float(costs.get("fee_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))
    buckets: dict[str, list[float]] = {b: [] for b in BUCKETS}
    chrono: list[float] = []
    prev_side = signals[te_start - 1] if te_start > 0 else 0
    for t in range(max(1, te_start), te_end):
        rv = vols[t - 1]
        if rv is None:
            continue
        prev_close = bars[t - 1].close
        if prev_close <= 0.0:
            continue
        side = signals[t - 1]
        raw_ret_bps = (bars[t].close / prev_close - 1.0) * 10000.0
        turn = abs(side - prev_side)
        elapsed_days = max(0.0, (bars[t].ts - bars[t - 1].ts).total_seconds() / 86400.0)
        funding_cost = side * float(funding_bps_per_day) * elapsed_days
        net_bps = side * raw_ret_bps - turn * per_side_bps - funding_cost
        bucket = classify_vol_bucket(rv, q33, q67)
        buckets[bucket].append(net_bps)
        chrono.append(net_bps)
        prev_side = side
    return buckets, chrono


def _arm_entry_mask(
    vols: Sequence[float | None],
    te_start: int,
    te_end: int,
    q33: float,
    q67: float,
    allowed: frozenset[str],
) -> list[bool]:
    """Boolean entry mask indexed by signal bar `t` (strictly causal)."""
    mask = [False] * len(vols)
    for t in range(te_start, te_end):
        rv = vols[t]
        if rv is not None and classify_vol_bucket(rv, q33, q67) in allowed:
            mask[t] = True
    return mask


def run_regime_dataset(
    name: str,
    bars: list[Bar],
    params: dict,
    costs: dict,
    *,
    vol_window: int = 20,
    n_folds: int = 4,
    cost_multiples: Sequence[float] = (1.0, 1.5, 2.0),
    funding_bps_per_day: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Run leak-free walk-forward regime-conditioned trend analysis on one dataset."""
    if vol_window < 2:
        raise ValueError("vol_window must be >= 2")
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    n = len(bars)
    first_test = split_indices(n)["validation"][0]
    span = (n - first_test) // n_folds
    if span < 2:
        raise ValueError("not enough bars for the requested folds")

    closes = [b.close for b in bars]
    ppy = periods_per_year(bars)
    vols = _annualized_vols(closes, ppy, int(vol_window))
    signals = _raw_trend_signals(bars, params)

    fold_cutoffs: list[tuple[int, int, float, float]] = []
    pooled_buckets: dict[str, list[float]] = {b: [] for b in BUCKETS}
    pooled_chrono: list[float] = []
    folds_meta: list[dict] = []

    for k in range(n_folds):
        te_start = first_test + k * span
        te_end = n if k == n_folds - 1 else te_start + span
        q33, q67 = vol_terciles(vols, te_start)
        fold_cutoffs.append((te_start, te_end, q33, q67))
        fb, fc = _bar_attribution_fold(
            bars,
            signals,
            vols,
            te_start,
            te_end,
            q33,
            q67,
            costs,
            funding_bps_per_day,
        )
        pooled_chrono.extend(fc)
        fold_bucket_summary = {}
        for b in BUCKETS:
            pooled_buckets[b].extend(fb[b])
            fold_bucket_summary[b] = {
                "days": len(fb[b]),
                "mean_bps": round(sum(fb[b]) / len(fb[b]), 3) if fb[b] else 0.0,
            }
        folds_meta.append(
            {
                "fold": k,
                "train_window": [0, te_start],
                "test_window": [te_start, te_end],
                "q33_ann_vol_pct": round(q33 * 100.0, 2),
                "q67_ann_vol_pct": round(q67 * 100.0, 2),
                "bucket_attribution": fold_bucket_summary,
                "arm_net_bps": {},
            }
        )

    bucket_summary = {
        b: _summarize_daily_bps(
            pooled_buckets[b], ppy, vol_window, n_boot, seed + 101 * (i + 1)
        )
        for i, b in enumerate(BUCKETS)
    }
    bucket_summary["all"] = _summarize_daily_bps(
        pooled_chrono, ppy, vol_window, n_boot, seed + 404
    )

    cost_stress: dict[str, dict] = {}
    raw_trades_by_mult: dict[str, dict[str, tuple[list[float], list[float], list[float]]]] = {}

    for m_idx, mult in enumerate(cost_multiples):
        m_key = f"{float(mult):g}x"
        scaled = {**_scaled_costs(costs, float(mult)), "min_edge_cost_multiple": 0.0}
        scaled_funding = float(funding_bps_per_day) * float(mult)
        pooled_trades: dict[str, tuple[list[float], list[float], list[float]]] = {
            arm: ([], [], []) for arm in REGIME_ARMS
        }
        for k, (te_start, te_end, q33, q67) in enumerate(fold_cutoffs):
            for arm, allowed in REGIME_ARMS.items():
                mask = _arm_entry_mask(vols, te_start, te_end, q33, q67, allowed)
                res = run_backtest(
                    bars,
                    params,
                    scaled,
                    start_idx=te_start,
                    end_idx=te_end,
                    funding_bps_per_day=scaled_funding,
                    entry_allowed=mask,
                )
                g, c, nb = trade_bps(res.trades)
                pooled_trades[arm][0].extend(g)
                pooled_trades[arm][1].extend(c)
                pooled_trades[arm][2].extend(nb)
                if m_idx == 0:
                    folds_meta[k]["arm_net_bps"][arm] = {
                        "trades": len(nb),
                        "avg_net_bps": round(sum(nb) / len(nb), 2) if nb else 0.0,
                    }
        raw_trades_by_mult[m_key] = pooled_trades
        cost_stress[m_key] = {
            arm: _summarize_trade_bps(
                pooled_trades[arm][0],
                pooled_trades[arm][1],
                pooled_trades[arm][2],
                n_boot,
                seed + 1000 * (m_idx + 1) + 17 * (a_idx + 1),
            )
            for a_idx, arm in enumerate(REGIME_ARMS)
        }

    return {
        "name": name,
        "bars": n,
        "ppy": round(ppy, 2),
        "vol_window": int(vol_window),
        "n_folds": int(n_folds),
        "bucket_attribution": bucket_summary,
        "cost_stress": cost_stress,
        "folds": folds_meta,
        "_raw_buckets": pooled_buckets,
        "_raw_chrono": pooled_chrono,
        "_raw_trades": raw_trades_by_mult,
    }


def run_regime_research(
    datasets: Sequence[tuple[str, list[Bar]]],
    params: dict,
    costs: dict,
    *,
    vol_window: int = 20,
    n_folds: int = 4,
    cost_multiples: Sequence[float] = (1.0, 1.5, 2.0),
    funding_bps_per_day: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Run regime-conditioned trend analysis across datasets and pool results."""
    if not datasets:
        raise ValueError("at least one dataset is required")
    assets = []
    pooled_buckets: dict[str, list[float]] = {b: [] for b in BUCKETS}
    pooled_chrono: list[float] = []
    pooled_trades: dict[str, dict[str, tuple[list[float], list[float], list[float]]]] = {
        f"{float(m):g}x": {arm: ([], [], []) for arm in REGIME_ARMS}
        for m in cost_multiples
    }
    avg_ppy = 0.0
    for idx, (name, bars) in enumerate(datasets):
        res = run_regime_dataset(
            name,
            bars,
            params,
            costs,
            vol_window=vol_window,
            n_folds=n_folds,
            cost_multiples=cost_multiples,
            funding_bps_per_day=funding_bps_per_day,
            n_boot=n_boot,
            seed=seed + 10000 * idx,
        )
        avg_ppy += res["ppy"]
        raw_b = res.pop("_raw_buckets")
        for b in BUCKETS:
            pooled_buckets[b].extend(raw_b[b])
        pooled_chrono.extend(res.pop("_raw_chrono"))
        raw_t = res.pop("_raw_trades")
        for m_key, by_arm in raw_t.items():
            for arm, (g, c, nb) in by_arm.items():
                pooled_trades[m_key][arm][0].extend(g)
                pooled_trades[m_key][arm][1].extend(c)
                pooled_trades[m_key][arm][2].extend(nb)
        assets.append(res)

    mean_ppy = avg_ppy / len(datasets)
    pooled_bucket_summary = {
        b: _summarize_daily_bps(
            pooled_buckets[b], mean_ppy, vol_window, n_boot, seed + 50000 + i * 31
        )
        for i, b in enumerate(BUCKETS)
    }
    pooled_bucket_summary["all"] = _summarize_daily_bps(
        pooled_chrono, mean_ppy, vol_window, n_boot, seed + 50404
    )

    pooled_cost_stress = {}
    for m_idx, mult in enumerate(cost_multiples):
        m_key = f"{float(mult):g}x"
        pooled_cost_stress[m_key] = {
            arm: _summarize_trade_bps(
                pooled_trades[m_key][arm][0],
                pooled_trades[m_key][arm][1],
                pooled_trades[m_key][arm][2],
                n_boot,
                seed + 60000 + 1000 * m_idx + 17 * a_idx,
            )
            for a_idx, arm in enumerate(REGIME_ARMS)
        }

    return {
        "vol_window": int(vol_window),
        "n_folds": int(n_folds),
        "cost_multiples": [float(m) for m in cost_multiples],
        "funding_bps_per_day": float(funding_bps_per_day),
        "bootstrap_iters": int(n_boot),
        "seed": int(seed),
        "assets": assets,
        "pooled": {
            "bucket_attribution": pooled_bucket_summary,
            "cost_stress": pooled_cost_stress,
        },
    }
