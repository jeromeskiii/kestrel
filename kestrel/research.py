"""Parallel offline research pipeline (stdlib only, read-only).

Runs alongside the frozen paper challenger without touching `state/` or
`state-challenger/`. Evaluates strategies across:
- expanding-window walk-forward folds (per-trade net bps, zero label leakage)
- multiple assets (independent runs plus cross-asset pooled summary)
- cost stress multiples (fees, slippage, and funding scaled together)
- moving-block bootstrap for overlapping-horizon edge-model slopes and OOS trades
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from .backtest import run_backtest
from .data import split_indices
from .edge_model import ARMS, MIN_SAMPLES, fit_edge_model, gap_forward_pairs


def trade_bps(trades) -> tuple[list[float], list[float], list[float]]:
    """Return (gross_bps, cost_bps, net_bps) per closed trade with positive notional."""
    gross: list[float] = []
    cost: list[float] = []
    net: list[float] = []
    for t in trades:
        notional = abs(float(t.units) * float(t.entry_price))
        if notional <= 0.0:
            continue
        fees = float(t.fees)
        funding = float(getattr(t, "funding", 0.0) or 0.0)
        gross.append(float(t.gross_pnl) / notional * 10000.0)
        cost.append((fees + funding) / notional * 10000.0)
        net.append(float(t.pnl) / notional * 10000.0)
    return gross, cost, net


def _ols_slope_and_naive_se(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    n = len(xs)
    if n < 3:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        sxx += dx * dx
        sxy += dx * (y - my)
    if sxx <= 0.0:
        return 0.0, 0.0, 0.0
    slope = sxy / sxx
    intercept = my - slope * mx
    rss = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    se = math.sqrt((rss / (n - 2)) / sxx)
    t_stat = slope / se if se > 0.0 else 0.0
    return slope, se, t_stat


def naive_t_stat(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    if var <= 0.0:
        return 0.0
    return mean / math.sqrt(var / n)


def _sample_block_indices(rng: random.Random, n: int, block_size: int) -> list[int]:
    """Circular moving-block sample of length `n`."""
    b = max(1, min(int(block_size), n))
    idx: list[int] = []
    while len(idx) < n:
        start = rng.randrange(n)
        for off in range(b):
            idx.append((start + off) % n)
            if len(idx) >= n:
                break
    return idx


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def moving_block_bootstrap(
    values: Sequence[float],
    block_size: int = 1,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Estimate mean SE and 95% percentile CI via circular moving-block bootstrap."""
    vals = [float(v) for v in values]
    n = len(vals)
    eff_block = max(1, min(int(block_size), max(n, 1)))
    if n == 0:
        return {
            "n": 0,
            "block_size": eff_block,
            "n_boot": 0,
            "mean": 0.0,
            "naive_se": 0.0,
            "naive_t": 0.0,
            "boot_se": 0.0,
            "boot_t": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    mean = sum(vals) / n
    naive_se = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1) / n) if n >= 2 else 0.0
    naive_t = mean / naive_se if naive_se > 0.0 else 0.0
    if n < 2 or n_boot <= 0:
        return {
            "n": n,
            "block_size": eff_block,
            "n_boot": 0,
            "mean": round(mean, 4),
            "naive_se": round(naive_se, 4),
            "naive_t": round(naive_t, 4),
            "boot_se": 0.0,
            "boot_t": 0.0,
            "ci95_low": round(mean, 4),
            "ci95_high": round(mean, 4),
        }
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        idx = _sample_block_indices(rng, n, eff_block)
        means.append(sum(vals[i] for i in idx) / n)
    means.sort()
    boot_se = _std(means)
    boot_t = mean / boot_se if boot_se > 0.0 else 0.0
    return {
        "n": n,
        "block_size": eff_block,
        "n_boot": int(n_boot),
        "mean": round(mean, 4),
        "naive_se": round(naive_se, 4),
        "naive_t": round(naive_t, 4),
        "boot_se": round(boot_se, 4),
        "boot_t": round(boot_t, 4),
        "ci95_low": round(_percentile(means, 0.025), 4),
        "ci95_high": round(_percentile(means, 0.975), 4),
    }


def slope_block_bootstrap(
    bars,
    fast_ma: int,
    slow_ma: int,
    horizon: int,
    start_idx: int = 0,
    end_idx: int | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compare naive OLS SE/t with horizon-matched moving-block bootstrap for the slope."""
    hi = len(bars) if end_idx is None else int(end_idx)
    xs, ys = gap_forward_pairs(bars, fast_ma, slow_ma, horizon, start_idx, hi)
    n = len(xs)
    if n < MIN_SAMPLES:
        raise ValueError(f"slope bootstrap needs at least {MIN_SAMPLES} samples, got {n}")
    slope, naive_se, naive_t = _ols_slope_and_naive_se(xs, ys)
    block_size = max(1, min(int(horizon), n))
    rng = random.Random(seed)
    boot_slopes: list[float] = []
    for _ in range(n_boot):
        idx = _sample_block_indices(rng, n, block_size)
        bx = [xs[i] for i in idx]
        by = [ys[i] for i in idx]
        s, _, _ = _ols_slope_and_naive_se(bx, by)
        boot_slopes.append(s)
    boot_slopes.sort()
    boot_se = _std(boot_slopes)
    boot_t = slope / boot_se if boot_se > 0.0 else 0.0
    ci_low = _percentile(boot_slopes, 0.025)
    ci_high = _percentile(boot_slopes, 0.975)
    return {
        "samples": n,
        "horizon": int(horizon),
        "block_size": block_size,
        "n_boot": int(n_boot),
        "slope": round(slope, 6),
        "naive_se": round(naive_se, 6),
        "naive_t": round(naive_t, 4),
        "boot_se": round(boot_se, 6),
        "boot_t": round(boot_t, 4),
        "ci95_low": round(ci_low, 6),
        "ci95_high": round(ci_high, 6),
        "spans_zero": ci_low <= 0.0 <= ci_high,
    }


def _scaled_costs(costs: dict, multiple: float) -> dict:
    m = float(multiple)
    return {
        **costs,
        "fee_bps": float(costs.get("fee_bps", 0.0)) * m,
        "slippage_bps": float(costs.get("slippage_bps", 0.0)) * m,
    }


def _run_walk_forward_trades(
    bars,
    params: dict,
    costs: dict,
    horizon: int,
    n_folds: int,
    funding_bps_per_day: float,
) -> tuple[list[dict], dict[str, tuple[list[float], list[float], list[float]]]]:
    """Expanding-window walk-forward returning per-fold metadata and pooled trade bps."""
    n = len(bars)
    first_test = split_indices(n)["validation"][0]
    span = (n - first_test) // n_folds
    if span < 1:
        raise ValueError("not enough bars for the requested folds")
    pooled: dict[str, tuple[list[float], list[float], list[float]]] = {
        name: ([], [], []) for name in ARMS
    }
    folds: list[dict] = []
    for k in range(n_folds):
        te_start = first_test + k * span
        te_end = n if k == n_folds - 1 else te_start + span
        model = fit_edge_model(
            bars,
            int(params["fast_ma"]),
            int(params["slow_ma"]),
            horizon,
            0,
            te_start,
        )
        fold_arms: dict[str, dict] = {}
        for name, (multiple, use_model) in ARMS.items():
            res = run_backtest(
                bars,
                params,
                {**costs, "min_edge_cost_multiple": multiple},
                start_idx=te_start,
                end_idx=te_end,
                funding_bps_per_day=funding_bps_per_day,
                edge_model=model if use_model else None,
            )
            g, c, nb = trade_bps(res.trades)
            pooled[name][0].extend(g)
            pooled[name][1].extend(c)
            pooled[name][2].extend(nb)
            fold_arms[name] = {
                "trades": len(nb),
                "avg_gross_bps": round(sum(g) / len(g), 2) if g else 0.0,
                "avg_cost_bps": round(sum(c) / len(c), 2) if c else 0.0,
                "avg_net_bps": round(sum(nb) / len(nb), 2) if nb else 0.0,
                "total_return_pct": res.metrics["total_return_pct"],
            }
        folds.append(
            {
                "fold": k,
                "train_window": [0, te_start],
                "test_window": [te_start, te_end],
                "model_slope": round(model.slope, 6),
                "model_intercept": round(model.intercept, 6),
                "model_samples": model.samples,
                "arms": fold_arms,
            }
        )
    return folds, pooled


def _summarize_bps(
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
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    boot = moving_block_bootstrap(net, block_size=1, n_boot=n_boot, seed=seed)
    return {
        "trades": n,
        "avg_gross_bps": round(sum(gross) / n, 2),
        "avg_cost_bps": round(sum(cost) / n, 2),
        "avg_net_bps": round(sum(net) / n, 2),
        "naive_t": round(naive_t_stat(net), 4),
        "ci95_low": round(boot["ci95_low"], 2),
        "ci95_high": round(boot["ci95_high"], 2),
    }


def evaluate_dataset(
    name: str,
    bars,
    params: dict,
    costs: dict,
    horizon: int = 20,
    n_folds: int = 4,
    cost_multiples: Sequence[float] = (1.0, 1.5, 2.0),
    funding_bps_per_day: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Run slope bootstrap, walk-forward, and cost stress on one dataset."""
    if not cost_multiples:
        raise ValueError("cost_multiples must be non-empty")
    slope_boot = slope_block_bootstrap(
        bars,
        int(params["fast_ma"]),
        int(params["slow_ma"]),
        horizon,
        n_boot=n_boot,
        seed=seed,
    )
    folds, base_pooled = _run_walk_forward_trades(
        bars,
        params,
        costs,
        horizon,
        n_folds,
        funding_bps_per_day,
    )
    wf_pooled = {
        arm: _summarize_bps(*base_pooled[arm], n_boot=n_boot, seed=seed + i)
        for i, arm in enumerate(ARMS)
    }
    cost_stress: dict[str, dict] = {}
    stress_raw: dict[str, dict[str, tuple[list[float], list[float], list[float]]]] = {}
    for mult in cost_multiples:
        key = f"{float(mult):g}x"
        if float(mult) == 1.0:
            pooled = base_pooled
        else:
            _, pooled = _run_walk_forward_trades(
                bars,
                params,
                _scaled_costs(costs, mult),
                horizon,
                n_folds,
                funding_bps_per_day * float(mult),
            )
        stress_raw[key] = pooled
        cost_stress[key] = {
            arm: _summarize_bps(*pooled[arm], n_boot=n_boot, seed=seed + i)
            for i, arm in enumerate(ARMS)
        }
    return {
        "name": name,
        "bars": len(bars),
        "slope_bootstrap": slope_boot,
        "walk_forward": {"folds": folds, "pooled": wf_pooled},
        "cost_stress": cost_stress,
        "_raw_stress": stress_raw,
    }


def run_research_pipeline(
    datasets: Sequence[tuple[str, list]],
    params: dict,
    costs: dict,
    horizon: int = 20,
    n_folds: int = 4,
    cost_multiples: Sequence[float] = (1.0, 1.5, 2.0),
    funding_bps_per_day: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Run `evaluate_dataset` across assets and pool out-of-sample trade stats."""
    if not datasets:
        raise ValueError("datasets must be non-empty")
    per_asset: list[dict] = []
    cross_raw: dict[str, dict[str, tuple[list[float], list[float], list[float]]]] = {
        f"{float(m):g}x": {arm: ([], [], []) for arm in ARMS} for m in cost_multiples
    }
    for idx, (name, bars) in enumerate(datasets):
        res = evaluate_dataset(
            name,
            bars,
            params,
            costs,
            horizon=horizon,
            n_folds=n_folds,
            cost_multiples=cost_multiples,
            funding_bps_per_day=funding_bps_per_day,
            n_boot=n_boot,
            seed=seed + idx * 100,
        )
        raw = res.pop("_raw_stress")
        for key, arm_map in raw.items():
            for arm, (g, c, nb) in arm_map.items():
                cross_raw[key][arm][0].extend(g)
                cross_raw[key][arm][1].extend(c)
                cross_raw[key][arm][2].extend(nb)
        per_asset.append(res)

    pooled_cost_stress = {
        key: {
            arm: _summarize_bps(*cross_raw[key][arm], n_boot=n_boot, seed=seed + i)
            for i, arm in enumerate(ARMS)
        }
        for key in cross_raw
    }
    return {
        "horizon": int(horizon),
        "n_folds": int(n_folds),
        "cost_multiples": [float(m) for m in cost_multiples],
        "n_boot": int(n_boot),
        "seed": int(seed),
        "assets": per_asset,
        "pooled_cost_stress": pooled_cost_stress,
    }
