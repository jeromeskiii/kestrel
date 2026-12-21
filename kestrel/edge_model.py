"""Calibrated expected-edge estimate for the trend signal (stdlib only).

The fast/slow MA gap measures trend strength, not expected return. This module
fits, on a training window only, the average trend-signed forward return over
`horizon` bars as a linear function of that gap. Its prediction is the edge the
cost gate compares with round-trip cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .backtest import run_backtest, sma
from .cost_engine import round_trip_cost_pct
from .data import split_indices

MIN_SAMPLES = 30


@dataclass(frozen=True)
class EdgeModel:
    intercept: float
    slope: float
    horizon: int
    samples: int

    def predict(self, gap: float) -> float:
        return self.intercept + self.slope * gap


def gap_forward_pairs(
    bars,
    fast_ma: int,
    slow_ma: int,
    horizon: int,
    start_idx: int,
    end_idx: int,
) -> tuple[list[float], list[float]]:
    """Build (MA gap, signed forward return) pairs strictly inside [start_idx, end_idx)."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 bar")
    closes = [b.close for b in bars]
    fast = sma(closes, fast_ma)
    slow = sma(closes, slow_ma)
    lo = max(int(start_idx), slow_ma - 1)
    hi = min(int(end_idx), len(bars)) - horizon
    xs: list[float] = []
    ys: list[float] = []
    for t in range(lo, hi):
        f, s = fast[t], slow[t]
        if f is None or s is None or s == 0 or closes[t] <= 0:
            continue
        trend = 1 if f > s else -1
        fwd = closes[t + horizon] / closes[t] - 1.0
        xs.append(abs(f - s) / s)
        ys.append(trend * fwd)
    return xs, ys


def fit_edge_model(
    bars,
    fast_ma: int,
    slow_ma: int,
    horizon: int,
    start_idx: int,
    end_idx: int,
) -> EdgeModel:
    """Fit gap -> signed forward return using only bars in [start_idx, end_idx).

    The target at bar t uses close[t + horizon], so t is limited to
    `end_idx - horizon`. That keeps every label inside the training window and
    stops test-window prices from leaking into the fit.
    """
    xs, ys = gap_forward_pairs(bars, fast_ma, slow_ma, horizon, start_idx, end_idx)
    n = len(xs)
    if n < MIN_SAMPLES:
        raise ValueError(f"edge model needs at least {MIN_SAMPLES} samples, got {n}")
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    slope = 0.0
    if var > 0.0:
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    return EdgeModel(
        intercept=my - slope * mx,
        slope=slope,
        horizon=int(horizon),
        samples=n,
    )

ARMS = {
    "gate_off": (0.0, False),
    "gap_2x": (2.0, False),
    "model_1x": (1.0, True),
    "model_2x": (2.0, True),
}


def _run_arms(bars, params, costs, horizon, train, test, funding_bps_per_day):
    """Fit on `train` only, then run every arm on the `test` window."""
    model = fit_edge_model(
        bars,
        int(params["fast_ma"]),
        int(params["slow_ma"]),
        horizon,
        train[0],
        train[1],
    )
    out = {}
    for name, (multiple, use_model) in ARMS.items():
        res = run_backtest(
            bars,
            params,
            {**costs, "min_edge_cost_multiple": multiple},
            start_idx=test[0],
            end_idx=test[1],
            funding_bps_per_day=funding_bps_per_day,
            edge_model=model if use_model else None,
        )
        m = res.metrics
        out[name] = {
            "trades": m["trades"],
            "total_return_pct": m["total_return_pct"],
            "sharpe": m["sharpe"],
            "avg_gross_bps": m["avg_gross_bps"],
            "avg_cost_bps": m["avg_cost_bps"],
            "avg_net_bps": m["avg_net_bps"],
        }
    return {
        "model_slope": model.slope,
        "model_intercept": model.intercept,
        "model_samples": model.samples,
        "arms": out,
    }


def _weighted(fold: dict, arm: str, key: str) -> float:
    a = fold["arms"][arm]
    return a[key] * a["trades"]


def walk_forward_edge_gate(
    bars,
    params: dict,
    costs: dict,
    horizon: int,
    n_folds: int = 4,
    funding_bps_per_day: float = 0.0,
) -> dict:
    """Expanding-window walk-forward: each fold fits on the past, tests on the next block.

    The first fold's train window ends at the usual 60% split. Test blocks are
    consecutive and non-overlapping, so every bar is out-of-sample exactly once.
    Pooled numbers are trade-weighted, not per-fold averages.
    """
    n = len(bars)
    first_test = split_indices(n)["validation"][0]
    span = (n - first_test) // n_folds
    if span < 1:
        raise ValueError("not enough bars for the requested folds")
    folds = []
    for k in range(n_folds):
        te_start = first_test + k * span
        te_end = n if k == n_folds - 1 else te_start + span
        fold = _run_arms(
            bars,
            params,
            costs,
            horizon,
            (0, te_start),
            (te_start, te_end),
            funding_bps_per_day,
        )
        fold["test_window"] = [te_start, te_end]
        folds.append(fold)
    pooled = {}
    for name in ARMS:
        trades = sum(f["arms"][name]["trades"] for f in folds)
        net = sum(_weighted(f, name, "avg_net_bps") for f in folds)
        gross = sum(_weighted(f, name, "avg_gross_bps") for f in folds)
        pooled[name] = {
            "trades": trades,
            "avg_gross_bps": round(gross / trades, 2) if trades else 0.0,
            "avg_net_bps": round(net / trades, 2) if trades else 0.0,
        }
    return {"horizon": int(horizon), "folds": folds, "pooled": pooled}


def validate_edge_registration(
    bars, params: dict, spec: dict, costs: dict, funding_bps_per_day: float = 0.0
) -> None:
    """Refuse non-increasing models or gates requiring extrapolation beyond fitted gaps.

    This is an operational viability check, not evidence of profitable trading.
    A positive slope alone is insufficient: the gate must be reachable somewhere
    in the observed fitting range, using the same one-day costs as live entries.
    """
    intercept, slope = float(spec["intercept"]), float(spec["slope"])
    multiple = float(costs.get("min_edge_cost_multiple", 0.0))
    if not all(math.isfinite(v) for v in (intercept, slope, multiple)):
        raise ValueError("edge coefficients and cost multiple must be finite")
    if slope <= 0.0:
        raise ValueError(f"edge model slope must be positive, got {slope:g}")
    if multiple < 0.0:
        raise ValueError("cost multiple must be nonnegative")
    threshold = multiple * round_trip_cost_pct(costs, funding_bps_per_day)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("cost-gate threshold must be finite and nonnegative")
    gaps, _ = gap_forward_pairs(
        bars, int(params["fast_ma"]), int(params["slow_ma"]),
        int(spec["horizon"]), 0, len(bars),
    )
    if not gaps:
        raise ValueError("no fitted gaps available to check cost-gate viability")
    best_edge = intercept + slope * max(gaps)
    if not math.isfinite(best_edge):
        raise ValueError("predicted edge must be finite")
    if multiple > 0.0 and best_edge < threshold:
        raise ValueError(
            f"cost gate unreachable within fitted gap range: maximum predicted edge "
            f"{best_edge * 1e4:.2f} bps < threshold {threshold * 1e4:.2f} bps"
        )


def freeze_edge_spec(bars, params: dict, horizon: int) -> dict:
    """Fit once on every bar available now and return a spec to store in config.

    Used at registration. Later bars are never in the fit, so forward results
    from the challenger are out-of-sample by construction.
    """
    n = len(bars)
    model = fit_edge_model(
        bars,
        int(params["fast_ma"]),
        int(params["slow_ma"]),
        horizon,
        0,
        n,
    )
    return {
        "horizon": int(horizon),
        "intercept": model.intercept,
        "slope": model.slope,
        "samples": model.samples,
        "fit_window": [0, n],
        "fit_last_bar_ts": bars[-1].ts.isoformat(),
    }
