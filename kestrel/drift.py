"""Regime-drift tracking for a frozen edge model (stdlib only, read-only).

Scores the frozen `costs["edge_model"]` spec against realized signed forward
returns, block by block. A block whose labels all sit inside the frozen fit
window is in-sample; later blocks are out-of-sample and drive the status.
"""

from __future__ import annotations

import math

from .edge_model import gap_forward_pairs

ALERT_T = -2.0
WATCH_T = -1.0
MIN_EFFECTIVE_N = 3.0


def _slope(xs, ys) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var <= 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var


def _block(bars, params, spec, a: int, b: int) -> dict:
    h = int(spec["horizon"])
    xs, ys = gap_forward_pairs(
        bars, int(params["fast_ma"]), int(params["slow_ma"]), h, a, b
    )
    n = len(xs)
    out = {
        "start_idx": a,
        "end_idx": b,
        "start_ts": bars[a].ts.isoformat(),
        "end_ts": bars[b - 1].ts.isoformat(),
        "n": n,
        "in_sample": b <= int(spec["fit_window"][1]),
    }
    # Labels overlap by `horizon` bars, so n pairs carry about n/horizon
    # independent observations. Scaling t by that keeps it from overstating.
    eff_n = n / h
    out["effective_n"] = round(eff_n, 2)
    if n < 2 or eff_n < MIN_EFFECTIVE_N:
        out.update(status="insufficient", mean_realized=None, mean_predicted=None,
                   mean_residual=None, t_effective=None, refit_slope=None)
        return out
    resid = [y - (spec["intercept"] + spec["slope"] * x) for x, y in zip(xs, ys)]
    mean_r = sum(resid) / n
    var = sum((r - mean_r) ** 2 for r in resid) / (n - 1)
    t_eff = mean_r / math.sqrt(var / eff_n) if var > 0.0 else 0.0
    refit = _slope(xs, ys)
    out.update(
        mean_realized=sum(ys) / n,
        mean_predicted=sum(y - r for y, r in zip(ys, resid)) / n,
        mean_residual=mean_r,
        t_effective=round(t_eff, 2),
        refit_slope=refit,
    )
    if t_eff <= ALERT_T:
        out["status"] = "alert"
    elif t_eff <= WATCH_T:
        out["status"] = "watch"
    else:
        out["status"] = "ok"
    return out


def drift_report(bars, params: dict, spec: dict, window: int = 120) -> dict:
    """Block-wise drift of the frozen model, newest block anchored at the last bar.

    Negative residual means the model over-predicted edge, the costly direction
    for a gate that trades only when predicted edge clears cost.
    """
    if window <= int(spec["horizon"]) * 2:
        raise ValueError("window must exceed twice the horizon")
    n = len(bars)
    fit_end = int(spec["fit_window"][1])
    blocks = []
    end = n
    while end - window >= 0:
        blocks.append(_block(bars, params, spec, end - window, end))
        end -= window
    blocks.reverse()
    oos = [b for b in blocks if not b["in_sample"] and b["status"] != "insufficient"]
    if n <= fit_end:
        status = "no_oos_data"
    elif not oos:
        status = "insufficient"
    else:
        status = oos[-1]["status"]
    return {
        "horizon": int(spec["horizon"]),
        "window": int(window),
        "frozen_slope": spec["slope"],
        "frozen_intercept": spec["intercept"],
        "fit_last_bar_ts": spec.get("fit_last_bar_ts"),
        "bars_after_fit": max(0, n - fit_end),
        "status": status,
        "blocks": blocks,
    }
