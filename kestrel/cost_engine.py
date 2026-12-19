"""Execution cost engine: refuse entries whose edge cannot cover trading costs.

Backtests and live fills already charge fees and slippage. This module turns
that cost into a gate: a new entry is allowed only when the signal's edge
clears the expected round-trip cost by `costs.min_edge_cost_multiple`. A
multiple of 0 (the default) disables the gate and leaves behaviour unchanged.
"""

from __future__ import annotations


def round_trip_cost_pct(
    costs: dict, funding_bps_per_day: float = 0.0, hold_days: float = 1.0
) -> float:
    """Expected round-trip cost as a fraction of notional.

    Fees and slippage are paid on entry and again on exit. Funding is charged
    per day while held. Negative funding is not credited here: the gate must
    not count on income it may not receive.
    """
    per_side_bps = float(costs.get("fee_bps", 0.0)) + float(
        costs.get("slippage_bps", 0.0)
    )
    funding = max(0.0, float(funding_bps_per_day)) * max(0.0, float(hold_days))
    return (2.0 * per_side_bps + funding) / 10000.0


def edge_for_gap(costs: dict, gap: float, model=None) -> float:
    """Expected edge the gate should compare with cost.

    Precedence: an explicit fitted model passed in, then a frozen spec stored in
    `costs["edge_model"]` (used by the pre-registered challenger), then the MA
    gap itself. Backtest and live share this so they cannot disagree.
    """
    if model is not None:
        return float(model.predict(gap))
    spec = costs.get("edge_model")
    if spec:
        return float(spec["intercept"]) + float(spec["slope"]) * float(gap)
    return float(gap)


def min_edge_cost_multiple(costs: dict) -> float:
    return max(0.0, float(costs.get("min_edge_cost_multiple", 0.0) or 0.0))


def entry_passes_cost_gate(
    edge_pct: float,
    costs: dict,
    funding_bps_per_day: float = 0.0,
    hold_days: float = 1.0,
) -> bool:
    """True when `edge_pct` (fraction) clears the multiple of round-trip cost.

    The gate is off unless `min_edge_cost_multiple` is positive. Below a
    cost-covering edge, a trade is expected to lose money after costs even if
    the signal is directionally right.
    """
    multiple = min_edge_cost_multiple(costs)
    if multiple <= 0.0:
        return True
    return float(edge_pct) >= multiple * round_trip_cost_pct(
        costs, funding_bps_per_day, hold_days
    )


def cost_summary(trades) -> dict:
    """Gross vs net P&L across closed trades, with per-trade bps averages.

    `gross_pnl` excludes fees and funding but includes slippage, because
    slippage is already in the fill price. Bps are relative to entry notional.
    """
    n = len(trades)
    out = {
        "gross_pnl_total": 0.0,
        "net_pnl_total": 0.0,
        "avg_gross_bps": 0.0,
        "avg_cost_bps": 0.0,
        "avg_net_bps": 0.0,
    }
    if n == 0:
        return out
    gross_bps = []
    cost_bps = []
    net_bps = []
    for t in trades:
        notional = abs(float(t.units) * float(t.entry_price))
        fees = float(t.fees)
        funding = float(getattr(t, "funding", 0.0) or 0.0)
        gross = float(t.gross_pnl)
        net = float(t.pnl)
        out["gross_pnl_total"] += gross
        out["net_pnl_total"] += net
        if notional > 0:
            gross_bps.append(gross / notional * 10000.0)
            cost_bps.append((fees + funding) / notional * 10000.0)
            net_bps.append(net / notional * 10000.0)
    if gross_bps:
        k = len(gross_bps)
        out["avg_gross_bps"] = sum(gross_bps) / k
        out["avg_cost_bps"] = sum(cost_bps) / k
        out["avg_net_bps"] = sum(net_bps) / k
    return {
        "gross_pnl_total": round(out["gross_pnl_total"], 2),
        "net_pnl_total": round(out["net_pnl_total"], 2),
        "avg_gross_bps": round(out["avg_gross_bps"], 2),
        "avg_cost_bps": round(out["avg_cost_bps"], 2),
        "avg_net_bps": round(out["avg_net_bps"], 2),
    }
