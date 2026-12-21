from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from .cost_engine import cost_summary, edge_for_gap, entry_passes_cost_gate
from .data import Bar
from .risk import (
    apply_exit_protection,
    decay_protection_state,
    default_symbol_protection_state,
    protection_block_reason,
)

VOL_LOOKBACK_BARS = 20


def _annualized_vols(closes: list[float], ppy: float, lookback: int) -> list[float | None]:
    """Annualized trailing volatility of close-to-close returns ending at each bar."""
    n = len(closes)
    rets: list[float | None] = [None] * n
    for i in range(1, n):
        if closes[i - 1] > 0:
            rets[i] = closes[i] / closes[i - 1] - 1.0
    out: list[float | None] = [None] * n
    root_ppy = math.sqrt(ppy)
    for i in range(lookback, n):
        window = rets[i - lookback + 1 : i + 1]
        if any(r is None for r in window):
            continue
        mean = sum(window) / lookback
        var = sum((r - mean) ** 2 for r in window) / (lookback - 1)
        out[i] = math.sqrt(var) * root_ppy
    return out


def sma(values: list[float], period: int) -> list[float | None]:
    if period <= 0:
        raise ValueError("period must be positive")
    out: list[float | None] = [None] * len(values)
    run = 0.0
    for i, v in enumerate(values):
        run += v
        if i >= period:
            run -= values[i - period]
        if i >= period - 1:
            out[i] = run / period
    return out


def periods_per_year(bars: list[Bar]) -> float:
    deltas = []
    for a, b in zip(bars, bars[1:]):
        d = (b.ts - a.ts).total_seconds()
        if d > 0:
            deltas.append(d)
    if not deltas:
        return 365.0
    deltas.sort()
    med = deltas[len(deltas) // 2]
    if med <= 0:
        return 365.0
    return 365.25 * 24 * 3600 / med


@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    entry_time: str
    exit_time: str
    side: str
    entry_price: float
    exit_price: float
    units: float
    gross_pnl: float
    fees: float
    pnl: float
    exit_reason: str
    funding: float = 0.0


@dataclass
class BacktestResult:
    params: dict
    window: tuple[int, int]
    initial_equity: float
    final_equity: float
    equity_curve: list[tuple]
    trades: list[Trade]
    metrics: dict


def _compute_metrics(equity_curve, trades, initial_capital, ppy) -> dict:
    eq = [float(e) for _, e in equity_curve]
    metrics = {
        "total_return_pct": 0.0,
        "return_last_30d_pct": 0.0,
        "annualized_return_pct": 0.0,
        "ann_volatility_pct": 0.0,
        "volatility_drag_pct": 0.0,
        "sharpe": 0.0,
        "sortino": 0.0,
        "calmar": 0.0,
        "var_95_pct": 0.0,
        "expected_shortfall_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "max_drawdown_peak_date": None,
        "max_drawdown_trough_date": None,
        "max_drawdown_recovered": True,
        "trades": len(trades),
        "win_rate_pct": 0.0,
        "profit_factor": None,
        "avg_trade_pnl": 0.0,
        "total_fees": round(sum(t.fees for t in trades), 2),
        "total_funding": round(sum(getattr(t, "funding", 0.0) for t in trades), 2),
        "final_equity": round(eq[-1] if eq else float(initial_capital), 2),
    }
    if not eq:
        return metrics

    metrics["total_return_pct"] = round((eq[-1] / initial_capital - 1.0) * 100.0, 2)

    rets: list[float] = []
    if len(eq) > 3:
        rets = [eq[i] / eq[i - 1] - 1.0 for i in range(1, len(eq)) if eq[i - 1] > 0]
        if len(rets) > 2:
            mean = sum(rets) / len(rets)
            var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
            std = math.sqrt(var)
            # Annualized volatility of per-bar equity returns.
            metrics["ann_volatility_pct"] = round(std * math.sqrt(ppy) * 100.0, 2)
            # Volatility drag: arithmetic minus geometric (mean log) return (~ sigma^2 / 2).
            if all(1.0 + r > 0.0 for r in rets):
                mean_log = sum(math.log(1.0 + r) for r in rets) / len(rets)
                metrics["volatility_drag_pct"] = round((mean - mean_log) * ppy * 100.0, 2)
            if std > 0:
                metrics["sharpe"] = round(mean / std * math.sqrt(ppy), 3)

            # Sortino: annualized return over downside deviation.
            downside = [min(r, 0.0) for r in rets]
            dd_var = sum(d * d for d in downside) / (len(rets) - 1)
            dd_std = math.sqrt(dd_var)
            if dd_std > 0:
                metrics["sortino"] = round(mean / dd_std * math.sqrt(ppy), 3)

            # Historical 1-bar VaR95 and expected shortfall, reported as loss % (positive).
            ordered = sorted(rets)
            idx = min(len(ordered) - 1, max(0, int(math.floor(0.05 * len(ordered)))))
            threshold = ordered[idx]
            metrics["var_95_pct"] = round(max(0.0, -threshold * 100.0), 3)
            tail = [r for r in rets if r <= threshold]
            if tail:
                metrics["expected_shortfall_pct"] = round(
                    max(0.0, -(sum(tail) / len(tail)) * 100.0), 3
                )

    peak = float(initial_capital)
    peak_ts = equity_curve[0][0]
    max_dd = 0.0
    dd_peak = peak
    dd_peak_ts = None
    dd_trough_ts = None
    for ts, e in equity_curve:
        if e > peak:
            peak = e
            peak_ts = ts
        if peak > 0:
            dd = (peak - e) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
                dd_peak = peak
                dd_peak_ts = peak_ts
                dd_trough_ts = ts
    metrics["max_drawdown_pct"] = round(max_dd, 2)
    if dd_peak_ts is not None and dd_trough_ts is not None:
        metrics["max_drawdown_peak_date"] = dd_peak_ts.strftime("%Y-%m-%d")
        metrics["max_drawdown_trough_date"] = dd_trough_ts.strftime("%Y-%m-%d")
        metrics["max_drawdown_recovered"] = any(
            e >= dd_peak for ts, e in equity_curve if ts > dd_trough_ts
        )

    # Annualized return and Calmar (annualized return over max drawdown).
    days = 0.0
    if len(equity_curve) > 1:
        days = (equity_curve[-1][0] - equity_curve[0][0]).total_seconds() / 86400.0
    if days > 0 and eq[0] > 0 and eq[-1] > 0:
        ann = ((eq[-1] / eq[0]) ** (365.25 / days) - 1.0) * 100.0
        metrics["annualized_return_pct"] = round(ann, 2)
        if max_dd > 0:
            metrics["calmar"] = round(ann / max_dd, 3)

    # Trailing 30-day return (uses whole window if shorter than 30 days).
    last_ts, last_eq = equity_curve[-1]
    cutoff = last_ts - timedelta(days=30)
    start_eq = float(initial_capital)
    for ts, e in equity_curve:
        if ts <= cutoff:
            start_eq = float(e)
        else:
            break
    if start_eq > 0:
        metrics["return_last_30d_pct"] = round((last_eq / start_eq - 1.0) * 100.0, 2)

    if trades:
        wins = [t.pnl for t in trades if t.pnl > 0]
        losses = [t.pnl for t in trades if t.pnl <= 0]
        metrics["win_rate_pct"] = round(len(wins) / len(trades) * 100.0, 1)
        gross_loss = abs(sum(losses))
        if gross_loss > 0:
            metrics["profit_factor"] = round(sum(wins) / gross_loss, 3)
        elif wins:
            metrics["profit_factor"] = None  # no losses (zero-pnl trades don't count)
        metrics["avg_trade_pnl"] = round(sum(t.pnl for t in trades) / len(trades), 2)
    metrics.update(cost_summary(trades))
    return metrics


def run_backtest(
    bars: list[Bar],
    params: dict,
    costs: dict,
    start_idx: int = 0,
    end_idx: int | None = None,
    initial_capital: float = 10000.0,
    funding_bps_per_day: float = 0.0,
    edge_model=None,
    entry_allowed: Sequence[bool] | None = None,
    risk: dict | None = None,
) -> BacktestResult:
    """Event-driven backtest. Signals use close[t]; execution happens at open[t+1].

    Conservative intrabar rule: if a bar touches both SL and TP, it counts as SL.
    Fees and slippage are charged on every entry and exit.

    ``risk`` mirrors the live risk config: ``cooldown_bars`` blocks re-entry for
    N bars after a losing/stop exit and ``max_consecutive_losses`` locks the
    symbol after a loss streak. Both default to 0 (off).
    """
    if end_idx is None:
        end_idx = len(bars)
    start_idx = max(0, int(start_idx))
    end_idx = min(len(bars), int(end_idx))
    if end_idx - start_idx < 2:
        raise ValueError("backtest window is too short")

    fast_ma = int(params["fast_ma"])
    slow_ma = int(params["slow_ma"])
    if not (1 <= fast_ma < slow_ma):
        raise ValueError("params must satisfy 1 <= fast_ma < slow_ma")
    min_momentum = float(params["min_momentum_pct"])
    stop_loss = float(params["stop_loss_pct"])
    take_profit = float(params["take_profit_pct"])
    size_pct = float(params["position_size_pct"])
    allow_short = bool(params.get("allow_short", False))
    vol_target = float(params.get("vol_target_pct", 0.0))
    fee_rate = float(costs["fee_bps"]) / 10000.0
    slip_rate = float(costs["slippage_bps"]) / 10000.0
    funding_rate = float(funding_bps_per_day) / 10000.0
    risk_cfg = dict(risk or {})
    cooldown_bars = max(0, int(risk_cfg.get("cooldown_bars", 0) or 0))
    max_consecutive_losses = max(
        0, int(risk_cfg.get("max_consecutive_losses", 0) or 0)
    )
    protections_enabled = cooldown_bars > 0 or max_consecutive_losses > 0
    sym_protection = default_symbol_protection_state()

    closes = [b.close for b in bars]
    fast = sma(closes, fast_ma)
    slow = sma(closes, slow_ma)
    ppy = periods_per_year(bars[start_idx:end_idx])
    vols = (
        _annualized_vols(closes, ppy, VOL_LOOKBACK_BARS) if vol_target > 0.0 else None
    )

    cash = float(initial_capital)
    side = 0
    units = 0.0
    entry_price = 0.0
    entry_idx = 0
    entry_time = ""
    entry_fee = 0.0
    position_funding = 0.0
    pending = None
    trades: list[Trade] = []
    equity_curve: list[tuple] = []

    def buy_price(px: float) -> float:
        return px * (1.0 + slip_rate)

    def sell_price(px: float) -> float:
        return px * (1.0 - slip_rate)

    def open_position(new_side: int, open_px: float, idx: int, ts) -> None:
        nonlocal cash, side, units, entry_price, entry_idx, entry_time, entry_fee
        nonlocal position_funding
        px = buy_price(open_px) if new_side == 1 else sell_price(open_px)
        size = size_pct
        if vol_target > 0.0 and vols is not None and idx > 0:
            rv = vols[idx - 1]  # trailing vol known at the signal bar (no lookahead)
            if rv is not None and rv > 0:
                size = min(size_pct, vol_target / rv)
        # Reserve the entry fee so full-size sizing cannot spend more than cash.
        notional = (cash * size) / (1.0 + fee_rate)
        units = notional / px
        entry_fee = notional * fee_rate
        cash -= entry_fee
        side = new_side
        entry_price = px
        entry_idx = idx
        entry_time = ts.strftime("%Y-%m-%d %H:%M:%S")
        position_funding = 0.0

    def close_position(raw_px: float, idx: int, ts, reason: str) -> None:
        nonlocal cash, side, units, entry_price, entry_fee, position_funding
        px = sell_price(raw_px) if side == 1 else buy_price(raw_px)
        gross = (px - entry_price) * units * side
        exit_fee = units * px * fee_rate
        total_fees = entry_fee + exit_fee
        cash += gross - exit_fee
        net = gross - total_fees - position_funding
        if protections_enabled:
            apply_exit_protection(
                sym_protection,
                reason=reason,
                pnl=net,
                cooldown_bars=cooldown_bars,
                max_consecutive_losses=max_consecutive_losses,
            )
        trades.append(
            Trade(
                entry_idx=entry_idx,
                exit_idx=idx,
                entry_time=entry_time,
                exit_time=ts.strftime("%Y-%m-%d %H:%M:%S"),
                side="long" if side == 1 else "short",
                entry_price=round(entry_price, 6),
                exit_price=round(px, 6),
                units=round(units, 6),
                gross_pnl=round(gross, 4),
                fees=round(total_fees, 4),
                pnl=round(net, 4),
                exit_reason=reason,
                funding=round(position_funding, 4),
            )
        )
        side = 0
        units = 0.0
        entry_price = 0.0
        entry_fee = 0.0
        position_funding = 0.0

    for t in range(start_idx, end_idx):
        bar = bars[t]
        if protections_enabled:
            decay_protection_state(sym_protection, 1)

        # 1) Execute last bar's desired position at this bar's open.
        if pending is not None and t >= slow_ma - 1:
            if pending != side:
                if side != 0:
                    close_position(bar.open, t, bar.ts, "signal")
                if pending != 0:
                    open_position(pending, bar.open, t, bar.ts)

        # 2) Intrabar stop-loss / take-profit (conservative: SL wins ties).
        if side != 0:
            if side == 1:
                sl = entry_price * (1.0 - stop_loss) if stop_loss > 0 else None
                tp = entry_price * (1.0 + take_profit) if take_profit > 0 else None
                hit_sl = sl is not None and bar.low <= sl
                hit_tp = tp is not None and bar.high >= tp
                if hit_sl:
                    close_position(min(sl, bar.open), t, bar.ts, "stop_loss")
                elif hit_tp:
                    close_position(max(tp, bar.open), t, bar.ts, "take_profit")
            else:
                sl = entry_price * (1.0 + stop_loss) if stop_loss > 0 else None
                tp = entry_price * (1.0 - take_profit) if take_profit > 0 else None
                hit_sl = sl is not None and bar.high >= sl
                hit_tp = tp is not None and bar.low <= tp
                if hit_sl:
                    close_position(max(sl, bar.open), t, bar.ts, "stop_loss")
                elif hit_tp:
                    close_position(min(tp, bar.open), t, bar.ts, "take_profit")

        # 2b) Funding accrual on an open futures/margin position (per day).
        if side != 0 and funding_rate != 0.0 and t > start_idx:
            elapsed_days = (bar.ts - bars[t - 1].ts).total_seconds() / 86400.0
            if elapsed_days > 0:
                funding_cost = (
                    side * units * bar.close * funding_rate * elapsed_days
                )
                cash -= funding_cost
                position_funding += funding_cost

        # 3) Mark-to-market equity at the close.
        if side == 0:
            equity = cash
        else:
            equity = cash + (bar.close - entry_price) * units * side
        equity_curve.append((bar.ts, equity))

        # 4) Desired position for the next bar (from this bar's close only).
        if t >= slow_ma - 1 and fast[t] is not None and slow[t] is not None:
            f = fast[t]
            s = slow[t]
            gap = abs(f - s) / s if s else 0.0
            trend = 1 if f > s else -1
            if trend == -1 and not allow_short:
                desired = 0
            elif gap < min_momentum:
                desired = 0
            elif trend != side and protection_block_reason(sym_protection):
                # Post-exit cooldown / loss lock blocks new entries and flips.
                desired = 0
            # Cost gate only blocks opening or flipping; a held trend keeps running.
            # Without a fitted edge model the MA gap stands in as the edge.
            elif trend != side and not entry_passes_cost_gate(
                edge_for_gap(costs, gap, edge_model),
                costs,
                funding_bps_per_day,
            ):
                desired = 0
            elif trend != side and entry_allowed is not None and not entry_allowed[t]:
                desired = 0
            else:
                desired = trend
            pending = desired
        else:
            pending = None

    # Close any open position at the last close of the window.
    if side != 0:
        last_bar = bars[end_idx - 1]
        close_position(last_bar.close, end_idx - 1, last_bar.ts, "end_of_window")
        equity_curve[-1] = (last_bar.ts, cash)

    metrics = _compute_metrics(equity_curve, trades, float(initial_capital), ppy)
    return BacktestResult(
        params=dict(params),
        window=(start_idx, end_idx),
        initial_equity=float(initial_capital),
        final_equity=float(equity_curve[-1][1]) if equity_curve else float(initial_capital),
        equity_curve=equity_curve,
        trades=trades,
        metrics=metrics,
    )
