#!/usr/bin/env python3
"""Cross-check kestrel/backtest.py against an independent engine (backtrader).

The strategy rules, sizing, fees, slippage, funding and stop/take-profit
handling are ported one-for-one from kestrel/backtest.py. Both engines then
run the *same bars* over one fixed window: Kestrel's own run_backtest(), and a
backtrader Cerebro fed the identical OHLC rows. Agreement means the Kestrel
backtester is not lying to itself; disagreement points at the first bar to
hand-check.

    .venv-cross/bin/python tools/backtrader_crosscheck.py \\
        --bars data/btc.csv --strategy-config state/config.json --out /tmp/kestrel-cross

backtrader is a dev-only, optional dependency (never in requirements.txt).
When it is not installed the regression tests in tests/test_backtest_parity.py
skip cleanly.

Comparison is staged, in this order:
  1. signals  - every bar's desired position from Kestrel's own logic vs
                backtrader's recorded desired position; must match 100% before
                anything else is compared.
  2. fills    - trade entry/exit timestamps, side, units, prices, fees, funding.
  3. metrics  - trades, win rate, profit factor, total return, max drawdown.

Backtrader overlay: the port uses the documented cheat_on_open / next_open
mechanism (so orders submitted at a bar's open fill on that open, and same-bar
stop/limit checks work) plus one broker subclass, KestrelSlippageBroker. The
broker subclass (a) gives intrabar limit (take-profit) fills Kestrel's
"slippage on every fill" price instead of backtrader's no-slippage limit fill,
and (b) exposes apply_cash_delta() so funding is visible to the same bar's
equity and the next bar's sizing (backtrader's add_cash() defers a bar).
backtrader_compat_error() verifies the hooks the overlay uses at startup; a
different backtrader that lacks them fails loudly, not silently.

Tolerances: the comparison allows only Kestrel's own output rounding - Trade
prices/units are rounded to 6 decimals and money to 4, and metrics are rounded
to 1-3 decimals (see _rounding_tol and METRIC_TOLERANCES).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from dataclasses import fields
from datetime import timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kestrel.backtest import (  # noqa: E402
    VOL_LOOKBACK_BARS,
    periods_per_year,
    run_backtest,
    sma,
)
from kestrel.config import DEFAULT_COSTS, DEFAULT_PARAMS  # noqa: E402
from kestrel.cost_engine import edge_for_gap, entry_passes_cost_gate  # noqa: E402
from kestrel.data import Bar, generate_synthetic, load_csv, split_indices  # noqa: E402
from kestrel.venue import funding_bps_per_day as config_funding_bps_per_day  # noqa: E402

try:  # optional dev dependency
    import backtrader as bt
except ImportError:  # pragma: no cover - exercised when backtrader is absent
    bt = None

TESTED_BACKTRADER_VERSION = "1.9.78.123"

SKIP_MESSAGE = (
    "SKIP: backtrader is not installed. Create the dev venv and retry:\n"
    "  python3 -m venv .venv-cross && .venv-cross/bin/pip install "
    f"backtrader=={TESTED_BACKTRADER_VERSION}"
)

# Kestrel's Trade dataclass rounds prices/units to 6 decimals and money to 4;
# a parity check should allow at most the half-quantum rounding error.
PRICE_QUANTUM = 1e-6
MONEY_QUANTUM = 1e-4
SIGNAL_ZERO = 0
ENTRY_REASON = "entry"
EXIT_REASONS = ("signal", "stop_loss", "take_profit", "end_of_window")

# Kestrel rounds each metric in _compute_metrics: win_rate_pct to 1 decimal,
# profit_factor to 3, total_return_pct / max_drawdown_pct / final_equity /
# total_fees / total_funding to 2. Two equal raw values can land on opposite
# sides of a rounding boundary, so allow one rounding quantum per metric.
METRIC_TOLERANCES = {
    "trades": 0,
    "win_rate_pct": 0.1,
    "profit_factor": 0.001,
    "total_return_pct": 0.01,
    "max_drawdown_pct": 0.01,
    "final_equity": 0.01,
    "total_fees": 0.01,
    "total_funding": 0.01,
}


def _rounding_tol(value: float, quantum: float) -> float:
    """Half a rounding quantum plus a few float ulps of slack."""
    return 0.5 * quantum + 64.0 * sys.float_info.epsilon * max(1.0, abs(value))


def backtrader_compat_error() -> str | None:
    """Return a message if the installed backtrader lacks hooks this port uses."""
    if bt is None:
        return SKIP_MESSAGE
    version = getattr(bt, "__version__", "unknown")
    broker_cls = getattr(getattr(bt, "brokers", None), "BackBroker", None)
    if broker_cls is None:
        return f"backtrader {version}: brokers.BackBroker is missing"
    required = ("_try_exec_limit", "_execute", "next", "getvalue", "getcash")
    missing = [name for name in required if not hasattr(broker_cls, name)]
    if missing:
        return (
            f"backtrader {version}: incompatible broker API (missing "
            f"{', '.join(missing)}); this port is tested with "
            f"{TESTED_BACKTRADER_VERSION}"
        )
    return None


def load_strategy_config(path) -> dict:
    """Load params/costs/capital/funding from a state/config.json file."""
    raw = json.loads(Path(path).read_text())
    params = {**DEFAULT_PARAMS, **(raw.get("params") or {})}
    costs = {**DEFAULT_COSTS, **(raw.get("costs") or {})}
    initial_capital = float(raw.get("initial_capital", 10000.0))
    try:
        funding = float(config_funding_bps_per_day(raw))
    except Exception:
        execution = raw.get("execution") or {}
        funding = float(execution.get("funding_bps_per_day", 0.0) or 0.0)
    return {
        "params": params,
        "costs": costs,
        "initial_capital": initial_capital,
        "funding_bps_per_day": funding,
    }


def resolve_window(n_bars: int, window: str, start_idx=None, end_idx=None):
    """Resolve a fixed [start_idx, end_idx) window - never a random window."""
    if start_idx is None and end_idx is None:
        if window == "all":
            start, end = 0, n_bars
        else:
            start, end = split_indices(n_bars)[window]
    else:
        start = 0 if start_idx is None else int(start_idx)
        end = n_bars if end_idx is None else int(end_idx)
    start = max(0, start)
    end = min(n_bars, end)
    if end - start < 2:
        raise ValueError(f"backtest window too short: [{start}:{end}] of {n_bars}")
    return start, end


def _trade_side_sign(side: str) -> int:
    return 1 if side == "long" else -1


def _side_from_trades(trades, t: int) -> int:
    """Position side after bar t's open execution and intrabar exits.

    Kestrel computes the next-bar desired position at the close of bar t, after
    the open fill and the intrabar stop/TP check. An end_of_window close happens
    after the loop, so the position is still open during bar t's decision step.
    """
    side = 0
    for trade in trades:
        entry_idx = trade.entry_idx if not isinstance(trade, dict) else trade["entry_idx"]
        exit_idx = trade.exit_idx if not isinstance(trade, dict) else trade["exit_idx"]
        reason = trade.exit_reason if not isinstance(trade, dict) else trade["exit_reason"]
        trade_side = trade.side if not isinstance(trade, dict) else trade["side"]
        if entry_idx <= t <= exit_idx:
            if exit_idx == t and reason != "end_of_window":
                continue
            side = _trade_side_sign(trade_side)
    return side


def kestrel_desired_series(
    bars, params, costs, funding_bps_per_day, start_idx, end_idx, trades
) -> dict:
    """Recompute Kestrel's desired-position decision per bar from its own helpers.

    This mirrors the step-4 block of kestrel.backtest.run_backtest using the
    Kestrel SMA and cost-engine functions. `trades` supplies the position side
    that Kestrel held at each bar's decision step.
    """
    fast_ma = int(params["fast_ma"])
    slow_ma = int(params["slow_ma"])
    min_momentum = float(params["min_momentum_pct"])
    allow_short = bool(params.get("allow_short", False))
    closes = [b.close for b in bars]
    fast = sma(closes, fast_ma)
    slow = sma(closes, slow_ma)
    desired_by_idx: dict[int, int | None] = {}
    for t in range(start_idx, end_idx):
        if t < slow_ma - 1 or fast[t] is None or slow[t] is None:
            desired_by_idx[t] = None
            continue
        f = fast[t]
        s = slow[t]
        gap = abs(f - s) / s if s else 0.0
        trend = 1 if f > s else -1
        side = _side_from_trades(trades, t)
        if trend == -1 and not allow_short:
            desired = 0
        elif gap < min_momentum:
            desired = 0
        elif trend != side and not entry_passes_cost_gate(
            edge_for_gap(costs, gap, None), costs, funding_bps_per_day
        ):
            desired = 0
        else:
            desired = trend
        desired_by_idx[t] = desired
    return desired_by_idx


class KestrelSlippageBroker(bt.brokers.BackBroker if bt is not None else object):
    """Backtrader broker with Kestrel's "slippage on every fill" cost model.

    Backtrader fills an intrabar limit order at the limit price with no
    slippage, while Kestrel charges its configured slippage on every fill,
    including take-profit exits. This subclass applies the broker's configured
    slippage to the intrabar limit fill too; gap-open limit fills take the
    open-price slippage the same way. Order matching, OCO handling, commission
    and cash accounting remain Backtrader's.
    """

    def _slipped(self, price: float, is_buy: bool) -> float:
        """Apply the configured slippage to a price, like Kestrel's fill price."""
        perc = self.p.slip_perc
        if perc:
            return price * (1.0 + perc) if is_buy else price * (1.0 - perc)
        fixed = self.p.slip_fixed
        if fixed:
            return price + fixed if is_buy else price - fixed
        return price

    def _try_exec_limit(self, order, popen, phigh, plow, plimit):
        is_buy = order.isbuy()
        if is_buy:
            if plimit >= popen:
                price = self._slipped(popen, True) if self.p.slip_open else popen
                self._execute(order, ago=0, price=price)
            elif plimit >= plow:
                self._execute(order, ago=0, price=self._slipped(plimit, True))
        else:
            if plimit <= popen:
                price = self._slipped(popen, False) if self.p.slip_open else popen
                self._execute(order, ago=0, price=price)
            elif plimit <= phigh:
                self._execute(order, ago=0, price=self._slipped(plimit, False))

    def apply_cash_delta(self, amount: float) -> None:
        """Apply an immediate cash change, as Kestrel debits funding at the close.

        backtrader's public add_cash() queues the change until the next
        broker.next() pass; Kestrel's funding is visible to the same bar's
        equity and to the next bar's position sizing. `cash` and the cached
        `_value` are the two fields broker.next() updates at bar close, so
        shifting both reproduces that timing without waiting a bar.
        """
        if not hasattr(self, "_value"):
            version = getattr(bt, "__version__", "unknown")
            raise RuntimeError(
                f"backtrader {version} broker has no _value cache; "
                f"this port is tested with {TESTED_BACKTRADER_VERSION}"
            )
        self.cash += amount
        self._value += amount


class KestrelPortStrategy(bt.Strategy if bt is not None else object):
    """Kestrel's rules ported one-for-one into a backtrader strategy.

    cheat_on_open is enabled so orders submitted in next_open() execute at the
    current bar's open (the same instant Kestrel fills). Stop/limit orders are
    submitted in the same next_open() after the entry order, so backtrader
    evaluates them against the entry bar's high/low exactly like Kestrel's
    entry-bar stop/TP check. The stop order is submitted before the take-profit
    order (OCO) so both-hit bars resolve to the stop, matching Kestrel.
    """

    params = (
        ("fast_ma", 20),
        ("slow_ma", 50),
        ("min_momentum_pct", 0.0),
        ("stop_loss_pct", 0.05),
        ("take_profit_pct", 0.12),
        ("position_size_pct", 0.5),
        ("vol_target_pct", 0.0),
        ("allow_short", False),
        ("fee_rate", 0.0),
        ("slip_rate", 0.0),
        ("funding_rate", 0.0),
        ("funding_bps", 0.0),
        ("costs", None),
        ("edge_model", None),
        ("start_idx", 0),
        ("end_idx", 0),
        ("ppy", 365.0),
        ("vol_lookback", 20),
        ("times", None),
        ("expected_closes", None),
    )

    def __init__(self):
        self._closes: list[float] = []
        self._sum_fast = 0.0
        self._sum_slow = 0.0
        self._pending: int | None = None
        self._open_trade: dict | None = None
        self._position_funding = 0.0
        self._exit_orders: dict[int, object] = {}
        self._forced_close = False
        self.desired_by_idx: dict[int, int | None] = {}
        self.signals: list[tuple[int, str, int]] = []
        self.trades: list[dict] = []
        self.fills: list[dict] = []
        self.equity_curve: list[tuple[object, float]] = []
        self.order_errors: list[tuple[int, str]] = []

    # -- state helpers -------------------------------------------------
    def _idx(self) -> int:
        return len(self.data) - 1

    def _side(self) -> int:
        size = self.position.size
        return 1 if size > 0 else (-1 if size < 0 else 0)

    def _times_len(self) -> int:
        return len(self.p.times)

    def _ts_str(self, idx: int) -> str:
        if idx >= self._times_len():
            idx = self._times_len() - 1
        return self.p.times[idx].strftime("%Y-%m-%d %H:%M:%S")

    def _observe_close(self, close: float, idx: int) -> None:
        expected = self.p.expected_closes
        if expected is not None and idx < len(expected) and close != expected[idx]:
            raise RuntimeError(
                f"feed round-trip changed close at bar {idx}: "
                f"{close!r} != {expected[idx]!r}"
            )
        self._closes.append(close)
        i = len(self._closes) - 1
        self._sum_fast += close
        if i >= self.p.fast_ma:
            self._sum_fast -= self._closes[i - self.p.fast_ma]
        self._sum_slow += close
        if i >= self.p.slow_ma:
            self._sum_slow -= self._closes[i - self.p.slow_ma]

    def _trailing_vol(self, lookback: int, ppy: float):
        if len(self._closes) < lookback + 1:
            return None
        closes = self._closes[-(lookback + 1):]
        rets = []
        for k in range(1, lookback + 1):
            prev = closes[k - 1]
            if prev <= 0:
                return None
            rets.append(closes[k] / prev - 1.0)
        mean = sum(rets) / lookback
        var = sum((r - mean) ** 2 for r in rets) / (lookback - 1)
        return math.sqrt(var) * math.sqrt(ppy)

    # -- order helpers -------------------------------------------------
    def _cancel_exit_orders(self) -> None:
        for order in list(self._exit_orders.values()):
            if order.alive():
                self.cancel(order)
        self._exit_orders.clear()

    def _submit_close(self, side_now: int, reason: str):
        units = abs(self.position.size)
        if side_now > 0:
            return self.sell(size=units, exectype=bt.Order.Market, reason=reason)
        return self.buy(size=units, exectype=bt.Order.Market, reason=reason)

    def _cash_after_close(self, open_px: float) -> float:
        """Kestrel's `cash` immediately after closing at this bar's open.

        Backtrader's cash holds the position's notional while open and charges
        commission on both sides; Kestrel only debits fees and settles PnL on
        the close. Both agree on cash once flat, so deriving the post-close cash
        from the broker keeps sizing identical without duplicating the ledger.
        """
        units = abs(self.position.size)
        side = self._side()
        fee = self.p.fee_rate
        if side > 0:
            px = open_px * (1.0 - self.p.slip_rate)
            return self.broker.getcash() + units * px - units * px * fee
        px = open_px * (1.0 + self.p.slip_rate)
        return self.broker.getcash() - units * px - units * px * fee

    def _submit_open(self, side: int, open_px: float, idx: int, cash_after: float) -> None:
        fee = self.p.fee_rate
        slip = self.p.slip_rate
        px = open_px * (1.0 + slip) if side > 0 else open_px * (1.0 - slip)
        size_frac = self.p.position_size_pct
        if self.p.vol_target_pct > 0.0 and idx > 0:
            rv = self._trailing_vol(self.p.vol_lookback, self.p.ppy)
            if rv is not None and rv > 0:
                size_frac = min(size_frac, self.p.vol_target_pct / rv)
        notional = (cash_after * size_frac) / (1.0 + fee)
        units = notional / px
        if units * px * (1.0 + fee) > cash_after:
            units = (cash_after / (px * (1.0 + fee))) * (1.0 - 1e-12)
        if side > 0:
            self.buy(size=units, exectype=bt.Order.Market, reason=ENTRY_REASON)
        else:
            self.sell(size=units, exectype=bt.Order.Market, reason=ENTRY_REASON)

        stop_order = None
        if self.p.stop_loss_pct > 0.0:
            sl_px = (
                px * (1.0 - self.p.stop_loss_pct)
                if side > 0
                else px * (1.0 + self.p.stop_loss_pct)
            )
            if side > 0:
                stop_order = self.sell(
                    size=units, exectype=bt.Order.Stop, price=sl_px, reason="stop_loss"
                )
            else:
                stop_order = self.buy(
                    size=units, exectype=bt.Order.Stop, price=sl_px, reason="stop_loss"
                )
            self._exit_orders[stop_order.ref] = stop_order
        if self.p.take_profit_pct > 0.0:
            tp_px = (
                px * (1.0 + self.p.take_profit_pct)
                if side > 0
                else px * (1.0 - self.p.take_profit_pct)
            )
            if side > 0:
                tp_order = self.sell(
                    size=units,
                    exectype=bt.Order.Limit,
                    price=tp_px,
                    oco=stop_order,
                    reason="take_profit",
                )
            else:
                tp_order = self.buy(
                    size=units,
                    exectype=bt.Order.Limit,
                    price=tp_px,
                    oco=stop_order,
                    reason="take_profit",
                )
            self._exit_orders[tp_order.ref] = tp_order

    # -- bar lifecycle -------------------------------------------------
    def next_open(self) -> None:
        idx = self._idx()
        end_idx = self.p.end_idx
        if idx == end_idx:
            self._handle_forced_close()
            return
        if idx < self.p.start_idx or idx >= end_idx:
            return
        if self._pending is not None and idx >= self.p.slow_ma - 1:
            target = self._pending
            side_now = self._side()
            if target != side_now:
                open_px = self.data.open[0]
                self._cancel_exit_orders()
                if side_now != 0:
                    self._submit_close(side_now, "signal")
                    cash_after = self._cash_after_close(open_px)
                else:
                    cash_after = self.broker.getcash()
                if target != 0:
                    self._submit_open(target, open_px, idx, cash_after)

    def _handle_forced_close(self) -> None:
        if not self.position:
            return
        self._cancel_exit_orders()
        self._submit_close(self._side(), "end_of_window")
        self._forced_close = True

    def next(self) -> None:
        idx = self._idx()
        end_idx = self.p.end_idx
        if idx < self.p.start_idx:
            self._observe_close(self.data.close[0], idx)
            return
        if idx >= end_idx:
            if idx == end_idx and self._forced_close:
                self.equity_curve[-1] = (
                    self.p.times[end_idx - 1],
                    self.broker.getvalue(),
                )
                self._forced_close = False
            return
        self._observe_close(self.data.close[0], idx)
        self._apply_funding(idx)
        self.equity_curve.append((self.p.times[idx], self.broker.getvalue()))
        desired = self._decide_desired(idx)
        self.desired_by_idx[idx] = desired
        if desired is not None and desired != SIGNAL_ZERO:
            self.signals.append((idx, self._ts_str(idx), desired))
        self._pending = desired

    def nextstart(self) -> None:
        self.next()

    def nextstart_open(self) -> None:
        self.next_open()

    def prenext(self) -> None:
        self.next()

    def prenext_open(self) -> None:
        self.next_open()

    def _apply_funding(self, idx: int) -> None:
        if not self.position or self.p.funding_rate == 0.0 or idx <= self.p.start_idx:
            return
        elapsed = (self.p.times[idx] - self.p.times[idx - 1]).total_seconds() / 86400.0
        if elapsed <= 0:
            return
        side = self._side()
        units = abs(self.position.size)
        close = self.data.close[0]
        cost = side * units * close * self.p.funding_rate * elapsed
        self.broker.apply_cash_delta(-cost)
        self._position_funding += cost

    def _decide_desired(self, idx: int):
        slow_ma = self.p.slow_ma
        if idx < slow_ma - 1 or idx < self.p.fast_ma - 1:
            return None
        f = self._sum_fast / self.p.fast_ma
        s = self._sum_slow / slow_ma
        gap = abs(f - s) / s if s else 0.0
        trend = 1 if f > s else -1
        if trend == -1 and not self.p.allow_short:
            return 0
        if gap < self.p.min_momentum_pct:
            return 0
        if trend != self._side():
            edge = edge_for_gap(self.p.costs, gap, self.p.edge_model)
            if not entry_passes_cost_gate(edge, self.p.costs, self.p.funding_bps):
                return 0
        return trend

    def notify_order(self, order) -> None:
        if order.status == order.Completed:
            idx = self._idx()
            reason = order.info.get("reason", "")
            self.fills.append(
                {
                    "idx": idx,
                    "ts": self._ts_str(idx),
                    "side": "buy" if order.isbuy() else "sell",
                    "size": abs(order.executed.size),
                    "price": order.executed.price,
                    "fee": order.executed.comm,
                    "reason": reason,
                    "ref": order.ref,
                }
            )
            if reason == ENTRY_REASON:
                self._open_trade = {
                    "entry_idx": idx,
                    "entry_time": self._ts_str(idx),
                    "side": 1 if order.isbuy() else -1,
                    "units": abs(order.executed.size),
                    "entry_price": order.executed.price,
                    "entry_fee": order.executed.comm,
                }
                self._position_funding = 0.0
            elif reason in EXIT_REASONS:
                self._close_trade(idx, order, reason)
        elif order.status in (order.Margin, order.Rejected):
            self.order_errors.append((order.ref, order.getstatusname()))
        if order.status in (
            order.Completed,
            order.Canceled,
            order.Expired,
            order.Margin,
            order.Rejected,
        ):
            self._exit_orders.pop(order.ref, None)

    def _close_trade(self, idx: int, order, reason: str) -> None:
        ot = self._open_trade
        if ot is None:
            self.order_errors.append((order.ref, f"exit without open trade: {reason}"))
            return
        exit_idx = self.p.end_idx - 1 if reason == "end_of_window" else idx
        exit_price = order.executed.price
        exit_fee = order.executed.comm
        units = ot["units"]
        side = ot["side"]
        gross = (exit_price - ot["entry_price"]) * units * side
        fees = ot["entry_fee"] + exit_fee
        funding = self._position_funding
        pnl = gross - fees - funding
        self.trades.append(
            {
                "entry_idx": ot["entry_idx"],
                "exit_idx": exit_idx,
                "entry_time": ot["entry_time"],
                "exit_time": self._ts_str(exit_idx),
                "side": "long" if side > 0 else "short",
                "entry_price": ot["entry_price"],
                "exit_price": exit_price,
                "units": units,
                "gross_pnl": gross,
                "fees": fees,
                "funding": funding,
                "pnl": pnl,
                "exit_reason": reason,
            }
        )
        self._open_trade = None
        self._position_funding = 0.0


def _write_feed_csv(bars, end_idx, path: Path) -> None:
    """Write bars[0:end_idx] plus a sentinel bar for the end-of-window close."""
    last = bars[end_idx - 1]
    if end_idx >= 2:
        step = last.ts - bars[end_idx - 2].ts
        if step <= timedelta(0):
            step = timedelta(days=1)
    else:
        step = timedelta(days=1)
    sentinel = Bar(
        ts=last.ts + step,
        open=last.close,
        high=last.close,
        low=last.close,
        close=last.close,
        volume=0.0,
    )
    rows = list(bars[:end_idx]) + [sentinel]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for bar in rows:
            writer.writerow(
                [
                    bar.ts.strftime("%Y-%m-%d %H:%M:%S"),
                    repr(float(bar.open)),
                    repr(float(bar.high)),
                    repr(float(bar.low)),
                    repr(float(bar.close)),
                    repr(float(bar.volume)),
                ]
            )


def run_backtrader(
    bars,
    params,
    costs,
    initial_capital,
    funding_bps_per_day,
    start_idx,
    end_idx,
    feed_path=None,
):
    """Run the ported Kestrel strategy in backtrader over bars[:end_idx]."""
    problem = backtrader_compat_error()
    if problem:
        raise RuntimeError(problem)
    fee_rate = float(costs.get("fee_bps", 0.0)) / 10000.0
    slip_rate = float(costs.get("slippage_bps", 0.0)) / 10000.0
    funding_rate = float(funding_bps_per_day) / 10000.0
    ppy = periods_per_year(bars[start_idx:end_idx])
    expected_closes = [b.close for b in bars[:end_idx]]
    times = [b.ts for b in bars[:end_idx]]

    def _run(csv_path: Path):
        cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)
        cerebro.broker = KestrelSlippageBroker()
        cerebro.broker.setcash(float(initial_capital))
        cerebro.broker.setcommission(
            commission=fee_rate, percabs=True, stocklike=True, leverage=1.0
        )
        # slip_out=True makes market fills slip unconditionally, like Kestrel's
        # buy_price/sell_price (no cap at the bar high/low).
        cerebro.broker.set_slippage_perc(
            perc=slip_rate,
            slip_open=True,
            slip_limit=True,
            slip_match=True,
            slip_out=True,
        )
        data = bt.feeds.GenericCSVData(
            dataname=str(csv_path),
            dtformat="%Y-%m-%d %H:%M:%S",
            datetime=0,
            open=1,
            high=2,
            low=3,
            close=4,
            volume=5,
            openinterest=-1,
            headers=True,
        )
        cerebro.adddata(data)
        cerebro.addstrategy(
            KestrelPortStrategy,
            fast_ma=int(params["fast_ma"]),
            slow_ma=int(params["slow_ma"]),
            min_momentum_pct=float(params["min_momentum_pct"]),
            stop_loss_pct=float(params["stop_loss_pct"]),
            take_profit_pct=float(params["take_profit_pct"]),
            position_size_pct=float(params["position_size_pct"]),
            vol_target_pct=float(params.get("vol_target_pct", 0.0)),
            allow_short=bool(params.get("allow_short", False)),
            fee_rate=fee_rate,
            slip_rate=slip_rate,
            funding_rate=funding_rate,
            funding_bps=float(funding_bps_per_day),
            costs=costs,
            edge_model=None,
            start_idx=start_idx,
            end_idx=end_idx,
            ppy=ppy,
            vol_lookback=VOL_LOOKBACK_BARS,
            times=times,
            expected_closes=expected_closes,
        )
        strat = cerebro.run()[0]
        if strat.order_errors:
            raise RuntimeError(f"backtrader order errors: {strat.order_errors}")
        return strat

    if feed_path is not None:
        feed_path = Path(feed_path)
        feed_path.parent.mkdir(parents=True, exist_ok=True)
        _write_feed_csv(bars, end_idx, feed_path)
        return _run(feed_path)
    with tempfile.TemporaryDirectory(prefix="kestrel-cross-feed-") as tmp:
        csv_path = Path(tmp) / "feed.csv"
        _write_feed_csv(bars, end_idx, csv_path)
        return _run(csv_path)


def _bar_context(bars, idx: int) -> dict:
    bar = bars[idx]
    return {
        "idx": idx,
        "ts": bar.ts.strftime("%Y-%m-%d %H:%M:%S"),
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
    }


def compare_signals(
    ref_desired, bt_desired, bars, start_idx, end_idx, params=None
) -> dict:
    """Stage 1: every bar's desired position must match, and signal bars exactly."""
    mismatches = []
    for idx in range(start_idx, end_idx):
        r = ref_desired.get(idx)
        b = bt_desired.get(idx)
        if r != b:
            mismatches.append({"idx": idx, "ts": bars[idx].ts.strftime("%Y-%m-%d %H:%M:%S"),
                               "kestrel": r, "backtrader": b})
    ref_sig = [(idx, ref_desired[idx]) for idx in range(start_idx, end_idx)
               if ref_desired.get(idx) not in (None, SIGNAL_ZERO)]
    bt_sig = [(idx, bt_desired[idx]) for idx in range(start_idx, end_idx)
              if bt_desired.get(idx) not in (None, SIGNAL_ZERO)]
    result = {
        "ok": not mismatches and ref_sig == bt_sig,
        "bars_compared": end_idx - start_idx,
        "bars_identical": (end_idx - start_idx) - len(mismatches),
        "mismatch_count": len(mismatches),
        "kestrel_signal_bars": len(ref_sig),
        "backtrader_signal_bars": len(bt_sig),
        "signals_identical": ref_sig == bt_sig,
        "first_divergence": None,
    }
    if mismatches:
        first = dict(mismatches[0])
        first["bar"] = _bar_context(bars, first["idx"])
        if params is not None:
            closes = [b.close for b in bars]
            fast = sma(closes, int(params["fast_ma"]))
            slow = sma(closes, int(params["slow_ma"]))
            i = first["idx"]
            f = fast[i]
            s = slow[i]
            first["hand_calc"] = {
                "fast": f,
                "slow": s,
                "gap": (abs(f - s) / s if f is not None and s else None),
                "trend": (1 if f > s else -1) if f is not None and s is not None else None,
                "min_momentum_pct": float(params["min_momentum_pct"]),
                "allow_short": bool(params.get("allow_short", False)),
            }
        result["first_divergence"] = first
        result["mismatches_sample"] = mismatches[:10]
    return result


def _k_trade_dict(trade) -> dict:
    if isinstance(trade, dict):
        return dict(trade)
    return {f.name: getattr(trade, f.name) for f in fields(trade)}


def compare_trades(k_trades, bt_trades, bars, end_idx) -> dict:
    """Stage 2: trade timestamps, sides, sizes, prices, fees, funding, PnL."""
    k_list = [_k_trade_dict(t) for t in k_trades]
    b_list = [dict(t) for t in bt_trades]
    mismatches = []
    exact_fills = 0
    if len(k_list) != len(b_list):
        mismatches.append(
            {
                "kind": "trade_count",
                "kestrel": len(k_list),
                "backtrader": len(b_list),
            }
        )
    for i in range(min(len(k_list), len(b_list))):
        k = k_list[i]
        b = b_list[i]
        core_fields = ("entry_idx", "exit_idx", "entry_time", "exit_time", "side",
                       "exit_reason")
        bad = {}
        for name in core_fields:
            if k[name] != b[name]:
                bad[name] = {"kestrel": k[name], "backtrader": b[name]}
        for name in ("units", "entry_price", "exit_price"):
            if abs(k[name] - b[name]) > _rounding_tol(b[name], PRICE_QUANTUM):
                bad[name] = {"kestrel": k[name], "backtrader": b[name]}
        for name in ("fees", "funding", "gross_pnl", "pnl"):
            if abs(k[name] - b[name]) > _rounding_tol(b[name], MONEY_QUANTUM):
                bad[name] = {"kestrel": k[name], "backtrader": b[name]}
        if bad:
            mismatches.append({"trade_index": i, "kestrel": k, "backtrader": b,
                               "fields": bad})
        else:
            exact_fills += 1

    # Entry/exit overlap statistics, like hlbot's crosscheck.
    b_entry_idx_sides = {}
    for t in b_list:
        b_entry_idx_sides.setdefault(t["entry_idx"], set()).add(t["side"])
    exact_entry = sum(
        1 for t in k_list if t["side"] in b_entry_idx_sides.get(t["entry_idx"], set())
    )
    near_entry = sum(
        1
        for t in k_list
        if any(
            t["side"] in b_entry_idx_sides.get(t["entry_idx"] + d, set())
            for d in (-1, 0, 1)
        )
    )
    exact_exit = sum(
        1
        for k, b in zip(k_list, b_list)
        if k["exit_idx"] == b["exit_idx"] and k["exit_reason"] == b["exit_reason"]
    )

    result = {
        "ok": not mismatches,
        "kestrel_trades": len(k_list),
        "backtrader_trades": len(b_list),
        "exact_entry_matches": exact_entry,
        "within_1_bar_matches": near_entry,
        "exact_exit_matches": exact_exit,
        "exact_fill_matches": exact_fills,
        "mismatch_count": len(mismatches),
        "first_divergence": None,
    }
    if mismatches:
        first = mismatches[0]
        detail = dict(first)
        if "kestrel" in first and "backtrader" in first and "trade_index" in first:
            k = first["kestrel"]
            b = first["backtrader"]
            detail["entry_bar"] = _bar_context(bars, k["entry_idx"])
            exit_ctx_idx = k["exit_idx"] if k["exit_idx"] < end_idx else end_idx - 1
            detail["exit_bar"] = _bar_context(bars, exit_ctx_idx)
        result["first_divergence"] = detail
        result["mismatches_sample"] = mismatches[:5]
    return result


def _profit_factor(wins: list[float], losses: list[float]):
    if losses:
        return sum(wins) / abs(sum(losses))
    if wins:
        return None
    return None


def metrics_from_backtrader(trades, equity_curve, initial_capital) -> dict:
    """Mirror kestrel.backtest._compute_metrics over backtrader's results.

    Kestrel derives trade-based metrics from the *rounded* Trade fields (pnl to
    4 decimals, fees/funding to 4), so round backtrader's raw trade numbers the
    same way before computing win rate, profit factor and cost totals.
    """
    eq = [float(v) for _, v in equity_curve]
    pnls = [round(float(t["pnl"]), 4) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    peak = float(initial_capital)
    max_dd = 0.0
    for value in eq:
        if value > peak:
            peak = value
        if peak > 0:
            dd = (peak - value) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    end = eq[-1] if eq else float(initial_capital)
    profit_factor = _profit_factor(wins, losses) if trades else None
    if profit_factor is not None:
        profit_factor = round(profit_factor, 3)
    total_fees = round(sum(round(float(t["fees"]), 4) for t in trades), 2)
    total_funding = round(sum(round(float(t["funding"]), 4) for t in trades), 2)
    return {
        "trades": len(trades),
        "win_rate_pct": round(len(wins) / len(trades) * 100.0, 1) if trades else 0.0,
        "profit_factor": profit_factor,
        "total_return_pct": round((end / initial_capital - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "final_equity": round(end, 2),
        "total_fees": total_fees,
        "total_funding": total_funding,
    }


def _metric_close(name: str, k, b) -> bool:
    if k is None and b is None:
        return True
    if k is None or b is None:
        return False
    if name == "trades":
        return int(k) == int(b)
    return abs(b - k) <= METRIC_TOLERANCES[name]


def compare_metrics(kestrel_result, bt_strat, initial_capital) -> dict:
    k_metrics = kestrel_result.metrics
    b_metrics = metrics_from_backtrader(
        bt_strat.trades, bt_strat.equity_curve, initial_capital
    )
    names = ("trades", "win_rate_pct", "profit_factor", "total_return_pct",
             "max_drawdown_pct", "final_equity", "total_fees", "total_funding")
    rows = {}
    mismatches = []
    for name in names:
        kv = k_metrics.get(name)
        bv = b_metrics.get(name)
        ok = _metric_close(name, kv, bv)
        delta = (bv - kv) if isinstance(kv, (int, float)) and isinstance(bv, (int, float)) else None
        rows[name] = {"kestrel": kv, "backtrader": bv, "delta": delta, "within_tolerance": ok}
        if not ok:
            mismatches.append({"metric": name, "kestrel": kv, "backtrader": bv})
    return {"ok": not mismatches, "rows": rows, "mismatches": mismatches}


def run_crosscheck(
    bars,
    params,
    costs,
    initial_capital,
    funding_bps_per_day,
    start_idx,
    end_idx,
    *,
    save_feed=None,
) -> dict:
    """Run both engines on identical bars and compare in three stages."""
    if bt is None:
        raise RuntimeError(SKIP_MESSAGE)
    kestrel_result = run_backtest(
        bars,
        params,
        costs,
        start_idx=start_idx,
        end_idx=end_idx,
        initial_capital=initial_capital,
        funding_bps_per_day=funding_bps_per_day,
    )
    bt_strat = run_backtrader(
        bars,
        params,
        costs,
        initial_capital,
        funding_bps_per_day,
        start_idx,
        end_idx,
        feed_path=save_feed,
    )
    ref_desired = kestrel_desired_series(
        bars, params, costs, funding_bps_per_day, start_idx, end_idx,
        kestrel_result.trades,
    )
    stage1 = compare_signals(
        ref_desired, bt_strat.desired_by_idx, bars, start_idx, end_idx, params
    )
    report = {
        "window": [start_idx, end_idx],
        "bars_in_window": end_idx - start_idx,
        "params": dict(params),
        "costs": dict(costs),
        "initial_capital": float(initial_capital),
        "funding_bps_per_day": float(funding_bps_per_day),
        "stage1_signals": stage1,
        "ok": False,
    }
    if not stage1["ok"]:
        # Discipline: do not compare fills or P&L until signals match 100%.
        return report
    stage2 = compare_trades(kestrel_result.trades, bt_strat.trades, bars, end_idx)
    stage3 = compare_metrics(kestrel_result, bt_strat, initial_capital)
    report["stage2_trades"] = stage2
    report["stage3_metrics"] = stage3
    report["kestrel_trades"] = [_k_trade_dict(t) for t in kestrel_result.trades]
    report["backtrader_trades"] = [dict(t) for t in bt_strat.trades]
    report["equity_curve_match"] = {
        "kestrel_points": len(kestrel_result.equity_curve),
        "backtrader_points": len(bt_strat.equity_curve),
    }
    report["ok"] = stage1["ok"] and stage2["ok"] and stage3["ok"]
    return report


def format_report(report: dict) -> str:
    lines = []
    w = report["window"]
    lines.append(
        f"kestrel cross-check: window=[{w[0]}:{w[1]}] ({report['bars_in_window']} bars) "
        f"capital={report['initial_capital']:g} "
        f"fee={report['costs'].get('fee_bps', 0.0):g}bps "
        f"slip={report['costs'].get('slippage_bps', 0.0):g}bps "
        f"funding={report['funding_bps_per_day']:g}bps/day"
    )
    s1 = report["stage1_signals"]
    lines.append("[1/3] signals")
    lines.append(
        f"  desired positions: {s1['bars_identical']}/{s1['bars_compared']} bars identical"
    )
    lines.append(
        f"  signal bars (desired != 0): kestrel {s1['kestrel_signal_bars']}, "
        f"backtrader {s1['backtrader_signal_bars']}, "
        f"identical timestamps {s1['signals_identical']}"
    )
    if not s1["ok"]:
        d = s1["first_divergence"]
        if d:
            bar = d["bar"]
            lines.append(
                f"  SIGNAL MISMATCH at bar {d['idx']} ({d['ts']}): "
                f"kestrel desired {d['kestrel']} vs backtrader {d['backtrader']}"
            )
            lines.append(
                f"    bar ohlc: open={bar['open']} high={bar['high']} "
                f"low={bar['low']} close={bar['close']}"
            )
            hc = d.get("hand_calc")
            if hc:
                lines.append(
                    f"    hand-calc: fast={hc['fast']} slow={hc['slow']} "
                    f"gap={hc['gap']} trend={hc['trend']} "
                    f"min_momentum_pct={hc['min_momentum_pct']} "
                    f"allow_short={hc['allow_short']}"
                )
        lines.append("  refusing to compare fills/P&L until signals match 100%")
        lines.append("FAIL")
        return "\n".join(lines)
    s2 = report["stage2_trades"]
    lines.append("[2/3] fills and trades")
    lines.append(
        f"  trades: kestrel {s2['kestrel_trades']}, backtrader {s2['backtrader_trades']}"
    )
    if s2["kestrel_trades"]:
        lines.append(
            f"  entries: exact {s2['exact_entry_matches']}/{s2['kestrel_trades']}, "
            f"within 1 bar {s2['within_1_bar_matches']}, "
            f"exits exact {s2['exact_exit_matches']}/{s2['kestrel_trades']}"
        )
        lines.append(
            f"  fills: exact {s2['exact_fill_matches']}/{s2['kestrel_trades']}, "
            f"mismatches {s2['mismatch_count']}"
        )
    if not s2["ok"]:
        d = s2["first_divergence"]
        if d and "trade_index" in d:
            lines.append(f"  TRADE MISMATCH at trade #{d['trade_index']}: {d['fields']}")
            lines.append(f"    kestrel:    {d['kestrel']}")
            lines.append(f"    backtrader: {d['backtrader']}")
            for key in ("entry_bar", "exit_bar"):
                if key in d:
                    bar = d[key]
                    lines.append(
                        f"    {key} {bar['idx']} ({bar['ts']}): open={bar['open']} "
                        f"high={bar['high']} low={bar['low']} close={bar['close']}"
                    )
        elif d:
            lines.append(f"  TRADE MISMATCH: {d}")
    s3 = report["stage3_metrics"]
    lines.append("[3/3] metrics")
    lines.append(f"  {'metric':18s} {'kestrel':>12s} {'backtrader':>12s} {'delta':>12s}")
    for name, row in s3["rows"].items():
        kv = row["kestrel"]
        bv = row["backtrader"]
        delta = row["delta"]
        ks = "-" if kv is None else f"{kv:.6g}" if isinstance(kv, float) else str(kv)
        bs = "-" if bv is None else f"{bv:.6g}" if isinstance(bv, float) else str(bv)
        ds = "-" if delta is None else f"{delta:+.6g}"
        flag = "" if row["within_tolerance"] else "  <-- outside tolerance"
        lines.append(f"  {name:18s} {ks:>12s} {bs:>12s} {ds:>12s}{flag}")
    lines.append("OK: parity within tolerance" if report["ok"] else "FAIL")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bars", help="CSV bars path (kestrel.data.load_csv format)")
    parser.add_argument("--synthetic", type=int, default=0,
                        help="use generate_synthetic(N, seed=--seed) instead of --bars")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategy-config", default=None,
                        help="state/config.json with params/costs/capital/funding")
    parser.add_argument("--window", choices=("all", "train", "validation", "test"),
                        default="test")
    parser.add_argument("--start-idx", type=int, default=None)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--initial-capital", type=float, default=None)
    parser.add_argument("--no-stops", action="store_true",
                        help="zero stop_loss_pct/take_profit_pct in both engines")
    parser.add_argument("--no-funding", action="store_true",
                        help="zero funding in both engines")
    parser.add_argument("--out", default=None, help="directory for result.json and feed CSV")
    args = parser.parse_args(argv)

    if bt is None:
        print(SKIP_MESSAGE)
        return 0
    problem = backtrader_compat_error()
    if problem:
        print(f"ERROR: {problem}")
        return 2
    if not args.bars and args.synthetic <= 0:
        parser.error("provide --bars PATH or --synthetic N")
    if args.bars and args.synthetic > 0:
        parser.error("provide only one of --bars / --synthetic")

    if args.bars:
        bars = load_csv(args.bars)
        label = args.bars
    else:
        bars = generate_synthetic(args.synthetic, seed=args.seed)
        label = f"synthetic(n={args.synthetic}, seed={args.seed})"

    if args.strategy_config:
        config = load_strategy_config(args.strategy_config)
    else:
        config = {
            "params": dict(DEFAULT_PARAMS),
            "costs": dict(DEFAULT_COSTS),
            "initial_capital": 10000.0,
            "funding_bps_per_day": 0.0,
        }
    params = dict(config["params"])
    costs = dict(config["costs"])
    initial_capital = (
        float(args.initial_capital)
        if args.initial_capital is not None
        else float(config["initial_capital"])
    )
    funding = float(config["funding_bps_per_day"])
    if args.no_stops:
        params["stop_loss_pct"] = 0.0
        params["take_profit_pct"] = 0.0
    if args.no_funding:
        funding = 0.0

    start_idx, end_idx = resolve_window(
        len(bars), args.window, args.start_idx, args.end_idx
    )

    out_dir = Path(args.out) if args.out else None
    feed_path = out_dir / "backtrader_feed.csv" if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    report = run_crosscheck(
        bars,
        params,
        costs,
        initial_capital,
        funding,
        start_idx,
        end_idx,
        save_feed=feed_path,
    )
    report["source"] = label
    report["window_name"] = args.window
    print(format_report(report))
    if out_dir:
        (out_dir / "result.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
        )
        print(f"\nwrote {out_dir / 'result.json'} and {feed_path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
