"""Property-based invariants for backtest accounting, cost gate and risk limits.

Requires the optional `hypothesis` dev dependency; skipped when missing.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_HYPOTHESIS = False

    class _MissingHypothesisStrategy:
        """No-op stand-in so module-level decorators still evaluate on import."""

        def __getattr__(self, name):
            return lambda *a, **kw: None

        def composite(self, fn):
            return lambda *a, **kw: None

    st = _MissingHypothesisStrategy()

    def given(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator

    def settings(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator

from kestrel.backtest import run_backtest, sma  # noqa: E402
from kestrel.cost_engine import (  # noqa: E402
    entry_passes_cost_gate,
    round_trip_cost_pct,
)
from kestrel.data import Bar  # noqa: E402
from kestrel.risk import (  # noqa: E402
    RiskHaltError,
    RiskLimitError,
    check_order_allowed,
    set_manual_halt,
)

skip_without_hypothesis = unittest.skipUnless(
    HAS_HYPOTHESIS, "hypothesis not installed (optional dev dependency)"
)

START = datetime(2024, 1, 1)
EPS = 1e-6

# Scale example counts for deeper local hunts: KESTREL_HYPOTHESIS_SCALE=10.
SCALE = max(1, int(os.environ.get("KESTREL_HYPOTHESIS_SCALE", "1")))

if HAS_HYPOTHESIS:
    BACKTEST_SETTINGS = settings(
        max_examples=150 * SCALE,
        deadline=None,
        database=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    RISK_SETTINGS = settings(max_examples=40 * SCALE, deadline=None, database=None)
    PURE_SETTINGS = settings(max_examples=200 * SCALE, deadline=None, database=None)

    @st.composite
    def bar_series(draw, min_len=30, max_len=70):
        """Valid OHLC bars with overnight gaps and wide intrabar ranges."""
        n = draw(st.integers(min_len, max_len))
        price = draw(st.floats(5.0, 5000.0))
        bars = []
        for i in range(n):
            gap = draw(st.floats(-0.25, 0.25)) if draw(st.booleans()) else 0.0
            open_ = max(price * (1.0 + gap), 0.01)
            close = max(open_ * (1.0 + draw(st.floats(-0.12, 0.12))), 0.01)
            high = max(open_, close) * (1.0 + draw(st.floats(0.0, 0.15)))
            low = min(open_, close) * (1.0 - draw(st.floats(0.0, 0.15)))
            bars.append(Bar(START + timedelta(days=i), open_, high, low, close, 1.0))
            price = close
        return bars

    @st.composite
    def strategy_params(draw, allow_short=None):
        fast = draw(st.integers(1, 5))
        return {
            "fast_ma": fast,
            "slow_ma": draw(st.integers(fast + 1, 12)),
            "min_momentum_pct": draw(st.floats(0.0, 0.02)),
            "stop_loss_pct": draw(st.one_of(st.just(0.0), st.floats(0.005, 0.2))),
            "take_profit_pct": draw(st.one_of(st.just(0.0), st.floats(0.005, 0.3))),
            "position_size_pct": draw(st.floats(0.05, 1.0)),
            "vol_target_pct": draw(st.one_of(st.just(0.0), st.floats(0.1, 2.0))),
            "allow_short": draw(st.booleans()) if allow_short is None else allow_short,
        }

    cost_models = st.fixed_dictionaries(
        {
            "fee_bps": st.floats(0.0, 100.0),
            "slippage_bps": st.floats(0.0, 100.0),
            "min_edge_cost_multiple": st.one_of(st.just(0.0), st.floats(0.1, 5.0)),
        }
    )
    funding_rates = st.floats(-20.0, 50.0)
else:
    def _identity(fn):
        return fn

    def _noop_strategy(*a, **kw):
        return None

    BACKTEST_SETTINGS = RISK_SETTINGS = PURE_SETTINGS = _identity
    bar_series = strategy_params = _noop_strategy
    cost_models = None
    funding_rates = None


def _rel(value: float) -> float:
    return EPS * max(1.0, abs(value))


class ProfitFactorRegression(unittest.TestCase):
    def test_zero_pnl_trades_do_not_divide_by_zero(self):
        """Flat prices and zero costs yield only zero-pnl trades (found by Hypothesis)."""
        flat = [Bar(START + timedelta(days=i), 10.0, 10.0, 10.0, 10.0, 1.0) for i in range(40)]
        flat[5] = Bar(flat[5].ts, 10.0, 11.0, 10.0, 11.0, 1.0)  # trend up, then flat
        params = {
            "fast_ma": 1, "slow_ma": 2, "min_momentum_pct": 0.0,
            "stop_loss_pct": 0.0, "take_profit_pct": 0.0,
            "position_size_pct": 1.0, "vol_target_pct": 0.0, "allow_short": False,
        }
        result = run_backtest(flat, params, {"fee_bps": 0.0, "slippage_bps": 0.0})
        self.assertIsNone(result.metrics.get("profit_factor"))


@skip_without_hypothesis
class BacktestAccountingProperties(unittest.TestCase):
    @BACKTEST_SETTINGS
    @given(
        bars=bar_series(),
        params=strategy_params(),
        costs=cost_models,
        funding=funding_rates,
        capital=st.floats(100.0, 1_000_000.0),
    )
    def test_final_equity_is_initial_plus_trade_pnl(
        self, bars, params, costs, funding, capital
    ):
        result = run_backtest(
            bars, params, costs, initial_capital=capital, funding_bps_per_day=funding
        )
        total = capital + sum(t.pnl for t in result.trades)
        tolerance = 1e-3 * (len(result.trades) + 1) + 1e-9 * capital
        self.assertAlmostEqual(result.final_equity, total, delta=tolerance)

    @BACKTEST_SETTINGS
    @given(bars=bar_series(), params=strategy_params(), costs=cost_models)
    def test_trades_have_positive_notional_and_never_overlap(
        self, bars, params, costs
    ):
        trades = run_backtest(bars, params, costs).trades
        previous_exit = -1
        for t in trades:
            self.assertGreater(t.units, 0.0)
            self.assertGreater(t.entry_price, 0.0)
            self.assertGreater(t.exit_price, 0.0)
            self.assertGreaterEqual(t.fees, 0.0)
            self.assertLessEqual(t.entry_idx, t.exit_idx)
            self.assertGreaterEqual(t.entry_idx, previous_exit)
            previous_exit = t.exit_idx
            if not params["allow_short"]:
                self.assertEqual(t.side, "long")

    @BACKTEST_SETTINGS
    @given(
        bars=bar_series(),
        params=strategy_params(),
        costs=cost_models,
        capital=st.floats(100.0, 1_000_000.0),
    )
    def test_sizing_never_exceeds_cash(self, bars, params, costs, capital):
        fee_rate = costs["fee_bps"] / 10000.0
        trades = run_backtest(bars, params, costs, initial_capital=capital).trades
        cash = capital
        for i, t in enumerate(trades):
            # Trade fields are rounded (pnl 4dp, units 6dp), so reconstruction drifts.
            slack = _rel(cash) + 1e-3 * (i + 1) + 1e-6 * t.entry_price
            spent = t.units * t.entry_price * (1.0 + fee_rate)
            self.assertLessEqual(spent, params["position_size_pct"] * cash + slack)
            self.assertLessEqual(spent, cash + slack)
            cash += t.pnl

    @BACKTEST_SETTINGS
    @given(
        bars=bar_series(),
        params=strategy_params(allow_short=False),
        costs=cost_models,
    )
    def test_long_only_equity_stays_positive(self, bars, params, costs):
        result = run_backtest(bars, params, costs)
        for _, equity in result.equity_curve:
            self.assertGreater(equity, 0.0)


@skip_without_hypothesis
class BacktestFillProperties(unittest.TestCase):
    @BACKTEST_SETTINGS
    @given(
        bars=bar_series(),
        params=strategy_params(),
        costs=cost_models,
    )
    def test_stop_and_target_fills_are_adverse_and_inside_the_bar(
        self, bars, params, costs
    ):
        slip = costs["slippage_bps"] / 10000.0
        stop = params["stop_loss_pct"]
        target = params["take_profit_pct"]
        for t in run_backtest(bars, params, costs).trades:
            bar = bars[t.exit_idx]
            raw_exit = (
                t.exit_price / (1.0 - slip) if t.side == "long"
                else t.exit_price / (1.0 + slip)
            )
            tol = _rel(raw_exit) + 1e-5
            # Exit prices come from the bar's own range (a gap fills at the open).
            if t.exit_reason in ("stop_loss", "take_profit"):
                self.assertGreaterEqual(raw_exit, bar.low - tol)
                self.assertLessEqual(raw_exit, bar.high + tol)
            if t.exit_reason == "stop_loss" and t.side == "long":
                level = t.entry_price * (1.0 - stop)
                self.assertLessEqual(raw_exit, min(level, bar.open) + tol)
            elif t.exit_reason == "stop_loss":
                level = t.entry_price * (1.0 + stop)
                self.assertGreaterEqual(raw_exit, max(level, bar.open) - tol)
            elif t.exit_reason == "take_profit" and t.side == "long":
                level = t.entry_price * (1.0 + target)
                self.assertGreaterEqual(raw_exit, max(level, bar.open) - tol)
            elif t.exit_reason == "take_profit":
                level = t.entry_price * (1.0 - target)
                self.assertLessEqual(raw_exit, min(level, bar.open) + tol)

    @BACKTEST_SETTINGS
    @given(
        bars=bar_series(),
        params=strategy_params(),
        costs=cost_models,
    )
    def test_stop_wins_when_bar_touches_both_levels(self, bars, params, costs):
        stop = params["stop_loss_pct"]
        target = params["take_profit_pct"]
        for t in run_backtest(bars, params, costs).trades:
            if t.exit_reason != "take_profit":
                continue
            bar = bars[t.exit_idx]
            if stop > 0 and t.side == "long":
                self.assertGreater(bar.low, t.entry_price * (1.0 - stop) - _rel(bar.low))
            elif stop > 0:
                self.assertLess(bar.high, t.entry_price * (1.0 + stop) + _rel(bar.high))
            self.assertGreater(target, 0.0)

    @given(
        entry=st.floats(10.0, 1000.0),
        stop=st.floats(0.01, 0.2),
        target=st.floats(0.01, 0.3),
        slippage=st.floats(0.0, 100.0),
    )
    @PURE_SETTINGS
    def test_wide_bar_through_both_levels_exits_at_stop(
        self, entry, stop, target, slippage
    ):
        """Directed case: the bar after entry spans both SL and TP."""
        open_ = 100.0
        rows = [open_] * 6
        bars = [
            Bar(START + timedelta(days=i), p, p, p, p, 1.0) for i, p in enumerate(rows)
        ]
        # Trend turns up at bar 2 (fast>slow) -> entry fills at bar 3's open.
        bars[2] = Bar(bars[2].ts, open_, open_ * 1.1, open_, open_ * 1.1, 1.0)
        bars[3] = Bar(
            bars[3].ts,
            open_,
            open_ * (1.0 + target + 0.05),
            open_ * (1.0 - stop - 0.05),
            open_,
            1.0,
        )
        params = {
            "fast_ma": 1,
            "slow_ma": 2,
            "min_momentum_pct": 0.0,
            "stop_loss_pct": stop,
            "take_profit_pct": target,
            "position_size_pct": 0.5,
            "vol_target_pct": 0.0,
            "allow_short": False,
        }
        costs = {"fee_bps": 0.0, "slippage_bps": slippage}
        trades = run_backtest(bars, params, costs).trades
        self.assertTrue(trades)
        self.assertEqual(trades[0].entry_idx, 3)
        self.assertEqual(trades[0].exit_reason, "stop_loss")


@skip_without_hypothesis
class CostGateProperties(unittest.TestCase):
    @BACKTEST_SETTINGS
    @given(
        bars=bar_series(),
        params=strategy_params(),
        costs=cost_models,
        funding=funding_rates,
    )
    def test_entries_never_clear_below_cost_multiple(
        self, bars, params, costs, funding
    ):
        multiple = costs["min_edge_cost_multiple"]
        required = multiple * round_trip_cost_pct(costs, funding)
        closes = [b.close for b in bars]
        fast = sma(closes, params["fast_ma"])
        slow = sma(closes, params["slow_ma"])
        trades = run_backtest(bars, params, costs, funding_bps_per_day=funding).trades
        for t in trades:
            signal = t.entry_idx - 1
            gap = abs(fast[signal] - slow[signal]) / slow[signal]
            self.assertGreaterEqual(gap + 1e-12, required)

    @PURE_SETTINGS
    @given(
        edge=st.floats(-0.1, 0.5),
        costs=cost_models,
        funding=funding_rates,
        hold_days=st.floats(0.0, 30.0),
    )
    def test_gate_matches_definition(self, edge, costs, funding, hold_days):
        passes = entry_passes_cost_gate(edge, costs, funding, hold_days)
        multiple = costs["min_edge_cost_multiple"]
        if multiple <= 0.0:
            self.assertTrue(passes)
        else:
            required = multiple * round_trip_cost_pct(costs, funding, hold_days)
            self.assertEqual(passes, edge >= required)

    @PURE_SETTINGS
    @given(
        edge=st.floats(0.0, 0.5),
        costs=cost_models,
        funding=st.floats(-50.0, 0.0),
    )
    def test_negative_funding_is_never_credited(self, edge, costs, funding):
        self.assertEqual(
            entry_passes_cost_gate(edge, costs, funding),
            entry_passes_cost_gate(edge, costs, 0.0),
        )

    @PURE_SETTINGS
    @given(
        costs=cost_models,
        extra_fee=st.floats(0.0, 50.0),
        funding=st.floats(0.0, 50.0),
        extra_funding=st.floats(0.0, 50.0),
    )
    def test_round_trip_cost_is_monotonic(self, costs, extra_fee, funding, extra_funding):
        costlier = dict(costs, fee_bps=costs["fee_bps"] + extra_fee)
        self.assertGreaterEqual(
            round_trip_cost_pct(costlier, funding),
            round_trip_cost_pct(costs, funding),
        )
        self.assertGreaterEqual(
            round_trip_cost_pct(costs, funding + extra_funding),
            round_trip_cost_pct(costs, funding),
        )

    @PURE_SETTINGS
    @given(costs=cost_models, funding=funding_rates)
    def test_raising_the_multiple_never_admits_more_entries(self, costs, funding):
        strict = dict(costs, min_edge_cost_multiple=costs["min_edge_cost_multiple"] + 1.0)
        for edge in (0.0, 0.001, 0.01, 0.05):
            if entry_passes_cost_gate(edge, strict, funding):
                self.assertTrue(entry_passes_cost_gate(edge, costs, funding))


@skip_without_hypothesis
class IndicatorProperties(unittest.TestCase):
    @PURE_SETTINGS
    @given(
        values=st.lists(st.floats(0.01, 1e6), min_size=1, max_size=60),
        period=st.integers(1, 20),
    )
    def test_sma_matches_naive_mean(self, values, period):
        out = sma(values, period)
        self.assertEqual(len(out), len(values))
        for i, got in enumerate(out):
            if i < period - 1:
                self.assertIsNone(got)
            else:
                want = sum(values[i - period + 1 : i + 1]) / period
                self.assertAlmostEqual(got, want, delta=_rel(want) * 10)


@skip_without_hypothesis
class RiskLimitProperties(unittest.TestCase):
    ACCOUNT = {
        "equity": 10000.0,
        "initial_capital": 10000.0,
        "total_return_pct": 0.0,
        "max_drawdown_pct": 0.0,
    }

    def cfg(self, **risk):
        return {"risk": risk, "initial_capital": 10000.0}

    @RISK_SETTINGS
    @given(
        cap=st.floats(100.0, 100_000.0),
        current=st.floats(-50.0, 50.0),
        quantity=st.floats(0.001, 50.0),
        price=st.floats(1.0, 5000.0),
        side=st.sampled_from(["buy", "sell"]),
    )
    def test_position_notional_cap_is_exact(self, cap, current, quantity, price, side):
        delta = quantity if side == "buy" else -quantity
        projected = abs(current + delta) * price
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = dict(
                symbol="BTC", side=side, quantity=quantity, price=price,
                current_position_qty=current, account=self.ACCOUNT,
                count_order=False,
            )
            cfg = self.cfg(max_position_notional=cap, max_orders_per_day=0)
            if projected > cap + 1e-6:
                with self.assertRaises(RiskLimitError):
                    check_order_allowed(tmp, cfg, **kwargs)
            else:
                self.assertTrue(check_order_allowed(tmp, cfg, **kwargs)["allowed"])

    @RISK_SETTINGS
    @given(max_orders=st.integers(1, 6), attempts=st.integers(1, 12))
    def test_orders_per_day_cap_admits_exactly_the_cap(self, max_orders, attempts):
        allowed = 0
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(max_position_notional=0.0, max_orders_per_day=max_orders)
            for _ in range(attempts):
                try:
                    check_order_allowed(
                        tmp, cfg, symbol="BTC", side="buy", quantity=1.0,
                        price=100.0, current_position_qty=0.0,
                        account=self.ACCOUNT,
                    )
                    allowed += 1
                except RiskLimitError:
                    pass
        self.assertEqual(allowed, min(max_orders, attempts))

    @RISK_SETTINGS
    @given(
        quantity=st.floats(0.001, 1e6),
        price=st.floats(1.0, 1e6),
        side=st.sampled_from(["buy", "sell"]),
    )
    def test_halt_blocks_new_risk_but_never_reduce_only(self, quantity, price, side):
        with tempfile.TemporaryDirectory() as tmp:
            set_manual_halt(tmp, "property test")
            cfg = self.cfg()
            with self.assertRaises(RiskHaltError):
                check_order_allowed(
                    tmp, cfg, symbol="BTC", side=side, quantity=quantity,
                    price=price, current_position_qty=0.0, account=self.ACCOUNT,
                )
            result = check_order_allowed(
                tmp, cfg, symbol="BTC", side=side, quantity=quantity,
                price=price, reduce_only=True, account=self.ACCOUNT,
            )
            self.assertTrue(result["allowed"])

    @RISK_SETTINGS
    @given(
        total_return=st.floats(-90.0, 50.0),
        floor=st.floats(-60.0, -1.0),
        drawdown=st.floats(0.0, 60.0),
        limit=st.floats(1.0, 50.0),
    )
    def test_failure_floor_and_drawdown_halt_exactly_at_threshold(
        self, total_return, floor, drawdown, limit
    ):
        account = dict(
            self.ACCOUNT, total_return_pct=total_return, max_drawdown_pct=drawdown
        )
        should_halt = total_return <= floor or drawdown >= limit
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(
                failure_floor_pct=floor, max_drawdown_pct=limit,
                max_position_notional=0.0, max_orders_per_day=0,
            )
            kwargs = dict(
                symbol="BTC", side="buy", quantity=1.0, price=100.0,
                current_position_qty=0.0, account=account, count_order=False,
            )
            if should_halt:
                with self.assertRaises(RiskHaltError):
                    check_order_allowed(tmp, cfg, **kwargs)
            else:
                self.assertTrue(check_order_allowed(tmp, cfg, **kwargs)["allowed"])


if __name__ == "__main__":
    unittest.main()
