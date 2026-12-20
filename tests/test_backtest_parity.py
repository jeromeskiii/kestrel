from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.backtest import run_backtest  # noqa: E402
from kestrel.data import Bar, generate_synthetic, split_indices  # noqa: E402
from tools import backtrader_crosscheck as cross  # noqa: E402

skip_without_backtrader = unittest.skipUnless(
    cross.bt is not None,
    "backtrader not installed (optional dev dependency; see tools/backtrader_crosscheck.py)",
)

COSTS = {"fee_bps": 25.0, "slippage_bps": 10.0, "min_edge_cost_multiple": 0.0}
SLIP = COSTS["slippage_bps"] / 10000.0
FEE = COSTS["fee_bps"] / 10000.0
CAPITAL = 10000.0


def make_bars(rows, start=datetime(2024, 1, 1)):
    return [
        Bar(start + timedelta(days=i), o, h, low, c, 1.0)
        for i, (o, h, low, c) in enumerate(rows)
    ]


def base_params(**overrides):
    params = {
        "fast_ma": 1,
        "slow_ma": 2,
        "min_momentum_pct": 0.0,
        "stop_loss_pct": 0.05,
        "take_profit_pct": 0.05,
        "position_size_pct": 0.5,
        "vol_target_pct": 0.0,
        "allow_short": False,
    }
    params.update(overrides)
    return params


def run_parity(bars, params, costs=None, capital=CAPITAL, funding=0.0,
               start_idx=0, end_idx=None):
    if end_idx is None:
        end_idx = len(bars)
    return cross.run_crosscheck(
        bars,
        params,
        dict(COSTS if costs is None else costs),
        capital,
        funding,
        start_idx,
        end_idx,
    )


@skip_without_backtrader
class BacktestParityFixtureTests(unittest.TestCase):
    def test_gap_through_stop_fills_at_open_in_both_engines(self):
        bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 101, 99.5, 101),
                (101, 102, 100.5, 101.5),
                (95, 96, 94, 95),  # gaps below the stop
                (95, 95.5, 94.5, 95),
            ]
        )
        params = base_params(stop_loss_pct=0.05, take_profit_pct=0.5)
        res = run_backtest(bars, params, COSTS, initial_capital=CAPITAL)
        trade = res.trades[0]
        entry_px = 101 * (1 + SLIP)
        sl = entry_px * (1 - 0.05)
        self.assertEqual(trade.exit_reason, "stop_loss")
        self.assertEqual(trade.exit_idx, 3)
        self.assertAlmostEqual(trade.exit_price, 95 * (1 - SLIP), delta=2e-6)
        self.assertLess(trade.exit_price, sl * (1 - SLIP) - 1.0)

        report = run_parity(bars, params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trade = report["backtrader_trades"][0]
        self.assertEqual(bt_trade["exit_reason"], "stop_loss")
        self.assertEqual(bt_trade["exit_idx"], 3)
        self.assertAlmostEqual(bt_trade["exit_price"], 95 * (1 - SLIP), delta=1e-9)

    def test_gap_through_take_profit_fills_at_open_in_both_engines(self):
        long_bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 101, 99.5, 101),
                (100, 101, 99, 101.5),
                (115, 116, 114, 115),  # gaps above the take-profit
                (115, 115.5, 114.5, 115),
            ]
        )
        params = base_params(stop_loss_pct=0.5, take_profit_pct=0.05)
        res = run_backtest(long_bars, params, COSTS, initial_capital=CAPITAL)
        trade = res.trades[0]
        entry_px = 100 * (1 + SLIP)
        tp = entry_px * (1 + 0.05)
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertEqual(trade.exit_idx, 3)
        # Long TP: fill at max(tp, open), not at the TP price.
        self.assertAlmostEqual(trade.exit_price, 115 * (1 - SLIP), delta=2e-6)
        self.assertGreater(trade.exit_price, tp * (1 - SLIP) + 1.0)

        report = run_parity(long_bars, params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trade = report["backtrader_trades"][0]
        self.assertEqual(bt_trade["exit_reason"], "take_profit")
        self.assertEqual(bt_trade["exit_idx"], 3)
        self.assertAlmostEqual(bt_trade["exit_price"], 115 * (1 - SLIP), delta=1e-9)

        short_bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 100.5, 99, 99),
                (100, 101, 99, 99),
                (85, 86, 84, 85),  # gaps below the short take-profit
                (85, 85.5, 84.5, 85),
            ]
        )
        short_params = base_params(
            stop_loss_pct=0.5, take_profit_pct=0.05, allow_short=True
        )
        res = run_backtest(short_bars, short_params, COSTS, initial_capital=CAPITAL)
        trade = res.trades[0]
        self.assertEqual(trade.side, "short")
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertAlmostEqual(trade.exit_price, 85 * (1 + SLIP), delta=2e-6)

        report = run_parity(short_bars, short_params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trade = report["backtrader_trades"][0]
        self.assertAlmostEqual(bt_trade["exit_price"], 85 * (1 + SLIP), delta=1e-9)

    def test_bar_touching_stop_and_take_profit_resolves_to_stop(self):
        bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 101, 99.5, 101),
                (100, 200, 1, 101),  # entry bar touches both SL and TP
                (101, 101.5, 100.5, 101),
            ]
        )
        params = base_params(stop_loss_pct=0.05, take_profit_pct=0.05)
        res = run_backtest(bars, params, COSTS, initial_capital=CAPITAL)
        trade = res.trades[0]
        entry_px = 100 * (1 + SLIP)
        sl = entry_px * (1 - 0.05)
        self.assertEqual(trade.exit_reason, "stop_loss")
        self.assertEqual(trade.exit_idx, 2)
        self.assertAlmostEqual(trade.exit_price, sl * (1 - SLIP), delta=2e-6)

        report = run_parity(bars, params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trade = report["backtrader_trades"][0]
        self.assertEqual(bt_trade["exit_reason"], "stop_loss")
        self.assertEqual(bt_trade["exit_idx"], 2)
        self.assertAlmostEqual(bt_trade["exit_price"], sl * (1 - SLIP), delta=1e-6)

    def test_short_and_flip_path_matches_backtrader(self):
        bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 102, 99.5, 101),
                (101, 103, 100.5, 102),
                (102, 102.5, 100.5, 101),
                (101, 101.5, 99.5, 100),
                (100, 102, 99.5, 101),
                (101, 102, 100.5, 101.5),
                (101.5, 102, 101, 102),
            ]
        )
        params = base_params(
            stop_loss_pct=0.0, take_profit_pct=0.0, allow_short=True
        )
        res = run_backtest(bars, params, COSTS, initial_capital=CAPITAL)
        self.assertEqual([t.side for t in res.trades], ["long", "short", "long"])
        self.assertEqual([t.entry_idx for t in res.trades], [2, 4, 6])
        self.assertEqual([t.exit_idx for t in res.trades], [4, 6, 7])
        self.assertEqual(
            [t.exit_reason for t in res.trades],
            ["signal", "signal", "end_of_window"],
        )

        report = run_parity(bars, params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trades = report["backtrader_trades"]
        self.assertEqual([t["side"] for t in bt_trades], ["long", "short", "long"])
        self.assertEqual([t["entry_idx"] for t in bt_trades], [2, 4, 6])
        self.assertEqual([t["exit_idx"] for t in bt_trades], [4, 6, 7])

        # Spot / no-short: falling bars never open a short and never flip.
        spot_params = base_params(stop_loss_pct=0.0, take_profit_pct=0.0)
        spot_res = run_backtest(bars, spot_params, COSTS, initial_capital=CAPITAL)
        self.assertTrue(all(t.side == "long" for t in spot_res.trades))
        self.assertEqual([t.entry_idx for t in spot_res.trades], [2, 6])
        spot_report = run_parity(bars, spot_params)
        self.assertTrue(spot_report["ok"], cross.format_report(spot_report))

    def test_end_of_window_forced_close_matches_backtrader(self):
        bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 101, 99.5, 101),
                (100, 101.2, 99.8, 101),
            ]
        )
        params = base_params(stop_loss_pct=0.05, take_profit_pct=0.12)
        res = run_backtest(
            bars, params, COSTS, initial_capital=CAPITAL, end_idx=len(bars)
        )
        trade = res.trades[0]
        self.assertEqual(trade.exit_reason, "end_of_window")
        self.assertEqual(trade.exit_idx, len(bars) - 1)
        self.assertEqual(trade.exit_time, "2024-01-03 00:00:00")
        self.assertAlmostEqual(trade.exit_price, 101 * (1 - SLIP), delta=2e-6)

        report = run_parity(bars, params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trade = report["backtrader_trades"][0]
        self.assertEqual(bt_trade["exit_reason"], "end_of_window")
        self.assertEqual(bt_trade["exit_idx"], len(bars) - 1)
        self.assertEqual(bt_trade["exit_time"], "2024-01-03 00:00:00")
        self.assertAlmostEqual(bt_trade["exit_price"], 101 * (1 - SLIP), delta=1e-9)

    def test_single_trade_fees_and_pnl_match_to_the_cent(self):
        bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 102, 99.5, 101),
                (101, 103, 100.5, 102),
                (102, 102.5, 100.5, 100),
                (100, 101, 99.5, 100),
                (100, 100.5, 99.5, 100),
            ]
        )
        params = base_params(stop_loss_pct=0.0, take_profit_pct=0.0)
        res = run_backtest(bars, params, COSTS, initial_capital=CAPITAL)
        self.assertEqual(len(res.trades), 1)
        trade = res.trades[0]
        self.assertEqual((trade.entry_idx, trade.exit_idx), (2, 4))
        self.assertEqual(trade.exit_reason, "signal")

        # Hand calculation for one round trip at the open with fee + slippage.
        entry_px = 101 * (1 + SLIP)
        exit_px = 100 * (1 - SLIP)
        notional = CAPITAL * params["position_size_pct"] / (1 + FEE)
        units = notional / entry_px
        expected_fees = notional * FEE + units * exit_px * FEE
        expected_gross = (exit_px - entry_px) * units
        expected_pnl = expected_gross - expected_fees
        self.assertAlmostEqual(trade.units, units, delta=1e-6)
        self.assertAlmostEqual(trade.entry_price, entry_px, delta=1e-6)
        self.assertAlmostEqual(trade.exit_price, exit_px, delta=1e-6)
        self.assertAlmostEqual(trade.fees, expected_fees, delta=1e-3)
        self.assertAlmostEqual(trade.pnl, expected_pnl, delta=1e-3)

        report = run_parity(bars, params)
        self.assertTrue(report["ok"], cross.format_report(report))
        bt_trade = report["backtrader_trades"][0]
        self.assertEqual(round(bt_trade["fees"], 2), round(trade.fees, 2))
        self.assertEqual(round(bt_trade["pnl"], 2), round(trade.pnl, 2))
        self.assertEqual(
            round(bt_trade["pnl"], 2), round(res.final_equity - CAPITAL, 2)
        )
        row = report["stage3_metrics"]["rows"]["final_equity"]
        self.assertEqual(
            round(row["backtrader"] - CAPITAL, 2),
            round(row["kestrel"] - CAPITAL, 2),
        )

    def test_synthetic_window_parity_with_funding_vol_target_and_gate(self):
        bars = generate_synthetic(600, seed=11)
        start_idx, end_idx = split_indices(len(bars))["validation"]
        params = {
            "fast_ma": 20,
            "slow_ma": 50,
            "min_momentum_pct": 0.005,
            "stop_loss_pct": 0.05,
            "take_profit_pct": 0.12,
            "position_size_pct": 0.5,
            "vol_target_pct": 0.15,
            "allow_short": True,
        }
        costs = {"fee_bps": 10.0, "slippage_bps": 5.0, "min_edge_cost_multiple": 0.0}
        report = run_parity(
            bars, params, costs=costs, capital=CAPITAL, funding=3.0,
            start_idx=start_idx, end_idx=end_idx,
        )
        self.assertTrue(report["ok"], cross.format_report(report))
        self.assertTrue(report["stage1_signals"]["signals_identical"])
        self.assertGreater(report["stage2_trades"]["kestrel_trades"], 0)

        gated_costs = {**costs, "min_edge_cost_multiple": 1.5}
        gated_report = run_parity(
            bars, params, costs=gated_costs, capital=CAPITAL, funding=3.0,
            start_idx=start_idx, end_idx=end_idx,
        )
        self.assertTrue(gated_report["ok"], cross.format_report(gated_report))

    def test_signal_mismatch_gate_reports_first_diverging_bar(self):
        bars = make_bars(
            [
                (100, 100.5, 99.5, 100),
                (100, 101, 99.5, 101),
                (101, 102, 100.5, 102),
            ]
        )
        result = cross.compare_signals({0: None, 1: 1, 2: 1}, {0: None, 1: 1, 2: -1},
                                       bars, 0, 3)
        self.assertFalse(result["ok"])
        self.assertEqual(result["first_divergence"]["idx"], 2)
        self.assertEqual(result["first_divergence"]["kestrel"], 1)
        self.assertEqual(result["first_divergence"]["backtrader"], -1)


if __name__ == "__main__":
    unittest.main()
