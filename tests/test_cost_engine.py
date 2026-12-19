from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.backtest import Trade, run_backtest  # noqa: E402
from kestrel.config import init_state  # noqa: E402
from kestrel.cost_engine import (  # noqa: E402
    cost_summary,
    entry_passes_cost_gate,
    round_trip_cost_pct,
)
from kestrel.data import Bar  # noqa: E402
from kestrel.live_state import LivePositionStateMachine  # noqa: E402

COSTS = {"fee_bps": 25.0, "slippage_bps": 10.0}


def trade(units: float, entry: float, gross: float, fees: float, funding: float = 0.0) -> Trade:
    return Trade(
        entry_idx=0,
        exit_idx=1,
        entry_time="",
        exit_time="",
        side="long",
        entry_price=entry,
        exit_price=entry,
        units=units,
        gross_pnl=gross,
        fees=fees,
        pnl=gross - fees - funding,
        exit_reason="signal",
        funding=funding,
    )


def rising_bars(count: int = 200, growth: float = 0.01) -> list[Bar]:
    start = datetime(2026, 1, 1)
    out = []
    for i in range(count):
        px = 100.0 * (1.0 + growth) ** i
        out.append(Bar(start + timedelta(days=i), px, px, px, px, 1000.0))
    return out


class RoundTripCostTests(unittest.TestCase):
    def test_fees_and_slippage_are_paid_on_both_sides(self):
        self.assertAlmostEqual(round_trip_cost_pct(COSTS), 0.007)

    def test_funding_adds_daily_cost_but_negative_funding_is_not_credited(self):
        paid = round_trip_cost_pct(COSTS, funding_bps_per_day=3.0, hold_days=2.0)
        self.assertAlmostEqual(paid, 0.007 + 0.0006)
        received = round_trip_cost_pct(COSTS, funding_bps_per_day=-3.0, hold_days=2.0)
        self.assertAlmostEqual(received, 0.007)


class CostGateTests(unittest.TestCase):
    def test_gate_is_off_by_default(self):
        self.assertTrue(entry_passes_cost_gate(0.0, COSTS))

    def test_edge_must_clear_multiple_of_round_trip_cost(self):
        costs = {**COSTS, "min_edge_cost_multiple": 2.0}  # threshold 1.4%
        self.assertFalse(entry_passes_cost_gate(0.013, costs))
        self.assertTrue(entry_passes_cost_gate(0.014, costs))


class CostSummaryTests(unittest.TestCase):
    def test_reports_gross_cost_and_net_in_bps_of_entry_notional(self):
        # Notional 1000 each: gross 100 bps, costs 20 bps, net 80 bps.
        summary = cost_summary([trade(10.0, 100.0, gross=10.0, fees=2.0)])
        self.assertEqual(summary["gross_pnl_total"], 10.0)
        self.assertEqual(summary["net_pnl_total"], 8.0)
        self.assertEqual(summary["avg_gross_bps"], 100.0)
        self.assertEqual(summary["avg_cost_bps"], 20.0)
        self.assertEqual(summary["avg_net_bps"], 80.0)

    def test_empty_trade_list_is_zeroed(self):
        self.assertEqual(cost_summary([])["net_pnl_total"], 0.0)


class BacktestCostGateTests(unittest.TestCase):
    def _run(self, costs: dict):
        return run_backtest(
            rising_bars(),
            {
                "fast_ma": 10,
                "slow_ma": 30,
                "min_momentum_pct": 0.0,
                "stop_loss_pct": 0.0,
                "take_profit_pct": 0.0,
                "position_size_pct": 0.5,
                "allow_short": False,
            },
            costs,
        )

    def test_gate_off_trades_the_trend(self):
        self.assertGreater(len(self._run({**COSTS}).trades), 0)

    def test_unreachable_multiple_blocks_all_entries(self):
        res = self._run({**COSTS, "min_edge_cost_multiple": 100.0})
        self.assertEqual(res.trades, [])
        self.assertEqual(res.metrics["trades"], 0)

    def test_backtest_metrics_include_gross_and_net(self):
        res = self._run({**COSTS})
        self.assertIn("gross_pnl_total", res.metrics)
        self.assertIn("avg_cost_bps", res.metrics)


class LiveCostGateTests(unittest.TestCase):
    def test_live_gate_blocks_flat_entry_but_not_held_trend(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = init_state(state_dir, Path(tmp) / "bars.csv")
            cfg["costs"] = {**COSTS, "min_edge_cost_multiple": 2.0}
            machine = LivePositionStateMachine(state_dir, cfg)
            costs = cfg["costs"]

            machine.state["position"] = None
            self.assertTrue(machine._blocks_entry_on_cost(1, 0.005, costs))
            self.assertFalse(machine._blocks_entry_on_cost(1, 0.02, costs))

            machine.state["position"] = {"side": "long"}
            self.assertFalse(machine._blocks_entry_on_cost(1, 0.001, costs))
            # A flip is a new entry, so the gate applies to it.
            self.assertTrue(machine._blocks_entry_on_cost(-1, 0.001, costs))


if __name__ == "__main__":
    unittest.main()
