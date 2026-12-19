import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kestrel.backtest import Trade
from kestrel.cli import cmd_research
from kestrel.config import init_state
from kestrel.cost_engine import cost_summary
from kestrel.data import Bar, save_bars_csv
from kestrel.research import (
    evaluate_dataset,
    moving_block_bootstrap,
    run_research_pipeline,
    slope_block_bootstrap,
    trade_bps,
)

PARAMS = {
    "fast_ma": 10,
    "slow_ma": 30,
    "min_momentum_pct": 0.0,
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.12,
    "position_size_pct": 0.5,
    "allow_short": True,
}
COSTS = {"fee_bps": 4.5, "slippage_bps": 5.0}


def make_bars(n: int = 500, seed: int = 7) -> list[Bar]:
    import random

    rng = random.Random(seed)
    start = datetime(2020, 1, 1)
    price = 100.0
    bars = []
    trend = 0.002
    for i in range(n):
        if i % 60 == 0:
            trend = -trend
        price *= 1.0 + trend + rng.gauss(0.0, 0.012)
        price = max(price, 1.0)
        bars.append(
            Bar(
                ts=start + timedelta(days=i),
                open=price,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                volume=1000.0,
            )
        )
    return bars


class ResearchPipelineTests(unittest.TestCase):
    def test_trade_bps_matches_cost_summary(self):
        trades = [
            Trade(
                entry_idx=0,
                exit_idx=5,
                entry_time="2020-01-01",
                exit_time="2020-01-06",
                side="long",
                entry_price=100.0,
                exit_price=105.0,
                units=2.0,
                gross_pnl=10.0,
                fees=0.5,
                pnl=9.3,
                exit_reason="signal",
                funding=0.2,
            ),
            Trade(
                entry_idx=6,
                exit_idx=10,
                entry_time="2020-01-07",
                exit_time="2020-01-11",
                side="short",
                entry_price=100.0,
                exit_price=102.0,
                units=1.0,
                gross_pnl=-2.0,
                fees=0.2,
                pnl=-2.2,
                exit_reason="stop",
                funding=0.0,
            ),
        ]
        g, c, n = trade_bps(trades)
        summary = cost_summary(trades)
        self.assertAlmostEqual(sum(g) / len(g), summary["avg_gross_bps"], places=2)
        self.assertAlmostEqual(sum(c) / len(c), summary["avg_cost_bps"], places=2)
        self.assertAlmostEqual(sum(n) / len(n), summary["avg_net_bps"], places=2)

    def test_moving_block_bootstrap_deterministic_and_handles_edge_cases(self):
        empty = moving_block_bootstrap([], block_size=5, n_boot=100, seed=1)
        self.assertEqual(empty["n"], 0)
        self.assertEqual(empty["mean"], 0.0)

        single = moving_block_bootstrap([12.5], block_size=5, n_boot=100, seed=1)
        self.assertEqual(single["n"], 1)
        self.assertEqual(single["ci95_low"], 12.5)
        self.assertEqual(single["ci95_high"], 12.5)

        vals = [10.0] * 10 + [-10.0] * 10 + [10.0] * 10 + [-10.0] * 10
        a = moving_block_bootstrap(vals, block_size=8, n_boot=300, seed=99)
        b = moving_block_bootstrap(vals, block_size=8, n_boot=300, seed=99)
        self.assertEqual(a, b)
        iid = moving_block_bootstrap(vals, block_size=1, n_boot=300, seed=99)
        self.assertGreater(a["boot_se"], iid["boot_se"])

    def test_slope_bootstrap_is_deterministic_and_uses_horizon_block(self):
        bars = make_bars(400, seed=3)
        r1 = slope_block_bootstrap(bars, 10, 30, horizon=20, n_boot=200, seed=11)
        r2 = slope_block_bootstrap(bars, 10, 30, horizon=20, n_boot=200, seed=11)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["block_size"], 20)
        self.assertGreater(r1["boot_se"], r1["naive_se"])
        self.assertIsInstance(r1["spans_zero"], bool)

    def test_walk_forward_has_no_future_leakage(self):
        bars = make_bars(450, seed=5)
        mutated = list(bars)
        last_fold_start = evaluate_dataset(
            "a", bars, PARAMS, COSTS, horizon=10, n_folds=3, cost_multiples=(1.0,), n_boot=50
        )["walk_forward"]["folds"][-1]["test_window"][0]
        for i in range(last_fold_start, len(mutated)):
            b = mutated[i]
            mutated[i] = Bar(b.ts, b.open * 3, b.high * 3, b.low * 3, b.close * 3, b.volume)
        base = evaluate_dataset(
            "a", bars, PARAMS, COSTS, horizon=10, n_folds=3, cost_multiples=(1.0,), n_boot=50
        )
        alt = evaluate_dataset(
            "a", mutated, PARAMS, COSTS, horizon=10, n_folds=3, cost_multiples=(1.0,), n_boot=50
        )
        for k in range(2):
            self.assertEqual(
                base["walk_forward"]["folds"][k]["model_slope"],
                alt["walk_forward"]["folds"][k]["model_slope"],
            )
            self.assertEqual(
                base["walk_forward"]["folds"][k]["model_intercept"],
                alt["walk_forward"]["folds"][k]["model_intercept"],
            )

    def test_cost_stress_raises_cost_bps_and_pipeline_pools_assets(self):
        a = make_bars(500, seed=1)
        b = make_bars(500, seed=2)
        res = run_research_pipeline(
            [("asset_a", a), ("asset_b", b)],
            PARAMS,
            COSTS,
            horizon=15,
            n_folds=3,
            cost_multiples=(1.0, 2.0),
            n_boot=100,
            seed=42,
        )
        self.assertEqual(len(res["assets"]), 2)
        p1 = res["pooled_cost_stress"]["1x"]["gate_off"]
        p2 = res["pooled_cost_stress"]["2x"]["gate_off"]
        self.assertEqual(
            p1["trades"],
            res["assets"][0]["cost_stress"]["1x"]["gate_off"]["trades"]
            + res["assets"][1]["cost_stress"]["1x"]["gate_off"]["trades"],
        )
        self.assertGreater(p1["trades"], 0)
        self.assertGreater(p2["avg_cost_bps"], p1["avg_cost_bps"])

    def test_cmd_research_json_and_text_leave_state_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            state_dir = p / "state"
            csv_a = p / "a.csv"
            csv_b = p / "b.csv"
            save_bars_csv(make_bars(400, seed=10), csv_a)
            save_bars_csv(make_bars(400, seed=20), csv_b)
            init_state(state_dir, csv_a)
            before = {
                f.name: f.read_bytes() for f in state_dir.iterdir() if f.is_file()
            }
            args = argparse.Namespace(
                state=str(state_dir),
                dataset=[f"alpha={csv_a}", f"beta={csv_b}"],
                horizon=15,
                folds=3,
                cost_multiples="1,1.5",
                bootstrap_iters=50,
                seed=7,
                json=True,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cmd_research(args)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual([a["name"] for a in payload["assets"]], ["alpha", "beta"])
            self.assertIn("1.5x", payload["pooled_cost_stress"])

            args.json = False
            text_buf = io.StringIO()
            with redirect_stdout(text_buf):
                self.assertEqual(cmd_research(args), 0)
            self.assertIn("[pooled across assets]", text_buf.getvalue())

            after = {
                f.name: f.read_bytes() for f in state_dir.iterdir() if f.is_file()
            }
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
