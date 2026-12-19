from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.backtest import run_backtest  # noqa: E402
from kestrel.data import Bar, generate_synthetic  # noqa: E402
from kestrel.edge_model import EdgeModel, fit_edge_model, walk_forward_edge_gate  # noqa: E402

PARAMS = {
    "fast_ma": 10,
    "slow_ma": 30,
    "min_momentum_pct": 0.0,
    "stop_loss_pct": 0.0,
    "take_profit_pct": 0.0,
    "position_size_pct": 0.5,
    "allow_short": False,
}
COSTS = {"fee_bps": 25.0, "slippage_bps": 10.0}


def synthetic(count: int = 600) -> list[Bar]:
    return generate_synthetic(count, seed=3)


def rising_bars(count: int = 200, growth: float = 0.01) -> list[Bar]:
    start = datetime(2026, 1, 1)
    out = []
    for i in range(count):
        px = 100.0 * (1.0 + growth) ** i
        out.append(Bar(start + timedelta(days=i), px, px, px, px, 1000.0))
    return out


class FitTests(unittest.TestCase):
    def test_fit_never_reads_bars_past_the_train_window(self):
        bars = synthetic()
        end = 360
        before = fit_edge_model(bars, 10, 30, 10, 0, end)
        tampered = list(bars)
        for i in range(end, len(tampered)):
            b = tampered[i]
            tampered[i] = replace(b, close=b.close * 50.0, high=b.close * 50.0)
        after = fit_edge_model(tampered, 10, 30, 10, 0, end)
        self.assertEqual(before, after)

    def test_fit_needs_enough_samples(self):
        with self.assertRaises(ValueError):
            fit_edge_model(synthetic(60), 10, 30, 10, 0, 40)

    def test_fit_rejects_nonpositive_horizon(self):
        with self.assertRaises(ValueError):
            fit_edge_model(synthetic(), 10, 30, 0, 0, 360)

    def test_predict_is_intercept_plus_slope_times_gap(self):
        model = EdgeModel(intercept=0.01, slope=0.5, horizon=5, samples=40)
        self.assertAlmostEqual(model.predict(0.02), 0.02)


class BacktestEdgeModelTests(unittest.TestCase):
    def test_fitted_edge_below_cost_blocks_entries(self):
        # Negative predicted edge can never clear a positive cost threshold.
        pessimistic = EdgeModel(intercept=-1.0, slope=0.0, horizon=5, samples=40)
        res = run_backtest(
            rising_bars(),
            PARAMS,
            {**COSTS, "min_edge_cost_multiple": 1.0},
            edge_model=pessimistic,
        )
        self.assertEqual(res.trades, [])

    def test_gate_off_ignores_the_model(self):
        pessimistic = EdgeModel(intercept=-1.0, slope=0.0, horizon=5, samples=40)
        res = run_backtest(rising_bars(), PARAMS, COSTS, edge_model=pessimistic)
        self.assertGreater(len(res.trades), 0)


class WalkForwardTests(unittest.TestCase):
    def test_folds_are_contiguous_and_end_at_the_last_bar(self):
        bars = synthetic(600)
        out = walk_forward_edge_gate(bars, PARAMS, COSTS, horizon=5, n_folds=3)
        windows = [f["test_window"] for f in out["folds"]]
        for (_, end), (start, _) in zip(windows, windows[1:]):
            self.assertEqual(end, start)
        self.assertEqual(windows[-1][1], len(bars))
        self.assertEqual(set(out["pooled"]), {"gate_off", "gap_2x", "model_1x", "model_2x"})



class FrozenSpecTests(unittest.TestCase):
    def test_edge_for_gap_precedence(self):
        from kestrel.cost_engine import edge_for_gap

        spec = {"horizon": 20, "intercept": -0.01, "slope": 0.5, "samples": 40}
        self.assertEqual(edge_for_gap({}, 0.04), 0.04)
        self.assertAlmostEqual(edge_for_gap({"edge_model": spec}, 0.04), -0.01 + 0.02)
        model = EdgeModel(intercept=0.0, slope=1.0, horizon=5, samples=40)
        self.assertEqual(edge_for_gap({"edge_model": spec}, 0.04, model), 0.04)

    def test_backtest_uses_frozen_spec_from_costs(self):
        spec = {"horizon": 20, "intercept": -1.0, "slope": 0.0, "samples": 40}
        res = run_backtest(
            rising_bars(),
            PARAMS,
            {**COSTS, "min_edge_cost_multiple": 1.0, "edge_model": spec},
        )
        self.assertEqual(res.trades, [])

    def test_freeze_uses_every_bar_and_records_fit_window(self):
        from kestrel.edge_model import freeze_edge_spec

        bars = synthetic(400)
        spec = freeze_edge_spec(bars, PARAMS, horizon=20)
        self.assertEqual(spec["fit_window"], [0, 400])
        self.assertEqual(spec["horizon"], 20)
        self.assertEqual(spec["samples"], fit_edge_model(bars, 10, 30, 20, 0, 400).samples)


class RegisterChallengerTests(unittest.TestCase):
    def test_register_writes_paper_challenger_and_never_touches_champion(self):
        import argparse
        import json
        import tempfile

        from kestrel.cli import cmd_edge_register
        from kestrel.config import init_state, load_config
        from kestrel.data import save_bars_csv

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            champ_dir = tmp_path / "state"
            data = tmp_path / "bars.csv"
            save_bars_csv(synthetic(400), data)
            init_state(champ_dir, data)
            champ_before = (champ_dir / "config.json").read_text()
            dest = tmp_path / "challenger"
            args = argparse.Namespace(
                state=str(champ_dir),
                challenger=str(dest),
                name="test-prereg",
                horizon=20,
                multiple=2.0,
                data=None,
                symbol=None,
            )
            self.assertEqual(cmd_edge_register(args), 0)
            self.assertEqual((champ_dir / "config.json").read_text(), champ_before)

            cfg = load_config(dest)
            self.assertEqual(cfg["execution"]["broker"], "paper")
            self.assertEqual(cfg["costs"]["min_edge_cost_multiple"], 2.0)
            self.assertEqual(cfg["costs"]["edge_model"]["horizon"], 20)
            prereg = json.loads((dest / "PREREG.json").read_text())
            self.assertEqual(len(prereg["data_sha256"]), 64)
            self.assertEqual(prereg["data_bars"], 400)
            rules = prereg["decision_rules"]
            self.assertEqual(rules["evaluate_only_at_closed_trades"], [30, 50, 75])
            self.assertNotIn("at any point", rules["kill_if"])
            self.assertIn("futility-only", rules["no_interim_peeking"])

            # A second registration must refuse, so a pre-registration is never replaced.
            self.assertEqual(cmd_edge_register(args), 1)

    def test_register_other_asset_uses_its_own_data_and_symbol(self):
        import argparse
        import json
        import tempfile

        from kestrel.cli import cmd_edge_register
        from kestrel.config import init_state, load_config
        from kestrel.data import save_bars_csv

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            champ_dir = tmp_path / "state"
            btc = tmp_path / "btc.csv"
            eth = tmp_path / "eth.csv"
            save_bars_csv(synthetic(400), btc)
            save_bars_csv(synthetic(300), eth)
            init_state(champ_dir, btc)
            dest = tmp_path / "challenger-eth"
            args = argparse.Namespace(
                state=str(champ_dir),
                challenger=str(dest),
                name="test-eth",
                horizon=20,
                multiple=2.0,
                data=str(eth),
                symbol="eth",
            )
            self.assertEqual(cmd_edge_register(args), 0)

            cfg = load_config(dest)
            self.assertEqual(cfg["data"]["symbol"], "ETH")
            self.assertEqual(cfg["execution"]["symbol"], "ETH")
            self.assertEqual(set(cfg["execution"]["instruments"]), {"ETH"})
            prereg = json.loads((dest / "PREREG.json").read_text())
            self.assertEqual(prereg["data_bars"], 300)


if __name__ == "__main__":
    unittest.main()
