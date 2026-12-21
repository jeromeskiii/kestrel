from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.backtest import run_backtest  # noqa: E402
from kestrel.data import Bar, generate_synthetic  # noqa: E402
from kestrel.edge_model import (  # noqa: E402
    EdgeModel,
    fit_edge_model,
    gap_forward_pairs,
    validate_edge_registration,
    walk_forward_edge_gate,
)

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


class RegistrationViabilityTests(unittest.TestCase):
    def setUp(self):
        self.bars = synthetic(400)
        self.spec = {"intercept": 0.0, "slope": 1.0, "horizon": 20}
        self.costs = {**COSTS, "min_edge_cost_multiple": 2.0}
        gaps, _ = gap_forward_pairs(self.bars, 10, 30, 20, 0, 400)
        self.max_gap = max(gaps)

    def validate(self, **overrides):
        return validate_edge_registration(
            self.bars, PARAMS, {**self.spec, **overrides}, self.costs
        )

    def test_nonpositive_slope_rejected_even_with_high_intercept(self):
        for slope in (-0.00202, 0.0):
            with self.subTest(slope=slope), self.assertRaisesRegex(ValueError, "slope"):
                self.validate(slope=slope, intercept=1.0)

    def test_positive_slope_below_gate_across_fit_range_rejected(self):
        with self.assertRaisesRegex(ValueError, "unreachable within fitted gap range"):
            self.validate(intercept=-1.0, slope=0.001)

    def test_threshold_equality_passes_and_below_fails(self):
        from kestrel.cost_engine import round_trip_cost_pct

        threshold = 2.0 * round_trip_cost_pct(self.costs)
        self.validate(slope=threshold / self.max_gap)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            self.validate(slope=(threshold - 1e-6) / self.max_gap)

    def test_funding_uses_one_day_and_never_credits_income(self):
        # Exactly 140 bps clears 2x(70 bps) but not 2x(70+3 bps).
        spec = {**self.spec, "intercept": 0.014, "slope": 1e-9}
        validate_edge_registration(self.bars, PARAMS, spec, self.costs, -3.0)
        with self.assertRaisesRegex(ValueError, "146.00 bps"):
            validate_edge_registration(self.bars, PARAMS, spec, self.costs, 3.0)

    def test_nonfinite_coefficients_rejected(self):
        for key in ("intercept", "slope"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        self.validate(**{key: value})

    def test_invalid_multiple_rejected(self):
        for multiple in (-1.0, float("nan"), float("inf")):
            with self.subTest(multiple=multiple), self.assertRaises(ValueError):
                validate_edge_registration(
                    self.bars, PARAMS, self.spec,
                    {**self.costs, "min_edge_cost_multiple": multiple},
                )

    def test_viable_model_and_gate_off_still_allowed(self):
        self.validate()
        validate_edge_registration(
            self.bars, PARAMS, {**self.spec, "intercept": -1.0}, COSTS
        )


class RegisterChallengerTests(unittest.TestCase):
    def test_refusal_leaves_no_artifacts_and_allows_a_corrected_retry(self):
        import argparse
        import tempfile

        from kestrel.cli import cmd_edge_register
        from kestrel.config import init_state
        from kestrel.data import save_bars_csv
        from kestrel.edge_model import freeze_edge_spec

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "bars.csv"
            bars = synthetic(400)
            save_bars_csv(bars, data)
            champion = root / "state"
            cfg = init_state(champion, data)
            before = (champion / "config.json").read_bytes()
            dest = root / "nested" / "challenger"
            args = argparse.Namespace(
                state=str(champion), challenger=str(dest), data=None,
                horizon=20, multiple=2.0, name="guard-test", symbol=None,
            )
            fitted = freeze_edge_spec(bars, cfg["params"], 20)
            bad_models = [
                {"intercept": 0.00428375081609327, "slope": -0.0020199529801280176},
                {"intercept": 1.0, "slope": 0.0},
                {"intercept": -1.0, "slope": 0.001},
                {"slope": float("nan")},
            ]
            for bad in bad_models:
                with self.subTest(model=bad):
                    with patch("kestrel.cli.freeze_edge_spec", return_value={**fitted, **bad}):
                        output = io.StringIO()
                        with redirect_stdout(output):
                            self.assertEqual(cmd_edge_register(args), 1)
                    self.assertIn("edge-register refused:", output.getvalue())
                    self.assertFalse(dest.parent.exists())
                    self.assertEqual((champion / "config.json").read_bytes(), before)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cmd_edge_register(args), 0)
            self.assertEqual((dest / "bars.csv").read_bytes(), data.read_bytes())
            self.assertTrue((dest / "PREREG.json").exists())
            self.assertEqual((champion / "config.json").read_bytes(), before)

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
