from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.backtest import periods_per_year, run_backtest, sma  # noqa: E402
from kestrel.config import (  # noqa: E402
    DEFAULT_PARAMS,
    LockError,
    PARAM_GRID,
    init_state,
    load_baseline,
    load_config,
    save_baseline,
    set_mode,
    state_lock,
    state_paths,
)
from kestrel.data import (  # noqa: E402
    extend_synthetic,
    generate_synthetic,
    load_csv,
    save_bars_csv,
    split_indices,
)
from kestrel.ledger import append_trades, ledger_summary, load_ledger  # noqa: E402
from kestrel.memory import (  # noqa: E402
    load_entries,
    recall_text,
    record_decision,
    settle_due,
)
from kestrel.review import (  # noqa: E402
    backtest_window,
    build_candidates,
    compute_baseline,
    goal_checks,
    run_review,
    valid_params,
)

COSTS = {"fee_bps": 10.0, "slippage_bps": 5.0}


class DataTests(unittest.TestCase):
    def test_synthetic_is_deterministic(self):
        a = generate_synthetic(200, seed=7)
        b = generate_synthetic(200, seed=7)
        c = generate_synthetic(200, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual([x.close for x in a], [x.close for x in c])
        for bar in a:
            self.assertLessEqual(bar.low, min(bar.open, bar.close))
            self.assertGreaterEqual(bar.high, max(bar.open, bar.close))

    def test_split_indices_cover_all_without_overlap(self):
        windows = split_indices(1000)
        self.assertEqual(windows["train"][0], 0)
        self.assertEqual(windows["train"][1], windows["validation"][0])
        self.assertEqual(windows["validation"][1], windows["test"][0])
        self.assertEqual(windows["test"][1], 1000)

    def test_csv_round_trip(self):
        bars = generate_synthetic(50, seed=3)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bars.csv"
            save_bars_csv(bars, path)
            loaded = load_csv(path)
        self.assertEqual(len(loaded), 50)
        self.assertAlmostEqual(loaded[0].close, bars[0].close, places=5)

    def test_sma_known_values(self):
        out = sma([1, 2, 3, 4, 5], 3)
        self.assertEqual(out[:2], [None, None])
        self.assertAlmostEqual(out[2], 2.0)
        self.assertAlmostEqual(out[4], 4.0)


class BacktestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = generate_synthetic(1200, seed=11)

    def test_backtest_produces_metrics_and_trades(self):
        res = run_backtest(self.bars, DEFAULT_PARAMS, COSTS, initial_capital=10000.0)
        self.assertGreater(res.metrics["trades"], 0)
        self.assertEqual(len(res.trades), res.metrics["trades"])
        self.assertEqual(len(res.equity_curve), len(self.bars))
        self.assertGreater(res.metrics["total_fees"], 0)
        self.assertLessEqual(res.metrics["max_drawdown_pct"], 100.0)
        # all trades carry non-zero costs
        self.assertTrue(all(t.fees > 0 for t in res.trades))
        # extra risk metrics
        for key in (
            "sortino",
            "calmar",
            "var_95_pct",
            "expected_shortfall_pct",
            "max_drawdown_peak_date",
            "max_drawdown_trough_date",
            "max_drawdown_recovered",
        ):
            self.assertIn(key, res.metrics)

    def test_costs_reduce_returns(self):
        cheap = run_backtest(
            self.bars, DEFAULT_PARAMS, {"fee_bps": 0.0, "slippage_bps": 0.0}
        )
        expensive = run_backtest(
            self.bars, DEFAULT_PARAMS, {"fee_bps": 100.0, "slippage_bps": 50.0}
        )
        self.assertGreater(cheap.final_equity, expensive.final_equity)

    def test_stop_loss_conservative_tie(self):
        # Bar touches both SL and TP on the trade's first bar -> must be stop_loss.
        bars = generate_synthetic(80, seed=5)
        params = dict(DEFAULT_PARAMS)
        params.update(
            fast_ma=2,
            slow_ma=3,
            min_momentum_pct=0.0,
            stop_loss_pct=0.001,
            take_profit_pct=0.001,
            allow_short=False,
            position_size_pct=1.0,
        )
        res = run_backtest(bars, params, COSTS)
        self.assertGreater(len(res.trades), 0)
        self.assertTrue(any(t.exit_reason == "stop_loss" for t in res.trades))

    def test_stop_loss_fills_at_adverse_gap_open(self):
        from datetime import datetime, timedelta
        from kestrel.data import Bar

        for prices, gap in (([100, 101, 102, 103, 104], 50), ([104, 103, 102, 101, 100], 150)):
            bars = [Bar(datetime(2024, 1, 1) + timedelta(days=i), p, p, p, p, 1) for i, p in enumerate(prices)]
            bars.append(Bar(datetime(2024, 1, 6), gap, gap, gap, gap, 1))
            params = {**DEFAULT_PARAMS, "fast_ma": 1, "slow_ma": 2, "stop_loss_pct": .05, "take_profit_pct": .9, "allow_short": True}
            result = run_backtest(bars, params, {"fee_bps": 0, "slippage_bps": 0})
            self.assertEqual(result.trades[0].exit_reason, "stop_loss")
            self.assertEqual(result.trades[0].exit_price, gap)

    def test_take_profit_fills_at_favorable_gap_open(self):
        from datetime import datetime, timedelta
        from kestrel.data import Bar

        long_bars = [
            Bar(datetime(2024, 1, 1) + timedelta(days=i), o, h, low, c, 1)
            for i, (o, h, low, c) in enumerate(
                [(100, 100.5, 99.5, 100), (100, 101, 99.5, 101),
                 (100, 102, 99, 102), (115, 116, 114, 115)]
            )
        ]
        params = {
            **DEFAULT_PARAMS,
            "fast_ma": 1,
            "slow_ma": 2,
            "stop_loss_pct": 0.5,
            "take_profit_pct": 0.05,
            "allow_short": False,
        }
        result = run_backtest(
            long_bars, params, {"fee_bps": 0, "slippage_bps": 0}
        )
        self.assertEqual(result.trades[0].exit_reason, "take_profit")
        self.assertEqual(result.trades[0].exit_price, 115)

        short_bars = [
            Bar(datetime(2024, 1, 1) + timedelta(days=i), o, h, low, c, 1)
            for i, (o, h, low, c) in enumerate(
                [(100, 100.5, 99.5, 100), (100, 100.5, 99, 99),
                 (100, 101, 99, 99), (85, 86, 84, 85)]
            )
        ]
        params = {**params, "allow_short": True}
        result = run_backtest(
            short_bars, params, {"fee_bps": 0, "slippage_bps": 0}
        )
        self.assertEqual(result.trades[0].side, "short")
        self.assertEqual(result.trades[0].exit_reason, "take_profit")
        self.assertEqual(result.trades[0].exit_price, 85)

    def test_volatility_and_drag_metrics(self):
        # Masterclass takeaway: geometric compounding suffers volatility drag.
        res = run_backtest(self.bars, DEFAULT_PARAMS, COSTS, initial_capital=10000.0)
        m = res.metrics
        self.assertIn("ann_volatility_pct", m)
        self.assertIn("volatility_drag_pct", m)
        eq = [e for _, e in res.equity_curve]
        rets = [eq[i] / eq[i - 1] - 1.0 for i in range(1, len(eq)) if eq[i - 1] > 0]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        ppy = periods_per_year(self.bars)
        self.assertAlmostEqual(
            m["ann_volatility_pct"],
            round(math.sqrt(var) * math.sqrt(ppy) * 100.0, 2),
            places=2,
        )
        days = (res.equity_curve[-1][0] - res.equity_curve[0][0]).total_seconds() / 86400.0
        self.assertGreater(days, 0.0)
        mean_log = sum(math.log(1.0 + r) for r in rets) / len(rets)
        expected_drag = (mean - mean_log) * ppy * 100.0
        self.assertAlmostEqual(m["volatility_drag_pct"], round(expected_drag, 2), places=2)
        self.assertGreater(m["ann_volatility_pct"], 0.0)
        self.assertGreater(m["volatility_drag_pct"], 0.0)
        # Drag is bounded by total annualized variance (equal to sigma^2/2 only
        # for small i.i.d. returns; this equity path is lumpy and mostly flat).
        variance_pct = (m["ann_volatility_pct"] / 100.0) ** 2 * 100.0
        self.assertLess(m["volatility_drag_pct"], variance_pct)
        # Controlled small-return curve: alternating +1%/-1% daily returns gives
        # drag ~ sigma^2 / 2 (arithmetic 0% vs geometric ~ -3.6%/yr).
        from datetime import datetime, timedelta

        from kestrel.backtest import _compute_metrics

        curve = []
        eqv = 10000.0
        t0 = datetime(2024, 1, 1)
        curve.append((t0, eqv))
        for i in range(1, 731):
            eqv *= 1.01 if i % 2 else 0.99
            curve.append((t0 + timedelta(days=i), eqv))
        cm = _compute_metrics(curve, [], 10000.0, 365.25)
        self.assertGreater(cm["volatility_drag_pct"], 0.0)
        half_var = 0.5 * (cm["ann_volatility_pct"] / 100.0) ** 2 * 100.0
        self.assertLess(abs(cm["volatility_drag_pct"] - half_var), 0.1 * half_var)

    def test_vol_target_sizing_uses_trailing_volatility(self):
        from kestrel.backtest import VOL_LOOKBACK_BARS

        params = dict(DEFAULT_PARAMS)
        params.update(fast_ma=20, slow_ma=50)
        fixed = run_backtest(self.bars, params, COSTS, initial_capital=10000.0)
        t = fixed.trades[0].entry_idx
        closes = [b.close for b in self.bars]
        rets = [closes[i] / closes[i - 1] - 1.0 for i in range(t - VOL_LOOKBACK_BARS, t)]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        rv = math.sqrt(var) * math.sqrt(periods_per_year(self.bars))

        scaled = dict(params, vol_target_pct=0.10)
        res = run_backtest(self.bars, scaled, COSTS, initial_capital=10000.0)
        self.assertEqual(res.trades[0].entry_idx, t)
        size = min(params["position_size_pct"], 0.10 / rv)
        fee_rate = COSTS["fee_bps"] / 10000.0
        notional = 10000.0 * size / (1.0 + fee_rate)
        expected_units = notional / res.trades[0].entry_price
        self.assertAlmostEqual(res.trades[0].units, expected_units, places=2)
        self.assertLess(res.trades[0].units, fixed.trades[0].units)

        # A high target exceeds the position_size_pct cap -> identical to fixed sizing.
        capped = dict(params, vol_target_pct=0.15)
        res_cap = run_backtest(self.bars, capped, COSTS, initial_capital=10000.0)
        self.assertAlmostEqual(res_cap.trades[0].units, fixed.trades[0].units, places=6)


class CandidateTests(unittest.TestCase):
    def test_every_candidate_changes_exactly_one_variable(self):
        base = dict(DEFAULT_PARAMS)
        candidates = build_candidates(base)
        self.assertGreater(len(candidates), 0)
        for cand in candidates:
            changed = [k for k in base if cand["params"][k] != base[k]]
            self.assertEqual(len(changed), 1)
            self.assertEqual(changed[0], cand["variable"])
            self.assertEqual(cand["params"]["fast_ma"] < cand["params"]["slow_ma"], True)

    def test_candidates_cover_grid(self):
        candidates = build_candidates(DEFAULT_PARAMS)
        variables = {c["variable"] for c in candidates}
        for name in PARAM_GRID:
            self.assertIn(name, variables)

    def test_goal_checks(self):
        metrics = {
            "return_last_30d_pct": 6.0,
            "sharpe": 1.5,
            "max_drawdown_pct": 10.0,
            "total_return_pct": 12.0,
        }
        goals = {
            "target_return_pct_30d": 5.0,
            "min_sharpe": 1.0,
            "max_drawdown_pct": 20.0,
            "failure_floor_pct": -15.0,
        }
        checks = goal_checks(metrics, goals)
        self.assertTrue(all(c["passed"] for c in checks))
        metrics["sharpe"] = 0.2
        checks = goal_checks(metrics, goals)
        self.assertFalse(all(c["passed"] for c in checks))

    def test_vol_target_in_grid_and_valid_params(self):
        self.assertIn("vol_target_pct", PARAM_GRID)
        vol_cands = [c for c in build_candidates(DEFAULT_PARAMS) if c["variable"] == "vol_target_pct"]
        self.assertGreater(len(vol_cands), 0)
        self.assertFalse(valid_params({**DEFAULT_PARAMS, "vol_target_pct": -0.1}))
        self.assertTrue(valid_params({**DEFAULT_PARAMS, "vol_target_pct": 0.15}))

    def test_bear_case_flags_vol_target_risk(self):
        from kestrel.review import bear_case

        sel = {
            "candidate": {
                "variable": "vol_target_pct",
                "old": 0.0,
                "new": 0.15,
                "validation": {"trades": 10, "sharpe": 1.2, "max_drawdown_pct": 5.0},
                "test": {"sharpe": 1.1},
            },
            "candidates_evaluated": 27,
        }
        bullets = bear_case(sel, {"trades": 10}, {"sharpe": 1.1}, {"observation_bars": 21})
        self.assertTrue(any("trailing realized volatility" in b for b in bullets))


class FlowTests(unittest.TestCase):
    def _setup(self, tmp: str):
        bars = generate_synthetic(2600, seed=42)
        data_path = Path(tmp) / "demo.csv"
        save_bars_csv(bars, data_path)
        state_dir = Path(tmp) / "state"
        cfg = init_state(state_dir, data_path, initial_capital=10000.0)
        baseline = compute_baseline(cfg, bars)
        save_baseline(state_dir, baseline)
        return state_dir, cfg, bars, baseline

    def test_baseline_metrics_follow_current_data_and_costs(self):
        from kestrel.review import ensure_baseline

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, baseline = self._setup(tmp)
            bars = extend_synthetic(bars, 100, seed=5)
            cfg["costs"] = {"fee_bps": 25.0, "slippage_bps": 10.0}
            current = ensure_baseline(state_dir, cfg, bars)
            expected = compute_baseline(cfg, bars)
            self.assertEqual(current["validation"], expected["validation"])
            self.assertEqual(current["test"], expected["test"])

    def test_read_only_proposes_write_applies(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, baseline = self._setup(tmp)

            # paper trade writes ledger entries
            res = backtest_window(cfg, bars, "test")
            append_trades(state_dir, res.trades)
            self.assertEqual(len(load_ledger(state_dir)), len(res.trades))

            # read-only review never mutates params
            first = run_review(state_dir)
            cfg_after = load_config(state_dir)
            self.assertEqual(cfg_after["params"], cfg["params"])
            self.assertEqual(cfg_after["version"], 1)
            self.assertEqual(first["status"], "candidate")
            self.assertIn("PROPOSED", first["decision"])
            self.assertTrue(Path(first["report"]).exists())

            # write mode applies exactly one variable and bumps version
            set_mode(state_dir, "write")
            second = run_review(state_dir)
            cfg_applied = load_config(state_dir)
            self.assertTrue(second["applied"])
            self.assertEqual(second["decision"], "APPLIED")
            self.assertEqual(cfg_applied["version"], 2)
            changed = [
                k for k in cfg["params"] if cfg_applied["params"][k] != cfg["params"][k]
            ]
            self.assertEqual(len(changed), 1)

            # history logged twice
            history = state_paths(state_dir)["history"].read_text().strip().splitlines()
            self.assertEqual(len(history), 2)
            self.assertTrue(json.loads(history[0])["decision"].startswith("PROPOSED"))

            # decision journal entry written before outcome; report has memory + bear case
            entries = load_entries(state_dir)
            self.assertEqual([e["kind"] for e in entries], ["decision"])
            self.assertEqual(entries[0]["id"], second["decision_id"])
            self.assertIn("thesis", entries[0])
            self.assertIn("falsifier", entries[0])
            report_text = Path(second["report"]).read_text()
            self.assertIn("Bear case / pre-mortem", report_text)
            self.assertIn("Falsifier:", report_text)
            self.assertIn("Memory recall", report_text)

    def test_memory_settlement_lesson_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars = generate_synthetic(2000, seed=42)
            data_path = Path(tmp) / "demo.csv"
            save_bars_csv(bars, data_path)
            state_dir = Path(tmp) / "state"
            cfg = init_state(state_dir, data_path)
            cand = {
                "variable": "slow_ma",
                "old": 50,
                "new": 100,
                "params": {**DEFAULT_PARAMS, "slow_ma": 100},
            }
            with state_lock(state_dir):
                d = record_decision(
                    state_dir, cfg, cand, 1, bars, "thesis text", "falsifier text",
                    observation_bars=21,
                )
                self.assertEqual(d["id"], "d001")
                # not enough future bars yet
                self.assertEqual(settle_due(state_dir, bars, cfg), [])
                bars2 = extend_synthetic(bars, 30, seed=3)
                settled = settle_due(state_dir, bars2, cfg)
                self.assertEqual(len(settled), 1)
                outcome = settled[0]
                self.assertEqual(outcome["decision"], "d001")
                self.assertEqual(outcome["sessions"], 21)
                for key in (
                    "forward_return_pct",
                    "counterfactual_return_pct",
                    "alpha_vs_counterfactual_pct",
                    "benchmark_return_pct",
                    "verdict",
                ):
                    self.assertIn(key, outcome)
                entries = load_entries(state_dir)
                self.assertEqual([e["kind"] for e in entries], ["decision", "outcome", "lesson"])
                lesson = entries[-1]
                self.assertEqual(lesson["model"], "deterministic")
                self.assertIn("slow_ma", lesson["text"])
                # recall includes lesson after settlement
                recall = recall_text(state_dir, "demo.csv", latest_idx=len(bars2) - 1)
                self.assertIn("slow_ma", recall)
                self.assertIn("Lesson:", recall)
                # cutoff before settlement hides outcome and lesson
                recall_early = recall_text(
                    state_dir, "demo.csv", latest_idx=d["applied_at_idx"]
                )
                self.assertIn("Outcome pending", recall_early)
                self.assertNotIn("Lesson:", recall_early)
                # idempotent: re-settling writes nothing new
                self.assertEqual(settle_due(state_dir, bars2, cfg), [])
                self.assertEqual(len(load_entries(state_dir)), 3)

    def test_settlement_recovers_missing_lesson(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, _ = self._setup(tmp)
            cand = {"variable": "slow_ma", "old": 50, "new": 100,
                    "params": {**DEFAULT_PARAMS, "slow_ma": 100}}
            record_decision(state_dir, cfg, cand, 1, bars, "thesis", "falsifier")
            future = extend_synthetic(bars, 30, seed=3)
            with mock.patch("kestrel.memory._deterministic_lesson", side_effect=RuntimeError("interrupted")):
                with self.assertRaises(RuntimeError):
                    settle_due(state_dir, future, cfg)
            settle_due(state_dir, future, cfg)
            self.assertEqual([e["kind"] for e in load_entries(state_dir)], ["decision", "outcome", "lesson"])

    def test_lock_blocks_concurrent_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, *_ = self._setup(tmp)
            with state_lock(state_dir):
                with self.assertRaises(LockError):
                    with state_lock(state_dir):
                        pass
                # force clears it
                with state_lock(state_dir, force=True):
                    pass
            # released after context
            with state_lock(state_dir):
                pass

    def test_ledger_summary(self):
        rows = [
            {"exit_time": "2026-01-01 00:00:00", "pnl": 100.0, "fees": 2.0},
            {"exit_time": "2026-01-10 00:00:00", "pnl": -50.0, "fees": 2.0},
            {"exit_time": "2026-01-20 00:00:00", "pnl": 25.0, "fees": 2.0},
        ]
        s = ledger_summary(rows, 10000.0)
        self.assertEqual(s["trades"], 3)
        self.assertAlmostEqual(s["net_pnl"], 75.0)
        self.assertAlmostEqual(s["win_rate_pct"], 66.7, places=1)
        self.assertAlmostEqual(s["return_30d_pct"], 0.75, places=2)
        self.assertAlmostEqual(s["max_drawdown_pct"], 0.5, places=2)

    def test_append_trades_is_idempotent(self):
        # D1: re-appending the same trades must not duplicate ledger rows.
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, baseline = self._setup(tmp)
            res = backtest_window(cfg, bars, "test")
            self.assertGreater(len(res.trades), 0)
            first = append_trades(state_dir, res.trades)
            second = append_trades(state_dir, res.trades)
            self.assertEqual(first, len(res.trades))
            self.assertEqual(second, 0)
            self.assertEqual(len(load_ledger(state_dir)), len(res.trades))
            # distinct trades (different params) are still appended
            res2 = backtest_window(
                {**cfg, "params": {**cfg["params"], "slow_ma": 100}}, bars, "test"
            )
            self.assertGreater(append_trades(state_dir, res2.trades), 0)

    def test_paper_and_serve_do_not_duplicate_ledger(self):
        # D1: repeated CLI cycles must leave ledger totals equal to one run.
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, baseline = self._setup(tmp)
            expected = len(backtest_window(cfg, bars, "test").trades)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["paper", "--state", str(state_dir)]), 0)
                self.assertEqual(cli_main(["paper", "--state", str(state_dir)]), 0)
                self.assertEqual(
                    cli_main(["serve", "--state", str(state_dir), "--once"]), 0
                )
                self.assertEqual(
                    cli_main(["serve", "--state", str(state_dir), "--once"]), 0
                )
            self.assertEqual(len(load_ledger(state_dir)), expected)
            summary = ledger_summary(load_ledger(state_dir), float(cfg["initial_capital"]))
            self.assertEqual(summary["trades"], expected)

    def test_init_force_resets_memory_and_reviews(self):
        # D2: init --force must clear memory.jsonl and prior review reports.
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, baseline = self._setup(tmp)
            set_mode(state_dir, "write")
            first = run_review(state_dir)
            self.assertTrue(first["applied"])
            self.assertEqual(len(load_entries(state_dir)), 1)
            reviews = list(state_paths(state_dir)["reviews"].glob("*-review-*.md"))
            self.assertEqual(len(reviews), 1)

            cfg2 = init_state(state_dir, cfg["data_path"], force=True)
            self.assertIsNone(load_baseline(state_dir))
            self.assertEqual(load_ledger(state_dir), [])
            self.assertFalse(state_paths(state_dir)["history"].exists())
            self.assertEqual(load_entries(state_dir), [])
            self.assertEqual(
                list(state_paths(state_dir)["reviews"].glob("*-review-*.md")), []
            )
            self.assertEqual(cfg2["version"], 1)
            self.assertEqual(cfg2["mode"], "read_only")

            save_baseline(state_dir, compute_baseline(cfg2, bars))
            second = run_review(state_dir)
            self.assertEqual(second["review_no"], 1)

    def test_write_mode_is_single_shot(self):
        # D6: one mode write may apply one change, then reverts to read_only.
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, baseline = self._setup(tmp)
            set_mode(state_dir, "write")
            first = run_review(state_dir)
            self.assertTrue(first["applied"])
            cfg_after = load_config(state_dir)
            self.assertEqual(cfg_after["mode"], "read_only")
            self.assertEqual(cfg_after["version"], 2)
            self.assertIn("Mode: `write`", Path(first["report"]).read_text())

            second = run_review(state_dir)
            self.assertFalse(second["applied"])
            cfg_second = load_config(state_dir)
            self.assertEqual(cfg_second["version"], 2)
            self.assertEqual(cfg_second["mode"], "read_only")


class CliRobustnessTests(unittest.TestCase):
    def _state(self, tmp):
        bars = generate_synthetic(200, seed=42)
        data_path = Path(tmp) / "demo.csv"
        save_bars_csv(bars, data_path)
        state_dir = Path(tmp) / "state"
        init_state(state_dir, data_path)
        return state_dir

    def test_memory_settle_lock_error_is_clean(self):
        # D3: a held lock must produce a clean CLI error, not a traceback.
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = self._state(tmp)
            out = io.StringIO()
            with state_lock(state_dir):
                with redirect_stdout(out):
                    rc = cli_main(["memory", "--state", str(state_dir), "--settle"])
            self.assertEqual(rc, 1)
            self.assertIn("error:", out.getvalue())
            self.assertIn("locked", out.getvalue())

    def test_failed_init_leaves_no_partial_state(self):
        # D4: data validation happens before state is created.
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            short = Path(tmp) / "short.csv"
            save_bars_csv(generate_synthetic(10, seed=1), short)
            state_dir = Path(tmp) / "state"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["init", "--state", str(state_dir), "--data", str(short)])
            self.assertEqual(rc, 1)
            self.assertIn("error:", out.getvalue())
            self.assertFalse(state_paths(state_dir)["config"].exists())
            # a plain retry with valid data works without --force
            good = Path(tmp) / "good.csv"
            save_bars_csv(generate_synthetic(120, seed=1), good)
            with redirect_stdout(io.StringIO()):
                rc2 = cli_main(["init", "--state", str(state_dir), "--data", str(good)])
            self.assertEqual(rc2, 0)
            self.assertTrue(state_paths(state_dir)["config"].exists())

    def test_report_number_out_of_range_is_clean(self):
        # D5: report --number must bounds-check instead of raising IndexError.
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            reviews = state_paths(state_dir)["reviews"]
            reviews.mkdir(parents=True)
            (reviews / "001-review-2026-01-01.md").write_text("first review")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["report", "--state", str(state_dir), "--number", "99"])
            self.assertEqual(rc, 1)
            self.assertIn("error:", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                rc1 = cli_main(["report", "--state", str(state_dir), "--number", "1"])
                rc_default = cli_main(["report", "--state", str(state_dir)])
            self.assertEqual((rc1, rc_default), (0, 0))
            self.assertIn("first review", out.getvalue())

    def test_serve_fails_fast_on_config_error(self):
        # D7: serve must exit non-zero on a config error instead of retrying.
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "missing"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["serve", "--state", str(state_dir), "--once"])
            self.assertEqual(rc, 1)
            self.assertIn("error:", out.getvalue())
            self.assertNotIn("sleeping", out.getvalue())

    def test_lock_acquire_race_raises_lock_error(self):
        # D9: losing an O_EXCL race must surface as LockError.
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            with mock.patch("kestrel.config.os.open", side_effect=FileExistsError):
                with self.assertRaises(LockError):
                    with state_lock(state_dir):
                        pass

    def test_init_stores_relative_data_path_within_cwd(self):
        # D10: repo-local data is stored relative so a relocated state dir works.
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            os.chdir(tmp)
            try:
                with redirect_stdout(io.StringIO()):
                    rc = cli_main(["init", "--state", "state"])
                self.assertEqual(rc, 0)
                cfg = json.loads(Path("state/config.json").read_text())
                self.assertEqual(cfg["data_path"], "data/demo.csv")
                self.assertTrue(Path(cfg["data_path"]).is_file())
                with redirect_stdout(io.StringIO()):
                    rc_status = cli_main(["status", "--state", "state"])
                self.assertEqual(rc_status, 0)
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
