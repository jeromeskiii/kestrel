from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.account import (  # noqa: E402
    account_summary,
    load_account,
    mark_account,
    record_fills,
)
from kestrel.backtest import run_backtest  # noqa: E402
from kestrel.broker import InstrumentSpec, OrderRequest, PaperBroker  # noqa: E402
from kestrel.config import (  # noqa: E402
    init_state,
    load_config,
    save_config,
    state_paths,
)
from kestrel.data import Bar, generate_synthetic, load_csv, save_bars_csv  # noqa: E402
from kestrel.execution import ExecutionEngine, build_engine  # noqa: E402
from kestrel.live_state import LivePositionStateMachine  # noqa: E402
from kestrel.review import run_review  # noqa: E402
from kestrel.risk import (  # noqa: E402
    RiskError,
    RiskHaltError,
    RiskLimitError,
    check_order_allowed,
    evaluate_risk,
    risk_status,
    set_manual_halt,
)


def setup_state(tmp: str, *, capital: float = 10000.0, risk_overrides=None, save=True):
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, Path(tmp) / "bars.csv", initial_capital=capital)
    cfg["risk"] = {**cfg["risk"], **(risk_overrides or {})}
    if save:
        save_config(state_dir, cfg)
    return state_dir, cfg


def add_account_equity(state_dir, points, *, capital=10000.0):
    """Buy 100 units at 100 (all-in), then mark at target equity/cash prices."""
    record_fills(
        state_dir,
        [
            {
                "fill_id": "risk-base-fill",
                "ts": points[0][0],
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 100.0,
                "price": 100.0,
                "fee": 0.0,
                "order_id": "ord-base",
                "client_order_id": "cid-base",
                "purpose": "entry",
                "reduce_only": False,
                "source": "test",
            }
        ],
        initial_capital=capital,
    )
    for ts, equity in points:
        # cash is 0 after the all-in buy, so mark = equity / 100.
        mark_account(
            state_dir,
            {"BTCUSDT": equity / 100.0},
            ts=ts,
            initial_capital=capital,
        )


def entry_bars():
    return [
        Bar(datetime(2026, 1, 1), 100, 100.5, 99.5, 100, 1000),
        Bar(datetime(2026, 1, 2), 100, 100.5, 99.5, 100, 1000),
        Bar(datetime(2026, 1, 3), 101, 101.5, 100.5, 101, 1000),
    ]


class SizingTests(unittest.TestCase):
    def test_live_sizing_reserves_entry_fee_at_full_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp,
                risk_overrides={
                    "max_position_notional": 100000.0,
                    "max_orders_per_day": 100,
                },
            )
            cfg["params"] = {
                **cfg["params"],
                "fast_ma": 2,
                "slow_ma": 3,
                "min_momentum_pct": 0.0,
                "stop_loss_pct": 0.05,
                "take_profit_pct": 0.10,
                "position_size_pct": 1.0,
                "vol_target_pct": 0.0,
                "allow_short": False,
            }
            cfg["costs"] = {"fee_bps": 100.0, "slippage_bps": 0.0}
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(
                entry_bars(), now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            pos = res["state"]["position"]
            self.assertIsNotNone(pos)
            account = load_account(state_dir)
            notional = pos["units"] * pos["entry_price"]
            entry_fee = notional * 0.01
            self.assertGreaterEqual(account["cash"], -1e-6)
            self.assertLessEqual(notional + entry_fee, 10000.0 + 1e-6)
            self.assertAlmostEqual(
                notional + entry_fee, 10000.0, places=2
            )
            self.assertLess(notional, 10000.0 / 1.01 + 1.0)
            self.assertAlmostEqual(account["equity"], res["state"]["equity"], places=4)

    def test_backtest_sizing_reserves_entry_fee(self):
        bars = generate_synthetic(220, seed=5)
        params = {
            **{
                "fast_ma": 2,
                "slow_ma": 3,
                "min_momentum_pct": 0.0,
                "stop_loss_pct": 0.05,
                "take_profit_pct": 0.10,
                "position_size_pct": 1.0,
                "vol_target_pct": 0.0,
                "allow_short": True,
            }
        }
        costs = {"fee_bps": 100.0, "slippage_bps": 0.0}
        res = run_backtest(bars, params, costs, initial_capital=10000.0)
        self.assertGreater(len(res.trades), 0)
        trade = res.trades[0]
        expected_notional = 10000.0 / 1.01
        self.assertAlmostEqual(
            trade.units * trade.entry_price, expected_notional, places=1
        )
        self.assertLess(trade.units, 10000.0 / trade.entry_price)

    def test_live_sizing_respects_max_position_notional(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp,
                risk_overrides={
                    "max_position_notional": 1000.0,
                    "max_orders_per_day": 100,
                },
            )
            cfg["params"] = {
                **cfg["params"],
                "fast_ma": 2,
                "slow_ma": 3,
                "min_momentum_pct": 0.0,
                "stop_loss_pct": 0.05,
                "take_profit_pct": 0.10,
                "position_size_pct": 1.0,
                "vol_target_pct": 0.0,
                "allow_short": False,
            }
            cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(
                entry_bars(), now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            pos = res["state"]["position"]
            self.assertIsNotNone(pos)
            notional = pos["units"] * pos["entry_price"]
            self.assertLessEqual(notional, 1000.0 + 1e-6)
            self.assertAlmostEqual(notional, 1000.0, places=1)


class PreTradeLimitTests(unittest.TestCase):
    def test_max_position_notional_blocks_oversized_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp, risk_overrides={"max_position_notional": 100.0}
            )
            check = check_order_allowed(
                state_dir,
                cfg,
                symbol="BTCUSDT",
                side="buy",
                quantity=1.0,
                price=100.0,
            )
            self.assertTrue(check["allowed"])
            self.assertEqual(check["orders_today"], 1)
            with self.assertRaises(RiskLimitError) as ctx:
                check_order_allowed(
                    state_dir,
                    cfg,
                    symbol="BTCUSDT",
                    side="buy",
                    quantity=2.0,
                    price=100.0,
                )
            self.assertIn("max position notional", str(ctx.exception))
            # Projected position notional includes existing account position.
            record_fills(
                state_dir,
                [
                    {
                        "fill_id": "pos-1",
                        "ts": "2026-01-01 00:00:00",
                        "symbol": "BTCUSDT",
                        "side": "buy",
                        "quantity": 0.5,
                        "price": 100.0,
                        "fee": 0.0,
                    }
                ],
            )
            with self.assertRaises(RiskLimitError):
                check_order_allowed(
                    state_dir,
                    cfg,
                    symbol="BTCUSDT",
                    side="buy",
                    quantity=0.6,
                    price=100.0,
                )

    def test_max_orders_per_day_and_reduce_only_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, risk_overrides={"max_orders_per_day": 2})
            for i in range(2):
                check_order_allowed(
                    state_dir,
                    cfg,
                    symbol="BTCUSDT",
                    side="buy",
                    quantity=0.1,
                    price=100.0,
                )
            with self.assertRaises(RiskLimitError) as ctx:
                check_order_allowed(
                    state_dir,
                    cfg,
                    symbol="BTCUSDT",
                    side="buy",
                    quantity=0.1,
                    price=100.0,
                )
            self.assertIn("max orders/day", str(ctx.exception))
            # Protective/reducing orders stay allowed at the order cap.
            allowed = check_order_allowed(
                state_dir,
                cfg,
                symbol="BTCUSDT",
                side="sell",
                quantity=0.1,
                price=100.0,
                reduce_only=True,
            )
            self.assertTrue(allowed["allowed"])
            self.assertEqual(load_risk_daily(state_dir)["orders"], 2)

    def test_engine_blocks_order_over_notional_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp, risk_overrides={"max_position_notional": 50.0}
            )
            cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
            broker = PaperBroker(
                {"BTCUSDT": InstrumentSpec("BTCUSDT", 0.01, 0.0001, 10.0)},
                initial_balances={"USDT": 10000.0},
                state_path=state_paths(state_dir)["broker"],
                fee_bps=0.0,
                slippage_bps=0.0,
            )
            broker.set_market_price("BTCUSDT", 100.0)
            engine = ExecutionEngine(
                broker,
                state_dir,
                config={
                    "risk": cfg["risk"],
                    "initial_capital": 10000.0,
                    "order_timeout_seconds": 0.0,
                    "retry_backoff_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            with self.assertRaises(RiskLimitError):
                engine.submit_order(
                    "BTCUSDT", "buy", 1.0, intent_key="too-big"
                )
            self.assertEqual(broker.get_positions(), {})
            self.assertEqual(broker.get_fills(), [])
            # Reduce-only / within-limit orders remain possible.
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.4,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="ok-size",
            )
            self.assertTrue(result["ok"], result)


def load_risk_daily(state_dir):
    from kestrel.risk import load_risk_state

    return load_risk_state(state_dir)["daily"]


class HaltTests(unittest.TestCase):
    def test_max_daily_loss_auto_halts(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp,
                risk_overrides={
                    "max_daily_loss_pct": 5.0,
                    "max_drawdown_pct": 50.0,
                    "failure_floor_pct": -50.0,
                    "max_orders_per_day": 10,
                },
            )
            add_account_equity(
                state_dir,
                [
                    ("2026-01-01 00:00:00", 10000.0),
                    ("2026-01-02 12:00:00", 9400.0),
                ],
            )
            report = evaluate_risk(
                state_dir, cfg, now=datetime(2026, 1, 2, 13, 0)
            )
            self.assertTrue(report["halted"])
            types = {r["type"] for r in report["reasons"]}
            self.assertIn("max_daily_loss", types)
            self.assertAlmostEqual(report["daily_pnl_pct"], -6.0, places=2)
            self.assertAlmostEqual(report["daily"]["start_equity"], 10000.0)
            with self.assertRaises(RiskHaltError):
                check_order_allowed(
                    state_dir,
                    cfg,
                    symbol="BTCUSDT",
                    side="buy",
                    quantity=0.1,
                    price=100.0,
                )

    def test_failure_floor_auto_halts(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp,
                risk_overrides={
                    "max_daily_loss_pct": 100.0,
                    "max_drawdown_pct": 50.0,
                    "failure_floor_pct": -15.0,
                },
            )
            add_account_equity(
                state_dir,
                [("2026-01-01 00:00:00", 8400.0)],
            )
            report = evaluate_risk(
                state_dir, cfg, now=datetime(2026, 1, 1, 12, 0)
            )
            self.assertTrue(report["halted"])
            types = {r["type"] for r in report["reasons"]}
            self.assertIn("failure_floor", types)
            self.assertAlmostEqual(report["total_return_pct"], -16.0, places=2)

    def test_drawdown_auto_halts_even_after_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp,
                risk_overrides={
                    "max_daily_loss_pct": 100.0,
                    "max_drawdown_pct": 20.0,
                    "failure_floor_pct": -50.0,
                },
            )
            add_account_equity(
                state_dir,
                [
                    ("2026-01-01 00:00:00", 10000.0),
                    ("2026-01-02 12:00:00", 7500.0),
                    ("2026-01-03 12:00:00", 10000.0),
                ],
            )
            report = evaluate_risk(
                state_dir, cfg, now=datetime(2026, 1, 3, 13, 0)
            )
            self.assertTrue(report["halted"])
            types = {r["type"] for r in report["reasons"]}
            self.assertIn("max_drawdown", types)
            self.assertNotIn("failure_floor", types)
            self.assertGreaterEqual(report["drawdown_pct"], 20.0)

    def test_manual_halt_flag_blocks_and_resume_clears(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = generate_synthetic(120, seed=42)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path, initial_capital=10000.0)
            cfg = load_config(state_dir)
            cfg["risk"]["max_position_notional"] = 1000.0
            save_config(state_dir, cfg)

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    ["halt", "--state", str(state_dir), "--reason", "news event"]
                )
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("HALTED", out.getvalue())
            self.assertTrue(state_paths(state_dir)["halt"].exists())
            status = risk_status(state_dir, cfg)
            self.assertTrue(status["halted"])
            self.assertTrue(status["manual_halt"])
            self.assertEqual(status["reasons"][0]["detail"], "news event")

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "order",
                        "buy",
                        "--state",
                        str(state_dir),
                        "--qty",
                        "0.5",
                        "--mark-price",
                        "100",
                        "--stop-loss",
                        "95",
                        "--take-profit",
                        "110",
                        "--intent-key",
                        "halted-order",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("halted", out.getvalue().lower())
            self.assertFalse(state_paths(state_dir)["fills"].exists())

            # Reduce-only orders remain allowed while halted.
            allowed = check_order_allowed(
                state_dir,
                cfg,
                symbol="BTCUSDT",
                side="sell",
                quantity=0.1,
                price=100.0,
                reduce_only=True,
            )
            self.assertTrue(allowed["allowed"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["resume", "--state", str(state_dir)])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("halted=False", out.getvalue())
            self.assertFalse(risk_status(state_dir, cfg)["halted"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "order",
                        "buy",
                        "--state",
                        str(state_dir),
                        "--qty",
                        "0.5",
                        "--mark-price",
                        "100",
                        "--stop-loss",
                        "95",
                        "--take-profit",
                        "110",
                        "--intent-key",
                        "halted-order",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            self.assertEqual(len(load_account(state_dir)["positions"]), 1)

    def test_reconciliation_mismatch_auto_halts(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp)
            cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
            save_config(state_dir, cfg)
            engine = build_engine(state_dir, cfg)
            engine.adapter.set_market_price("BTCUSDT", 100.0)
            engine.start()
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="rec-risk",
            )
            self.assertTrue(result["ok"], result)
            self.assertFalse(risk_status(state_dir, cfg)["halted"])

            # Broker-side position change that local state does not know about.
            engine.adapter.place_order(
                OrderRequest(
                    "manual-buy",
                    "BTCUSDT",
                    "buy",
                    "market",
                    0.1,
                    purpose="entry",
                )
            )
            report = engine.reconcile()
            self.assertFalse(report["ok"])
            risk = risk_status(state_dir, cfg)
            self.assertTrue(risk["halted"])
            self.assertIn(
                "reconciliation_mismatch",
                {r["type"] for r in risk["reasons"]},
            )
            with self.assertRaises(RiskHaltError):
                engine.submit_order(
                    "BTCUSDT", "buy", 0.1, intent_key="after-mismatch"
                )

    def test_live_state_blocks_new_entries_when_halted_but_allows_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp)
            cfg["params"] = {
                **cfg["params"],
                "fast_ma": 2,
                "slow_ma": 3,
                "min_momentum_pct": 0.0,
                "stop_loss_pct": 0.05,
                "take_profit_pct": 0.10,
                "position_size_pct": 0.5,
                "vol_target_pct": 0.0,
                "allow_short": False,
            }
            cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
            set_manual_halt(state_dir, "operator stop")
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(
                entry_bars(), now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            self.assertIsNone(res["state"]["position"])
            self.assertIn("risk_blocked", res["actions"])
            self.assertIn("halted", (res["state"]["last_risk_error"] or "").lower())
            self.assertEqual(res["new_trades"], 0)

            # Resume and enter on the next bar, then halt again: stop still fires.
            from kestrel.risk import clear_halts

            clear_halts(state_dir)
            machine = LivePositionStateMachine(state_dir, cfg)
            bars2 = entry_bars() + [
                Bar(datetime(2026, 1, 4), 105, 105.5, 104.5, 105, 1000)
            ]
            res2 = machine.advance(bars2, now=datetime(2026, 1, 10, 12, 0))
            self.assertIsNotNone(res2["state"]["position"])
            set_manual_halt(state_dir, "operator stop 2")
            bars3 = bars2 + [
                Bar(datetime(2026, 1, 5), 90, 92, 89, 92, 1000)
            ]
            res3 = machine.advance(bars3, now=datetime(2026, 1, 10, 12, 0))
            self.assertIn("stop_loss", res3["actions"])
            self.assertIsNone(res3["state"]["position"])

    def test_cli_risk_status_and_review_blocks_write_while_halted(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = generate_synthetic(2600, seed=42)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path, initial_capital=10000.0)
            cfg = load_config(state_dir)
            cfg["mode"] = "write"
            cfg["risk"]["failure_floor_pct"] = -15.0
            cfg["risk"]["max_daily_loss_pct"] = 100.0
            save_config(state_dir, cfg)
            add_account_equity(
                state_dir, [("2026-01-01 00:00:00", 8000.0)]
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["risk", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0)
            risk_json = json.loads(out.getvalue())
            self.assertTrue(risk_json["halted"])
            self.assertIn(
                "failure_floor",
                {r["type"] for r in risk_json["reasons"]},
            )

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["status", "--state", str(state_dir)])
            self.assertEqual(rc, 0)
            status = json.loads(out.getvalue())
            self.assertTrue(status["risk"]["halted"])

            res = run_review(state_dir)
            self.assertTrue(res["risk"]["halted"])
            self.assertFalse(res["applied"])
            self.assertTrue(res["decision"].startswith("HALTED"))
            self.assertEqual(load_config(state_dir)["version"], 1)
            report = Path(res["report"]).read_text()
            self.assertIn("Risk kill switch: HALTED", report)


class ForceInitRiskTests(unittest.TestCase):
    def test_force_init_clears_risk_and_account_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp)
            set_manual_halt(state_dir, "test")
            record_fills(
                state_dir,
                [
                    {
                        "fill_id": "f1",
                        "ts": "2026-01-01 00:00:00",
                        "symbol": "BTCUSDT",
                        "side": "buy",
                        "quantity": 1,
                        "price": 100,
                        "fee": 0,
                    }
                ],
            )
            evaluate_risk(state_dir, cfg)
            init_state(state_dir, cfg["data_path"], force=True)
            for key in ("fills", "account", "risk", "halt"):
                self.assertFalse(state_paths(state_dir)[key].exists())


if __name__ == "__main__":
    unittest.main()
