from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.account import (  # noqa: E402
    account_summary,
    compute_account_from_fills,
    load_account,
    load_fills,
    mark_account,
    record_fills,
    sync_account_from_broker,
)
from kestrel.broker import InstrumentSpec, OrderRequest, PaperBroker  # noqa: E402
from kestrel.config import init_state, load_config, state_paths  # noqa: E402
from kestrel.data import Bar, generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.execution import ExecutionEngine  # noqa: E402
from kestrel.ledger import load_ledger  # noqa: E402
from kestrel.live_state import LivePositionStateMachine  # noqa: E402
from kestrel.review import goal_checks, run_review  # noqa: E402


def fill(fid, ts, side, qty, price, fee=0.0, symbol="BTCUSDT", **extra):
    row = {
        "fill_id": fid,
        "ts": ts,
        "symbol": symbol,
        "side": side,
        "quantity": qty,
        "price": price,
        "fee": fee,
        "order_id": f"ord-{fid}",
        "client_order_id": f"cid-{fid}",
        "purpose": extra.pop("purpose", "entry"),
        "reduce_only": extra.pop("reduce_only", False),
        "source": extra.pop("source", "test"),
    }
    row.update(extra)
    return row


def setup_state(tmp: str, *, capital: float = 10000.0):
    state_dir = Path(tmp) / "state"
    init_state(state_dir, Path(tmp) / "bars.csv", initial_capital=capital)
    return state_dir, load_config(state_dir)


class AccountMathTests(unittest.TestCase):
    def test_fill_based_continuous_pnl_and_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _ = setup_state(tmp)
            fills = [
                fill("f1", "2026-01-01 00:00:00", "buy", 10, 100, fee=1),
                fill("f2", "2026-01-02 00:00:00", "sell", 5, 110, fee=1),
            ]
            self.assertEqual(record_fills(state_dir, fills), 2)
            self.assertEqual(record_fills(state_dir, fills), 0)
            self.assertEqual(len(load_fills(state_dir)), 2)

            account = mark_account(
                state_dir,
                {"BTCUSDT": 120.0},
                ts="2026-01-02 00:00:00",
                initial_capital=10000.0,
            )
            self.assertAlmostEqual(account["cash"], 9548.0, places=6)
            self.assertAlmostEqual(account["realized_pnl"], 50.0, places=6)
            self.assertAlmostEqual(account["fees_paid"], 2.0, places=6)
            self.assertAlmostEqual(account["unrealized_pnl"], 100.0, places=6)
            self.assertAlmostEqual(account["equity"], 10148.0, places=6)
            self.assertAlmostEqual(account["net_pnl"], 148.0, places=6)
            self.assertAlmostEqual(account["positions"]["BTCUSDT"]["quantity"], 5.0)
            self.assertAlmostEqual(account["positions"]["BTCUSDT"]["avg_price"], 100.0)

            summary = account_summary(state_dir, initial_capital=10000.0)
            self.assertEqual(summary["fills"], 2)
            self.assertEqual(summary["trades"], 1)
            self.assertAlmostEqual(summary["equity"], 10148.0, places=4)
            self.assertAlmostEqual(summary["net_pnl"], 148.0, places=4)
            self.assertAlmostEqual(summary["total_return_pct"], 1.48, places=4)
            self.assertAlmostEqual(summary["total_fees"], 2.0, places=4)
            self.assertAlmostEqual(summary["realized_net_pnl"], 48.0, places=4)
            self.assertAlmostEqual(summary["win_rate_pct"], 100.0, places=1)
            self.assertIsNone(summary["profit_factor"])

            reloaded = load_account(state_dir)
            self.assertAlmostEqual(reloaded["equity"], 10148.0, places=6)

    def test_average_cost_and_short_flip_are_continuous(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _ = setup_state(tmp)
            fills = [
                fill("b1", "2026-01-01 00:00:00", "buy", 1, 100),
                fill("b2", "2026-01-02 00:00:00", "buy", 1, 120),
                fill("s1", "2026-01-03 00:00:00", "sell", 2, 130),
                fill("s2", "2026-01-04 00:00:00", "sell", 1, 125),
            ]
            record_fills(state_dir, fills)
            account = mark_account(
                state_dir, {"BTCUSDT": 120.0}, ts="2026-01-04 00:00:00"
            )
            self.assertAlmostEqual(account["realized_pnl"], 40.0, places=6)
            self.assertAlmostEqual(account["unrealized_pnl"], 5.0, places=6)
            self.assertAlmostEqual(account["cash"], 10165.0, places=6)
            self.assertAlmostEqual(account["equity"], 10045.0, places=6)
            self.assertAlmostEqual(account["net_pnl"], 45.0, places=6)
            pos = account["positions"]["BTCUSDT"]
            self.assertAlmostEqual(pos["quantity"], -1.0)
            self.assertAlmostEqual(pos["avg_price"], 125.0)

    def test_equity_curve_metrics_and_snapshot_dedupe(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _ = setup_state(tmp)
            record_fills(state_dir, [fill("f1", "2026-01-01 00:00:00", "buy", 1, 100)])
            mark_account(state_dir, {"BTCUSDT": 100.0}, ts="2026-01-01 00:00:00")
            mark_account(state_dir, {"BTCUSDT": 110.0}, ts="2026-01-02 00:00:00")
            mark_account(state_dir, {"BTCUSDT": 105.0}, ts="2026-01-03 00:00:00")
            account = mark_account(
                state_dir, {"BTCUSDT": 120.0}, ts="2026-01-04 00:00:00"
            )
            self.assertEqual(len(account["equity_curve"]), 4)
            # Re-marking the same timestamp replaces rather than duplicates.
            account = mark_account(
                state_dir, {"BTCUSDT": 120.0}, ts="2026-01-04 00:00:00"
            )
            self.assertEqual(len(account["equity_curve"]), 4)

            summary = account_summary(state_dir, initial_capital=10000.0)
            self.assertAlmostEqual(summary["equity"], 10020.0, places=4)
            self.assertAlmostEqual(summary["total_return_pct"], 0.2, places=4)
            self.assertAlmostEqual(summary["return_last_30d_pct"], 0.2, places=4)
            expected_dd = (10010.0 - 10005.0) / 10010.0 * 100.0
            self.assertAlmostEqual(summary["max_drawdown_pct"], expected_dd, places=2)
            self.assertEqual(summary["equity_points"], 4)
            self.assertNotEqual(summary["sharpe"], 0.0)

    def test_compute_account_pure_function(self):
        account = compute_account_from_fills(
            [fill("f1", "2026-01-01 00:00:00", "sell", 2, 100, fee=0.5)],
            initial_capital=1000.0,
            mark_prices={"BTCUSDT": 90.0},
        )
        self.assertAlmostEqual(account["cash"], 1199.5, places=6)
        self.assertAlmostEqual(account["equity"], 1019.5, places=6)
        self.assertAlmostEqual(account["unrealized_pnl"], 20.0, places=6)


class BrokerFillSyncTests(unittest.TestCase):
    def _engine(self, tmp, *, partial_fill_ratio=1.0):
        state_dir, cfg = setup_state(tmp)
        cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
        broker = PaperBroker(
            {"BTCUSDT": InstrumentSpec("BTCUSDT", 0.01, 0.0001, 10.0)},
            initial_balances={"USDT": 10000.0},
            state_path=state_paths(state_dir)["broker"],
            partial_fill_ratio=partial_fill_ratio,
            fee_bps=0.0,
            slippage_bps=0.0,
        )
        broker.set_market_price("BTCUSDT", 100.0)
        engine = ExecutionEngine(
            broker,
            state_dir,
            config={
                "max_retries": 1,
                "retry_backoff_seconds": 0.0,
                "order_timeout_seconds": 0.0,
            },
            sleep=lambda _: None,
        )
        return state_dir, cfg, broker, engine

    def test_paper_broker_emits_fills_and_syncs_continuous_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, broker, engine = self._engine(tmp)
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="acct-1",
            )
            self.assertTrue(result["ok"], result)
            fills = broker.get_fills()
            self.assertEqual(len(fills), 1)
            first = fills[0].to_dict()
            self.assertEqual(first["fill_id"], "paper-fill-00000001")
            self.assertEqual(first["side"], "buy")
            self.assertAlmostEqual(first["quantity"], 0.5)
            self.assertAlmostEqual(first["price"], 100.0)
            self.assertEqual(first["purpose"], "entry")
            self.assertEqual(first["source"], "broker")

            account = sync_account_from_broker(
                state_dir,
                cfg,
                broker,
                marks={"BTCUSDT": 100.0},
                ts="2026-01-01 00:00:00",
            )
            self.assertEqual(account["fills"], 1)
            self.assertAlmostEqual(account["cash"], 9950.0, places=6)
            self.assertAlmostEqual(account["equity"], 10000.0, places=6)
            self.assertAlmostEqual(
                account["positions"]["BTCUSDT"]["quantity"], 0.5, places=6
            )

            # TP triggers on the broker; the fill closes the continuous account.
            broker.set_market_price("BTCUSDT", 110.0)
            fills2 = broker.get_fills()
            self.assertEqual(len(fills2), 2)
            self.assertEqual(fills2[1].purpose, "take_profit")
            self.assertTrue(fills2[1].reduce_only)
            account = sync_account_from_broker(
                state_dir,
                cfg,
                broker,
                marks={"BTCUSDT": 110.0},
                ts="2026-01-02 00:00:00",
            )
            self.assertEqual(account["fills"], 2)
            self.assertEqual(account["positions"], {})
            self.assertAlmostEqual(account["realized_pnl"], 5.0, places=6)
            self.assertAlmostEqual(account["equity"], 10005.0, places=6)
            self.assertAlmostEqual(account["net_pnl"], 5.0, places=6)

            summary = account_summary(state_dir, initial_capital=10000.0)
            self.assertEqual(summary["fills"], 2)
            self.assertEqual(summary["trades"], 1)
            self.assertAlmostEqual(summary["equity"], 10005.0, places=4)
            self.assertAlmostEqual(summary["return_last_30d_pct"], 0.05, places=4)
            self.assertEqual(summary["equity_points"], 2)
            # Re-syncing the same broker fills does not double-count.
            sync_account_from_broker(
                state_dir, cfg, broker, marks={"BTCUSDT": 110.0}, ts="2026-01-02 00:00:00"
            )
            self.assertEqual(account_summary(state_dir)["fills"], 2)

    def test_partial_broker_fill_is_journaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, broker, _ = self._engine(tmp, partial_fill_ratio=0.5)
            order = broker.place_order(
                OrderRequest(
                    "partial-1",
                    "BTCUSDT",
                    "buy",
                    "market",
                    1.0,
                    purpose="entry",
                )
            )
            self.assertEqual(order.status, "partially_filled")
            self.assertEqual(order.filled_qty, 0.5)
            fills = broker.get_fills()
            self.assertEqual(len(fills), 1)
            self.assertAlmostEqual(fills[0].quantity, 0.5)
            broker.cancel_order("partial-1")
            self.assertEqual(len(broker.get_fills()), 1)
            account = sync_account_from_broker(
                state_dir, cfg, broker, marks={"BTCUSDT": 100.0}
            )
            self.assertEqual(account["fills"], 1)
            self.assertAlmostEqual(
                account["positions"]["BTCUSDT"]["quantity"], 0.5, places=6
            )


class BrokerEquitySyncTests(unittest.TestCase):
    def test_mark_to_market_sync_adopts_perp_equity_and_initial_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, capital=1002.0)
            cfg["execution"]["quote_currency"] = "USDC"
            broker = PaperBroker(
                {"BTC": InstrumentSpec("BTC", 0.1, 0.00001, 10.0)},
                initial_balances={"USDC": 2.37},
                quote_currency="USDC",
                market_type="futures",
            )
            broker.balances_mark_to_market = True
            broker.set_market_price("BTC", 45000.0)
            broker._state["positions"]["BTC"] = {"quantity": -0.00056, "avg_price": 44602.0}
            account = sync_account_from_broker(state_dir, cfg, broker)
            self.assertEqual(account["initial_capital"], 2.37)
            self.assertEqual(load_config(state_dir)["initial_capital"], 2.37)
            self.assertEqual(account["equity"], 2.37)
            self.assertEqual(account["cash"], 2.37)
            self.assertEqual(account["positions"]["BTC"]["quantity"], -0.00056)
            self.assertEqual(account_summary(state_dir)["equity"], 2.37)
            # Later marks and balances must not rebuild the fictitious spot cash.
            broker._state["balances"]["USDC"]["free"] = 2.40
            account = sync_account_from_broker(state_dir, cfg, broker)
            self.assertEqual(account["equity"], 2.40)
            self.assertEqual(account["initial_capital"], 2.37)
            self.assertEqual(mark_account(state_dir, {"BTC": 45000.0})["equity"], 2.40)

    def test_existing_epoch_uses_broker_equity_without_rebasing_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, capital=100.0)
            cfg["execution"]["quote_currency"] = "USDC"
            mark_account(state_dir, {}, initial_capital=100.0)
            broker = PaperBroker(
                {"BTC": InstrumentSpec("BTC", 0.1, 0.00001, 10.0)},
                initial_balances={"USDC": 2.37}, quote_currency="USDC", market_type="futures",
            )
            broker.balances_mark_to_market = True
            account = sync_account_from_broker(state_dir, cfg, broker)
            self.assertEqual(account["initial_capital"], 100.0)
            self.assertEqual(account["equity"], 2.37)
            self.assertEqual(load_config(state_dir)["initial_capital"], 100.0)

    def test_mtm_missing_balance_fails_before_creating_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, capital=1002.0)
            cfg["execution"]["quote_currency"] = "USDC"
            broker = PaperBroker(
                {"BTC": InstrumentSpec("BTC", 0.1, 0.00001, 10.0)},
                initial_balances={"USDT": 1002.0},
            )
            broker.balances_mark_to_market = True
            from kestrel.account import AccountError
            with self.assertRaises(AccountError):
                sync_account_from_broker(state_dir, cfg, broker)
            self.assertIsNone(load_account(state_dir))
            self.assertEqual(load_config(state_dir)["initial_capital"], 1002.0)

    def test_first_sync_can_ignore_pre_baseline_fills(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, capital=1002.0)
            cfg["execution"].update({"quote_currency": "USDC", "account_fills_since": "2026-01-02T00:00:00Z"})
            broker = PaperBroker(
                {"BTC": InstrumentSpec("BTC", 0.1, 0.00001, 10.0)},
                initial_balances={"USDC": 2.37}, quote_currency="USDC", market_type="futures",
            )
            broker.balances_mark_to_market = True
            from unittest import mock
            broker.get_fills = mock.Mock(return_value=[
                fill("old", "2026-01-01T00:00:00Z", "sell", 0.00056, 44602, symbol="BTC"),
                fill("new", "2026-01-03T00:00:00Z", "buy", 0.00056, 45000, symbol="BTC"),
            ])
            account = sync_account_from_broker(state_dir, cfg, broker)
            self.assertEqual(account["fills"], 1)
            self.assertEqual([f["fill_id"] for f in load_fills(state_dir)], ["new"])
            self.assertEqual(sync_account_from_broker(state_dir, cfg, broker)["fills"], 1)


class LiveAccountIntegrationTests(unittest.TestCase):
    def test_live_state_fills_feed_continuous_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = init_state(state_dir, Path(tmp) / "bars.csv")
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
            bars = [
                Bar(datetime(2026, 1, 1), 100, 100.5, 99.5, 100, 1000),
                Bar(datetime(2026, 1, 2), 100, 100.5, 99.5, 100, 1000),
                Bar(datetime(2026, 1, 3), 101, 101.5, 100.5, 101, 1000),
            ]
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(
                bars, now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            self.assertIsNotNone(res["state"]["position"])
            fills = load_fills(state_dir)
            self.assertEqual(len(fills), 1)
            self.assertEqual(fills[0]["source"], "live_state")
            self.assertEqual(fills[0]["purpose"], "entry")
            account = load_account(state_dir)
            self.assertEqual(account["fills"], 1)
            self.assertAlmostEqual(
                account["positions"]["BTCUSDT"]["quantity"],
                res["state"]["position"]["units"],
                places=8,
            )
            self.assertAlmostEqual(account["equity"], res["state"]["equity"], places=4)
            self.assertEqual(len(account["equity_curve"]), 3)

            # Stop-loss bar exits and updates both the legacy ledger and account.
            bars2 = bars + [
                Bar(datetime(2026, 1, 4), 90, 92, 89, 92, 1000)
            ]
            res2 = machine.advance(bars2, now=datetime(2026, 1, 10, 12, 0))
            self.assertEqual(res2["actions"], ["stop_loss"])
            fills = load_fills(state_dir)
            self.assertEqual(len(fills), 2)
            self.assertEqual(fills[1]["purpose"], "stop_loss")
            self.assertTrue(fills[1]["reduce_only"])
            account = load_account(state_dir)
            self.assertEqual(account["positions"], {})
            self.assertAlmostEqual(account["equity"], res2["state"]["equity"], places=4)
            summary = account_summary(state_dir, initial_capital=10000.0)
            self.assertEqual(summary["fills"], 2)
            self.assertEqual(summary["trades"], 1)
            self.assertLess(summary["net_pnl"], 0.0)
            # Legacy ledger is still written idempotently for compatibility.
            self.assertEqual(len(load_ledger(state_dir)), 1)
            self.assertAlmostEqual(
                summary["realized_pnl"], load_ledger(state_dir)[0]["pnl"], places=2
            )


class ReviewLiveScoringTests(unittest.TestCase):
    def test_goals_and_review_score_live_account_not_backtest(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars = generate_synthetic(600, seed=42)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path, initial_capital=10000.0)
            cfg = load_config(state_dir)

            # Live account loses 50% while the synthetic backtest baseline is
            # computed separately; goal checks must use the live account.
            record_fills(
                state_dir,
                [fill("loss-1", "2026-01-01 00:00:00", "buy", 100, 100)],
                initial_capital=10000.0,
            )
            mark_account(
                state_dir,
                {"BTCUSDT": 50.0},
                ts=bars[-1].ts.strftime("%Y-%m-%d %H:%M:%S"),
                initial_capital=10000.0,
            )
            live = account_summary(state_dir, initial_capital=10000.0)
            self.assertAlmostEqual(live["total_return_pct"], -50.0, places=4)

            res = run_review(state_dir)
            self.assertEqual(res["goal_checks"], goal_checks(live, cfg["goals"]))
            floor = next(
                c for c in res["goal_checks"] if c["name"] == "Failure floor"
            )
            self.assertEqual(floor["actual"], "-50.0%")
            self.assertFalse(floor["passed"])
            self.assertAlmostEqual(
                res["live_account"]["total_return_pct"], -50.0, places=4
            )
            report = Path(res["report"]).read_text()
            self.assertIn("Numeric goals vs live account", report)
            self.assertIn("Live account ledger (fill-based, continuous)", report)
            self.assertIn("-50.0%", report)
            self.assertNotIn("Goals missed on validation", report)
            # Frozen baseline metrics are not what scored the goals.
            self.assertNotIn("[MISS] Failure floor: target > -15.0%, actual 0.0%", report)

    def test_empty_live_account_scores_zero_live_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars = generate_synthetic(120, seed=3)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path, initial_capital=10000.0)
            summary = account_summary(state_dir, initial_capital=10000.0)
            self.assertEqual(summary["fills"], 0)
            self.assertAlmostEqual(summary["equity"], 10000.0, places=4)
            self.assertAlmostEqual(summary["total_return_pct"], 0.0, places=4)


class AccountCliTests(unittest.TestCase):
    def test_order_syncs_account_and_account_command_reports_it(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = generate_synthetic(120, seed=42)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path)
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
                        "cli-acct-1",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            self.assertEqual(len(load_fills(state_dir)), 1)
            account = load_account(state_dir)
            self.assertEqual(account["fills"], 1)
            self.assertAlmostEqual(
                account["positions"]["BTCUSDT"]["quantity"], 0.5, places=6
            )

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["account", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0, out.getvalue())
            data = json.loads(out.getvalue())
            self.assertEqual(data["summary"]["fills"], 1)
            self.assertEqual(data["summary"]["trades"], 0)
            self.assertAlmostEqual(
                data["summary"]["equity"], account["equity"], places=4
            )
            state_file = data["account"]
            self.assertEqual(
                state_file["positions"]["BTCUSDT"]["quantity"], 0.5
            )

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["status", "--state", str(state_dir)])
            self.assertEqual(rc, 0)
            status = json.loads(out.getvalue())
            self.assertEqual(status["account"]["fills"], 1)
            self.assertAlmostEqual(
                status["account"]["equity"], data["summary"]["equity"], places=4
            )

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    ["account", "--state", str(state_dir), "--sync", "--json"]
                )
            self.assertEqual(rc, 0, out.getvalue())
            synced = json.loads(out.getvalue())
            self.assertEqual(synced["summary"]["fills"], 1)


if __name__ == "__main__":
    unittest.main()
