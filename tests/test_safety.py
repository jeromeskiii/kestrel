from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.account import load_account  # noqa: E402
from kestrel.broker import (  # noqa: E402
    BrokerAdapter,
    InstrumentSpec,
    OrderRequest,
    PaperBroker,
)
from kestrel.config import (  # noqa: E402
    LockError,
    init_state,
    load_baseline,
    load_config,
    save_baseline,
    save_config,
    set_mode,
    state_lock,
    state_paths,
)
from kestrel.data import generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.execution import ExecutionEngine, make_client_order_id  # noqa: E402
from kestrel.ledger import load_ledger  # noqa: E402
from kestrel.memory import load_entries  # noqa: E402
from kestrel.promotion import (  # noqa: E402
    load_promotion_intent,
    reconcile_promotions,
)
from kestrel.review import compute_baseline, run_review  # noqa: E402


def make_cli_state(tmp: str):
    csv_path = Path(tmp) / "bars.csv"
    save_bars_csv(generate_synthetic(120, seed=42), csv_path)
    state_dir = Path(tmp) / "state"
    init_state(state_dir, csv_path)
    return state_dir, csv_path


def make_review_state(tmp: str):
    csv_path = Path(tmp) / "bars.csv"
    bars = generate_synthetic(2600, seed=42)
    save_bars_csv(bars, csv_path)
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, csv_path, initial_capital=10000.0)
    save_baseline(state_dir, compute_baseline(cfg, bars))
    set_mode(state_dir, "write")
    return state_dir, cfg, bars


class CycleLockTests(unittest.TestCase):
    def test_order_cancel_reconcile_live_blocked_when_lock_held(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _ = make_cli_state(tmp)
            with state_lock(state_dir):
                for argv in (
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
                        "locked-order",
                    ],
                    ["cancel", "kst-missing", "--state", str(state_dir)],
                    ["reconcile", "--state", str(state_dir)],
                    ["live", "--state", str(state_dir)],
                    ["paper", "--state", str(state_dir)],
                    ["mode", "write", "--state", str(state_dir)],
                    ["advance", "--state", str(state_dir)],
                    ["serve", "--state", str(state_dir), "--once"],
                ):
                    out = io.StringIO()
                    with redirect_stdout(out):
                        rc = cli_main(argv)
                    self.assertEqual(rc, 1, f"{argv}: {out.getvalue()}")
                    self.assertIn("locked", out.getvalue().lower(), argv)
            self.assertFalse(state_paths(state_dir)["fills"].exists())
            self.assertFalse(state_paths(state_dir)["broker"].exists())
            self.assertIsNone(load_config(state_dir).get("last_error"))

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
                        "locked-order",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            self.assertTrue(state_paths(state_dir)["fills"].exists())

    def test_concurrent_identical_orders_do_not_double_fill(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _ = make_cli_state(tmp)
            argv = [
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
                "race-1",
                "--json",
            ]

            def place():
                out = io.StringIO()
                with redirect_stdout(out):
                    return cli_main(argv)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: place(), range(2)))
            self.assertTrue(all(rc in (0, 1) for rc in results))
            # Even if one cycle was blocked by the lock and the other ran later,
            # exactly one entry fill exists for the idempotent intent.
            from kestrel.account import load_fills

            entry_fills = [
                f for f in load_fills(state_dir) if f.get("purpose") == "entry"
            ]
            self.assertEqual(len(entry_fills), 1)
            self.assertEqual(len(load_ledger(state_dir)), 0)

    def test_run_review_still_raises_lock_error_when_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, _ = make_review_state(tmp)
            with state_lock(state_dir):
                with self.assertRaises(LockError):
                    run_review(state_dir)


class PromotionRecoveryTests(unittest.TestCase):
    def _assert_consistent_promotion(self, state_dir, cfg_before, review_no=1):
        cfg_after = load_config(state_dir)
        self.assertEqual(cfg_after["version"], cfg_before["version"] + 1)
        self.assertEqual(cfg_after["mode"], "read_only")
        changed = [
            k
            for k in cfg_before["params"]
            if cfg_after["params"][k] != cfg_before["params"][k]
        ]
        self.assertEqual(len(changed), 1)
        baseline = load_baseline(state_dir)
        self.assertEqual(baseline["version"], cfg_after["version"])
        self.assertEqual(baseline["params"], cfg_after["params"])
        entries = load_entries(state_dir)
        decisions = [e for e in entries if e.get("kind") == "decision"]
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["strategy_version"], cfg_after["version"])
        self.assertEqual(decisions[0]["review_no"], review_no)
        history = [
            json.loads(line)
            for line in state_paths(state_dir)["history"].read_text().splitlines()
            if line.strip()
        ]
        matching = [
            h for h in history if h.get("review_no") == review_no and h.get("applied")
        ]
        self.assertGreaterEqual(len(matching), 1)
        self.assertTrue(matching[0].get("promotion_id"))
        self.assertTrue(Path(matching[0]["report"]).exists())
        intent = load_promotion_intent(state_dir)
        self.assertEqual(intent["status"], "committed")
        return matching, decisions, history

    def test_recovery_after_crash_before_decision_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = make_review_state(tmp)
            with mock.patch(
                "kestrel.promotion.memory.append_entry",
                side_effect=RuntimeError("interrupted before journal"),
            ):
                with self.assertRaises(RuntimeError):
                    run_review(state_dir)
            # Config moved to the promoted state while memory journal did not.
            cfg_mid = load_config(state_dir)
            self.assertEqual(cfg_mid["version"], 2)
            self.assertEqual(load_entries(state_dir), [])
            intent = load_promotion_intent(state_dir)
            self.assertEqual(intent["status"], "pending")
            self.assertFalse(state_paths(state_dir)["history"].exists())

            result = reconcile_promotions(state_dir)
            self.assertEqual(result["status"], "recovered")
            matching, decisions, history = self._assert_consistent_promotion(
                state_dir, cfg_before
            )
            self.assertEqual(len(matching), 1)
            self.assertEqual(len(history), 1)
            # Idempotent: reconciling again changes nothing.
            again = reconcile_promotions(state_dir)
            self.assertEqual(again["status"], "committed")
            self.assertEqual(len(load_entries(state_dir)), 1)
            self.assertEqual(
                len(state_paths(state_dir)["history"].read_text().strip().splitlines()),
                1,
            )

    def test_recovery_after_crash_before_config_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = make_review_state(tmp)
            with mock.patch(
                "kestrel.promotion.save_config",
                side_effect=RuntimeError("interrupted before config"),
            ):
                with self.assertRaises(RuntimeError):
                    run_review(state_dir)
            self.assertEqual(load_config(state_dir)["version"], 1)
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")
            result = reconcile_promotions(state_dir)
            self.assertEqual(result["status"], "recovered")
            self._assert_consistent_promotion(state_dir, cfg_before)

    def test_recovery_after_crash_before_history_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = make_review_state(tmp)
            with mock.patch(
                "kestrel.promotion.append_history_once",
                side_effect=RuntimeError("interrupted before history"),
            ):
                with self.assertRaises(RuntimeError):
                    run_review(state_dir)
            # Config, baseline, decision and report already exist, history does not.
            self.assertEqual(load_config(state_dir)["version"], 2)
            self.assertEqual(len(load_entries(state_dir)), 1)
            self.assertFalse(state_paths(state_dir)["history"].exists())
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")

            result = reconcile_promotions(state_dir)
            self.assertEqual(result["status"], "recovered")
            matching, decisions, history = self._assert_consistent_promotion(
                state_dir, cfg_before
            )
            self.assertEqual(len(decisions), 1)
            self.assertEqual(len(history), 1)

    def test_restarted_review_recovers_pending_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = make_review_state(tmp)
            with mock.patch(
                "kestrel.promotion.memory.append_entry",
                side_effect=RuntimeError("crash"),
            ):
                with self.assertRaises(RuntimeError):
                    run_review(state_dir)
            # Restarting review recovers first, then runs the next review.
            res = run_review(state_dir)
            self.assertGreaterEqual(res["review_no"], 2)
            entries = load_entries(state_dir)
            decisions = [e for e in entries if e.get("kind") == "decision"]
            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0]["review_no"], 1)
            self.assertEqual(load_config(state_dir)["version"], 2)
            intent = load_promotion_intent(state_dir)
            self.assertEqual(intent["status"], "committed")


class CrashAfterPlaceAdapter(BrokerAdapter):
    def __init__(self, inner: PaperBroker, *, crash_after: int = 1):
        self.inner = inner
        self.crash_after = crash_after
        self.places = 0

    def get_instrument(self, symbol):
        return self.inner.get_instrument(symbol)

    def get_balances(self):
        return self.inner.get_balances()

    def get_positions(self):
        return self.inner.get_positions()

    def get_open_orders(self, symbol=None):
        return self.inner.get_open_orders(symbol)

    def get_order(self, client_order_id):
        return self.inner.get_order(client_order_id)

    def get_fills(self):
        return self.inner.get_fills()

    def get_market_price(self, symbol):
        return self.inner.get_market_price(symbol)

    def place_order(self, request):
        self.places += 1
        order = self.inner.place_order(request)
        if self.places <= self.crash_after:
            raise RuntimeError("simulated process crash after broker accept")
        return order

    def cancel_order(self, client_order_id):
        return self.inner.cancel_order(client_order_id)


class BrokerRecoveryTests(unittest.TestCase):
    def _engine_state(self, tmp: str, broker: PaperBroker):
        state_dir = Path(tmp) / "state"
        init_state(state_dir, Path(tmp) / "bars.csv")
        return state_dir, ExecutionEngine(
            broker,
            state_dir,
            config={
                "risk": {"max_position_notional": 100000.0},
                "initial_capital": 10000.0,
                "order_timeout_seconds": 0.0,
                "retry_backoff_seconds": 0.0,
            },
            sleep=lambda _: None,
        )

    def _broker(self, state_dir):
        broker = PaperBroker(
            {"BTCUSDT": InstrumentSpec("BTCUSDT", 0.01, 0.0001, 10.0)},
            initial_balances={"USDT": 10000.0},
            state_path=state_paths(state_dir)["broker"],
            fee_bps=0.0,
            slippage_bps=0.0,
            market_type="spot",
        )
        broker.set_market_price("BTCUSDT", 100.0)
        return broker

    def test_restart_after_crash_post_accept_does_not_double_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            init_state(state_dir, Path(tmp) / "bars.csv")
            broker = self._broker(state_dir)
            crash_adapter = CrashAfterPlaceAdapter(broker)
            engine = ExecutionEngine(
                crash_adapter,
                state_dir,
                config={
                    "risk": {"max_position_notional": 100000.0},
                    "initial_capital": 10000.0,
                    "order_timeout_seconds": 0.0,
                    "retry_backoff_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            with self.assertRaises(RuntimeError):
                engine.place_bracket(
                    "BTCUSDT",
                    "buy",
                    0.5,
                    stop_loss=95.0,
                    take_profit=110.0,
                    intent_key="crash-1",
                )
            self.assertEqual(len(broker.get_fills()), 1)
            self.assertEqual(len(broker.get_open_orders()), 0)

            # Restart: new broker/engine from persisted broker state.
            restarted_broker = self._broker(state_dir)
            restarted_engine = ExecutionEngine(
                restarted_broker,
                state_dir,
                config={
                    "risk": {"max_position_notional": 100000.0},
                    "initial_capital": 10000.0,
                    "order_timeout_seconds": 0.0,
                    "retry_backoff_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            result = restarted_engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="crash-1",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(
                result["entry"]["client_order_id"],
                make_client_order_id("crash-1", "entry"),
            )
            self.assertEqual(len(restarted_broker.get_fills()), 1)
            self.assertAlmostEqual(
                restarted_broker.get_positions()["BTCUSDT"].quantity, 0.5
            )
            self.assertEqual(len(restarted_broker.get_open_orders()), 2)

    def test_reconcile_recovers_broker_filled_order_missing_locally(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            init_state(state_dir, Path(tmp) / "bars.csv")
            broker = self._broker(state_dir)
            # Broker accepted and filled an order while local state was lost.
            broker.place_order(
                OrderRequest(
                    "orphan-cid",
                    "BTCUSDT",
                    "buy",
                    "market",
                    0.5,
                    purpose="entry",
                )
            )
            self.assertEqual(len(broker.get_fills()), 1)
            engine = ExecutionEngine(
                broker,
                state_dir,
                config={
                    "risk": {"max_position_notional": 100000.0},
                    "initial_capital": 10000.0,
                    "order_timeout_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            report = engine.reconcile()
            self.assertFalse(report["ok"])
            self.assertIn(
                "recovered_order",
                {d["type"] for d in report["discrepancies"]},
            )
            local_orders = json.loads(
                state_paths(state_dir)["execution"].read_text()
            )["orders"]
            self.assertIn("orphan-cid", local_orders)
            self.assertEqual(local_orders["orphan-cid"]["status"], "filled")
            self.assertEqual(len(broker.get_fills()), 1)

            # Re-submitting the same client id adopts the broker order, no new fill.
            engine.submit_order(
                "BTCUSDT",
                "buy",
                0.5,
                client_order_id="orphan-cid",
                purpose="entry",
            )
            self.assertEqual(len(broker.get_fills()), 1)
            # Re-reconciling does not duplicate the recovery discrepancy.
            report2 = engine.reconcile()
            self.assertNotIn(
                "recovered_order",
                {d["type"] for d in report2["discrepancies"]},
            )


if __name__ == "__main__":
    unittest.main()
