from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.broker import (  # noqa: E402
    BrokerAdapter,
    InstrumentSpec,
    OrderRejectedError,
    OrderRequest,
    PaperBroker,
    TransientBrokerError,
)
from kestrel.config import (  # noqa: E402
    init_state,
    load_config,
    save_baseline,
    state_paths,
)
from kestrel.data import generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.execution import (  # noqa: E402
    ExecutionEngine,
    ExecutionError,
    build_engine,
    load_execution_state,
    make_client_order_id,
)
from kestrel.review import compute_baseline  # noqa: E402


def btc_spec(**overrides) -> InstrumentSpec:
    base = {
        "symbol": "BTCUSDT",
        "tick_size": 0.01,
        "lot_size": 0.001,
        "min_notional": 10.0,
    }
    base.update(overrides)
    return InstrumentSpec(**base)


def make_engine(
    tmp: str,
    *,
    partial_fill_ratio: float = 1.0,
    initial_balance: float = 10000.0,
    max_retries: int = 2,
    adapter=None,
    sleep=None,
):
    state_dir = Path(tmp) / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if adapter is None:
        adapter = PaperBroker(
            {"BTCUSDT": btc_spec()},
            initial_balances={"USDT": initial_balance},
            state_path=state_paths(state_dir)["broker"],
            partial_fill_ratio=partial_fill_ratio,
            fee_bps=0.0,
            slippage_bps=0.0,
        )
        adapter.set_market_price("BTCUSDT", 100.0)
    engine = ExecutionEngine(
        adapter,
        state_dir,
        config={
            "max_retries": max_retries,
            "retry_backoff_seconds": 0.0,
            "order_timeout_seconds": 0.0,
            "poll_interval_seconds": 0.0,
        },
        sleep=sleep or (lambda _: None),
    )
    return engine, adapter, state_dir


class FlakyAdapter(BrokerAdapter):
    """Delegating adapter that injects transient transport failures."""

    def __init__(self, inner: PaperBroker, *, fail_before: int = 0, fail_after: int = 0, always_fail: bool = False):
        self.inner = inner
        self.fail_before = fail_before
        self.fail_after = fail_after
        self.always_fail = always_fail
        self.place_calls = 0
        self.forwarded = 0
        self.get_order_calls = 0

    def get_instrument(self, symbol):
        return self.inner.get_instrument(symbol)

    def get_balances(self):
        return self.inner.get_balances()

    def get_positions(self):
        return self.inner.get_positions()

    def get_open_orders(self, symbol=None):
        return self.inner.get_open_orders(symbol)

    def get_order(self, client_order_id):
        self.get_order_calls += 1
        return self.inner.get_order(client_order_id)

    def get_market_price(self, symbol):
        return self.inner.get_market_price(symbol)

    def place_order(self, request):
        self.place_calls += 1
        if self.always_fail or self.fail_before > 0:
            if self.fail_before > 0:
                self.fail_before -= 1
            raise TransientBrokerError("simulated transport failure")
        self.forwarded += 1
        order = self.inner.place_order(request)
        if self.fail_after > 0:
            self.fail_after -= 1
            raise TransientBrokerError("simulated lost acknowledgement")
        return order

    def cancel_order(self, client_order_id):
        return self.inner.cancel_order(client_order_id)


class ConstraintTests(unittest.TestCase):
    def test_instrument_rounding_and_validation(self):
        spec = btc_spec()
        self.assertAlmostEqual(spec.round_quantity(0.00199), 0.001)
        self.assertEqual(spec.round_quantity(0.0009), 0.0)
        self.assertAlmostEqual(spec.round_price(100.123, "nearest"), 100.12)
        self.assertAlmostEqual(spec.round_price(100.121, "down"), 100.12)
        self.assertAlmostEqual(spec.round_price(100.121, "up"), 100.13)
        spec.validate_price(100.12)
        with self.assertRaises(OrderRejectedError):
            spec.validate_price(100.123)
        spec.validate_quantity(0.001)
        with self.assertRaises(OrderRejectedError):
            spec.validate_quantity(0.0015)
        spec.validate_notional(0.1, 100.0)
        with self.assertRaises(OrderRejectedError):
            spec.validate_notional(0.05, 100.0)

    def test_paper_broker_rejects_off_grid_lot_and_min_notional(self):
        broker = PaperBroker(
            {"BTCUSDT": btc_spec()},
            initial_balances={"USDT": 10000.0},
            fee_bps=0.0,
            slippage_bps=0.0,
        )
        broker.set_market_price("BTCUSDT", 100.0)
        with self.assertRaises(OrderRejectedError):
            broker.place_order(
                OrderRequest("off-tick", "BTCUSDT", "buy", "limit", 0.2, 100.005)
            )
        with self.assertRaises(OrderRejectedError):
            broker.place_order(
                OrderRequest("off-lot", "BTCUSDT", "buy", "market", 0.0015)
            )
        with self.assertRaises(OrderRejectedError):
            broker.place_order(
                OrderRequest("too-small", "BTCUSDT", "buy", "market", 0.05)
            )
        self.assertEqual(broker.get_open_orders(), [])
        self.assertEqual(broker.get_positions(), {})

    def test_engine_normalizes_price_and_quantity(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp)
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5009,
                entry_type="limit",
                price=100.0,
                stop_loss=94.999,
                take_profit=110.004,
                intent_key="normalize",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["entry"]["quantity"], 0.5)
            self.assertEqual(result["entry"]["price"], 100.0)
            self.assertEqual(result["stop_loss"]["price"], 95.0)
            self.assertEqual(result["take_profit"]["price"], 110.0)
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)

            rejected = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.05,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="min-notional",
            )
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["status"], "rejected")
            self.assertIn("minimum", rejected["entry"]["reject_reason"])
            self.assertIsNone(rejected["stop_loss"])
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)


class BracketTests(unittest.TestCase):
    def test_client_order_ids_are_deterministic_and_distinct(self):
        cid1 = make_client_order_id("intent-a", "entry")
        cid2 = make_client_order_id("intent-a", "entry")
        sl = make_client_order_id("intent-a", "stop_loss")
        tp = make_client_order_id("intent-a", "take_profit")
        self.assertEqual(cid1, cid2)
        self.assertEqual(len({cid1, sl, tp}), 3)
        self.assertLessEqual(len(cid1), 36)
        self.assertTrue(cid1.startswith("kst-"))

    def test_bracket_places_entry_stop_and_take_profit(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, state_dir = make_engine(tmp)
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="intent-1",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["status"], "filled")
            self.assertEqual(result["protection_status"], "complete")
            self.assertEqual(result["protected_qty"], 0.5)
            self.assertEqual(
                result["entry"]["client_order_id"],
                make_client_order_id("intent-1", "entry"),
            )
            self.assertEqual(result["entry"]["filled_qty"], 0.5)
            self.assertEqual(result["stop_loss"]["status"], "open")
            self.assertEqual(result["stop_loss"]["side"], "sell")
            self.assertEqual(result["stop_loss"]["order_type"], "stop_loss")
            self.assertEqual(result["stop_loss"]["price"], 95.0)
            self.assertTrue(result["stop_loss"]["reduce_only"])
            self.assertEqual(result["take_profit"]["status"], "open")
            self.assertEqual(result["take_profit"]["side"], "sell")
            self.assertEqual(result["take_profit"]["order_type"], "take_profit")
            self.assertEqual(result["take_profit"]["price"], 110.0)
            self.assertTrue(result["take_profit"]["reduce_only"])

            positions = broker.get_positions()
            self.assertAlmostEqual(positions["BTCUSDT"].quantity, 0.5)
            self.assertAlmostEqual(broker.get_balances()["USDT"]["free"], 9950.0)
            open_orders = broker.get_open_orders()
            self.assertEqual(
                {o.purpose for o in open_orders}, {"stop_loss", "take_profit"}
            )

            # Repeating the same intent is idempotent: no duplicate orders or fills.
            again = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="intent-1",
            )
            self.assertEqual(
                again["entry"]["client_order_id"], result["entry"]["client_order_id"]
            )
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)
            self.assertEqual(len(broker.get_open_orders()), 2)
            entries = [
                o
                for o in load_execution_state(state_dir)["orders"].values()
                if o["purpose"] == "entry"
            ]
            self.assertEqual(len(entries), 1)

            report = engine.reconcile()
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["discrepancies"], [])
            self.assertEqual(report["unprotected_positions"], [])

    def test_short_bracket_uses_buy_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp)
            result = engine.place_bracket(
                "BTCUSDT",
                "sell",
                0.5,
                stop_loss=105.0,
                take_profit=90.0,
                intent_key="short-1",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["stop_loss"]["side"], "buy")
            self.assertEqual(result["take_profit"]["side"], "buy")
            self.assertEqual(result["stop_loss"]["price"], 105.0)
            self.assertEqual(result["take_profit"]["price"], 90.0)
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, -0.5)
            self.assertTrue(engine.reconcile()["ok"])

    def test_unfilled_entry_is_canceled_with_no_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp)
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                entry_type="limit",
                price=90.0,
                stop_loss=85.0,
                take_profit=110.0,
                intent_key="unfilled",
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"], "canceled")
            self.assertEqual(result["entry"]["filled_qty"], 0.0)
            self.assertEqual(result["entry"]["status"], "canceled")
            self.assertIsNone(result["stop_loss"])
            self.assertIsNone(result["take_profit"])
            self.assertEqual(broker.get_positions(), {})
            self.assertEqual(broker.get_open_orders(), [])

    def test_partial_fill_protects_only_filled_quantity(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp, partial_fill_ratio=0.5)
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                1.0,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="partial-1",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["status"], "partially_filled")
            self.assertEqual(result["entry"]["quantity"], 1.0)
            self.assertEqual(result["entry"]["filled_qty"], 0.5)
            self.assertEqual(result["entry"]["status"], "canceled")
            self.assertEqual(result["protection_status"], "complete")
            self.assertEqual(result["protected_qty"], 0.5)
            self.assertEqual(result["stop_loss"]["quantity"], 0.5)
            self.assertEqual(result["take_profit"]["quantity"], 0.5)
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)
            self.assertTrue(engine.reconcile()["ok"])

    def test_retry_completes_missing_protection_after_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp)
            entry_cid = make_client_order_id("crash-1", "entry")
            entry = engine.submit_order(
                "BTCUSDT",
                "buy",
                0.5,
                client_order_id=entry_cid,
                purpose="entry",
            )
            self.assertEqual(entry.status, "filled")
            self.assertEqual(broker.get_open_orders(), [])
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="crash-1",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["protection_status"], "complete")
            self.assertEqual(len(broker.get_open_orders()), 2)
            self.assertEqual(result["entry"]["client_order_id"], entry_cid)

    def test_rejected_entry_is_recorded_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            state_dir.mkdir(parents=True, exist_ok=True)

            class CountingBroker(PaperBroker):
                def __init__(self, *_args, **_kwargs):
                    super().__init__(*_args, **_kwargs)
                    self.place_calls = 0

                def place_order(self, request):
                    self.place_calls += 1
                    return super().place_order(request)

            counting = CountingBroker(
                {"BTCUSDT": btc_spec()},
                initial_balances={"USDT": 10.0},
                state_path=state_paths(state_dir)["broker"],
                fee_bps=0.0,
                slippage_bps=0.0,
            )
            counting.set_market_price("BTCUSDT", 100.0)
            engine = ExecutionEngine(
                counting,
                state_dir,
                config={
                    "max_retries": 3,
                    "retry_backoff_seconds": 0.0,
                    "order_timeout_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="broke",
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"], "rejected")
            self.assertIn("insufficient", result["entry"]["reject_reason"])
            self.assertEqual(counting.place_calls, 1)
            self.assertEqual(counting.get_positions(), {})
            self.assertEqual(counting.get_balances()["USDT"]["free"], 10.0)
            self.assertIsNone(result["stop_loss"])
            self.assertIsNone(result["take_profit"])

            # Idempotent retry returns the recorded rejection without re-placing.
            again = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="broke",
            )
            self.assertEqual(again["status"], "rejected")
            self.assertEqual(counting.place_calls, 1)


class RetryTests(unittest.TestCase):
    def test_transient_place_failure_retries_same_client_order_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            state_dir.mkdir(parents=True)
            broker = PaperBroker(
                {"BTCUSDT": btc_spec()},
                initial_balances={"USDT": 10000.0},
                state_path=state_paths(state_dir)["broker"],
                fee_bps=0.0,
                slippage_bps=0.0,
            )
            broker.set_market_price("BTCUSDT", 100.0)
            flaky = FlakyAdapter(broker, fail_before=1)
            engine = ExecutionEngine(
                flaky,
                state_dir,
                config={
                    "max_retries": 2,
                    "retry_backoff_seconds": 0.0,
                    "order_timeout_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="flaky-1",
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["status"], "filled")
            # entry: 2 attempts (1 failed, 1 forwarded); SL/TP: 1 each.
            self.assertEqual(flaky.place_calls, 4)
            self.assertEqual(flaky.forwarded, 3)
            self.assertEqual(
                result["entry"]["client_order_id"],
                make_client_order_id("flaky-1", "entry"),
            )
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)
            self.assertEqual(len(broker.get_open_orders()), 2)

    def test_lost_acknowledgement_reconciles_instead_of_duplicating(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            state_dir.mkdir(parents=True)
            broker = PaperBroker(
                {"BTCUSDT": btc_spec()},
                initial_balances={"USDT": 10000.0},
                state_path=state_paths(state_dir)["broker"],
                fee_bps=0.0,
                slippage_bps=0.0,
            )
            broker.set_market_price("BTCUSDT", 100.0)
            flaky = FlakyAdapter(broker, fail_after=1)
            engine = ExecutionEngine(
                flaky,
                state_dir,
                config={
                    "max_retries": 2,
                    "retry_backoff_seconds": 0.0,
                    "order_timeout_seconds": 0.0,
                },
                sleep=lambda _: None,
            )
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="acked-lost",
            )
            self.assertTrue(result["ok"], result)
            # Only the entry encountered the lost ack; it was found by client id
            # and never resubmitted.
            self.assertEqual(flaky.place_calls, 3)
            self.assertEqual(flaky.forwarded, 3)
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)
            self.assertEqual(len(broker.get_open_orders()), 2)

    def test_retry_exhaustion_raises_and_records_no_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            state_dir.mkdir(parents=True)
            broker = PaperBroker(
                {"BTCUSDT": btc_spec()},
                initial_balances={"USDT": 10000.0},
                state_path=state_paths(state_dir)["broker"],
            )
            broker.set_market_price("BTCUSDT", 100.0)
            flaky = FlakyAdapter(broker, always_fail=True)
            sleeps = []
            engine = ExecutionEngine(
                flaky,
                state_dir,
                config={
                    "max_retries": 2,
                    "retry_backoff_seconds": 0.1,
                    "order_timeout_seconds": 0.0,
                },
                sleep=sleeps.append,
            )
            with self.assertRaises(ExecutionError):
                engine.place_bracket(
                    "BTCUSDT",
                    "buy",
                    0.5,
                    stop_loss=95.0,
                    take_profit=110.0,
                    intent_key="exhaust",
                )
            self.assertEqual(flaky.place_calls, 3)
            self.assertEqual(sleeps, [0.1, 0.2])
            self.assertEqual(load_execution_state(state_dir)["orders"], {})
            self.assertEqual(broker.get_positions(), {})


class CancelTests(unittest.TestCase):
    def test_cancel_open_and_partially_filled_orders_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp, partial_fill_ratio=0.5)
            order = engine.submit_order(
                "BTCUSDT",
                "buy",
                1.0,
                order_type="limit",
                price=90.0,
                intent_key="cancel-open",
            )
            self.assertEqual(order.status, "open")
            canceled = engine.cancel_order(order.client_order_id)
            self.assertEqual(canceled.status, "canceled")
            self.assertEqual(canceled.filled_qty, 0.0)
            self.assertEqual(engine.cancel_order(order.client_order_id).status, "canceled")
            self.assertEqual(broker.get_open_orders(), [])

            partial = engine.submit_order(
                "BTCUSDT", "buy", 1.0, intent_key="cancel-partial"
            )
            self.assertEqual(partial.status, "partially_filled")
            self.assertEqual(partial.filled_qty, 0.5)
            canceled_partial = engine.cancel_order(partial.client_order_id)
            self.assertEqual(canceled_partial.status, "canceled")
            self.assertEqual(canceled_partial.filled_qty, 0.5)
            self.assertAlmostEqual(broker.get_positions()["BTCUSDT"].quantity, 0.5)

    def test_cancel_unknown_order_is_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, _, _ = make_engine(tmp)
            with self.assertRaises(ExecutionError):
                engine.cancel_order("kst-does-not-exist")


class ReconcileTests(unittest.TestCase):
    def test_reconcile_syncs_positions_balances_and_adopts_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, state_dir = make_engine(tmp)
            first = engine.start()
            self.assertTrue(first["ok"], first)
            self.assertEqual(first["positions"], {})

            engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="rec-1",
            )
            clean = engine.reconcile()
            self.assertTrue(clean["ok"], clean)
            self.assertAlmostEqual(clean["positions"]["BTCUSDT"]["quantity"], 0.5)
            self.assertEqual(len(clean["open_orders"]), 2)

            # Broker-side fill not known locally: reconcile must detect and sync it.
            broker.place_order(
                OrderRequest(
                    "manual-sell",
                    "BTCUSDT",
                    "sell",
                    "market",
                    0.1,
                    reduce_only=True,
                    purpose="manual",
                )
            )
            drift = engine.reconcile()
            self.assertFalse(drift["ok"])
            types = {d["type"] for d in drift["discrepancies"]}
            self.assertIn("position_mismatch", types)
            self.assertIn("balance_mismatch", types)
            self.assertAlmostEqual(drift["positions"]["BTCUSDT"]["quantity"], 0.4)
            local = load_execution_state(state_dir)
            self.assertAlmostEqual(local["positions"]["BTCUSDT"]["quantity"], 0.4)

            # Unknown broker order is adopted into local state.
            broker.place_order(
                OrderRequest(
                    "orphan-1",
                    "BTCUSDT",
                    "sell",
                    "limit",
                    0.1,
                    price=120.0,
                )
            )
            adopted = engine.reconcile()
            self.assertIn("orphan-1", adopted["adopted_orders"])
            self.assertIn(
                "orphan-1", load_execution_state(state_dir)["orders"]
            )
            self.assertIn(
                "adopted_order", {d["type"] for d in adopted["discrepancies"]}
            )

    def test_reconcile_flags_unprotected_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, _ = make_engine(tmp)
            broker.place_order(
                OrderRequest(
                    "naked-buy", "BTCUSDT", "buy", "market", 0.5, purpose="entry"
                )
            )
            report = engine.reconcile()
            self.assertFalse(report["ok"])
            self.assertEqual(len(report["unprotected_positions"]), 1)
            gap = report["unprotected_positions"][0]
            self.assertEqual(gap["symbol"], "BTCUSDT")
            self.assertEqual(gap["missing"], "stop_loss")
            self.assertAlmostEqual(gap["stop_loss_qty"], 0.0)

    def test_reconcile_picks_up_terminal_orders_and_filled_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, broker, state_dir = make_engine(tmp)
            result = engine.place_bracket(
                "BTCUSDT",
                "buy",
                0.5,
                stop_loss=95.0,
                take_profit=110.0,
                intent_key="trigger-1",
            )
            # Mark falls through the stop; PaperBroker fills the protective stop.
            broker.set_market_price("BTCUSDT", 90.0)
            report = engine.reconcile()
            self.assertEqual(report["positions"], {})
            self.assertIn(
                "position_mismatch", {d["type"] for d in report["discrepancies"]}
            )
            orders = load_execution_state(state_dir)["orders"]
            sl = orders[result["stop_loss"]["client_order_id"]]
            self.assertEqual(sl["status"], "filled")
            self.assertAlmostEqual(sl["avg_fill_price"], 90.0)
            tp = orders[result["take_profit"]["client_order_id"]]
            self.assertEqual(tp["status"], "open")

            # Canceling an order directly at the broker is reconciled locally.
            broker.cancel_order(tp["client_order_id"])
            report2 = engine.reconcile()
            self.assertIn(
                "order_state_updated", {d["type"] for d in report2["discrepancies"]}
            )
            orders2 = load_execution_state(state_dir)["orders"]
            self.assertEqual(orders2[tp["client_order_id"]]["status"], "canceled")


class ConfigAndCliTests(unittest.TestCase):
    def _setup(self, tmp: str, bars_count: int = 260):
        bars = generate_synthetic(bars_count, seed=42)
        data_path = Path(tmp) / "demo.csv"
        save_bars_csv(bars, data_path)
        state_dir = Path(tmp) / "state"
        cfg = init_state(state_dir, data_path, initial_capital=10000.0)
        save_baseline(state_dir, compute_baseline(cfg, bars))
        return state_dir, cfg, bars

    def test_config_execution_defaults_and_force_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = self._setup(tmp)
            self.assertEqual(cfg["execution"]["broker"], "paper")
            self.assertEqual(
                cfg["execution"]["instruments"]["BTCUSDT"]["lot_size"], 0.0001
            )
            loaded = load_config(state_dir)
            self.assertEqual(loaded["execution"]["min_notional"], 10.0)
            paths = state_paths(state_dir)
            paths["execution"].write_text("{}")
            paths["broker"].write_text("{}")
            init_state(state_dir, cfg["data_path"], force=True)
            self.assertFalse(paths["execution"].exists())
            self.assertFalse(paths["broker"].exists())

    def test_cli_order_reconcile_cancel(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, _ = self._setup(tmp)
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
                        "cli-1",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            result = json.loads(out.getvalue())
            self.assertTrue(result["ok"])
            self.assertEqual(result["status"], "filled")

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["reconcile", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0)
            report = json.loads(out.getvalue())
            self.assertTrue(report["ok"], report)
            self.assertEqual(len(report["open_orders"]), 2)

            sl_cid = result["stop_loss"]["client_order_id"]
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    ["cancel", sl_cid, "--state", str(state_dir), "--json"]
                )
            self.assertEqual(rc, 0)
            canceled = json.loads(out.getvalue())
            self.assertEqual(canceled["status"], "canceled")

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["reconcile", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0)
            report = json.loads(out.getvalue())
            self.assertFalse(report["ok"])
            self.assertEqual(len(report["unprotected_positions"]), 1)

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["status", "--state", str(state_dir)])
            self.assertEqual(rc, 0)
            status = json.loads(out.getvalue())
            self.assertEqual(status["execution"]["broker"], "paper")
            self.assertEqual(len(status["execution"]["positions"]), 1)
            self.assertEqual(status["execution"]["open_orders"], 1)
            self.assertTrue(status["execution"]["last_reconcile_at"])

    def test_serve_reconciles_on_startup_and_each_cycle(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, _ = self._setup(tmp, bars_count=600)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["serve", "--state", str(state_dir), "--once"])
            self.assertEqual(rc, 0, out.getvalue())
            text = out.getvalue()
            self.assertIn("startup reconcile:", text)
            self.assertIn("reconcile:", text)
            state = load_execution_state(state_dir)
            self.assertIsNotNone(state["last_reconcile"])
            self.assertIn("positions", state["last_reconcile"])


if __name__ == "__main__":
    unittest.main()
