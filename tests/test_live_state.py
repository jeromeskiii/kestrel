from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.broker import InstrumentSpec  # noqa: E402
from kestrel.config import init_state, load_config, save_config, state_paths  # noqa: E402
from kestrel.data import Bar, generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.execution import make_client_order_id  # noqa: E402
from kestrel.ledger import load_ledger  # noqa: E402
from kestrel.live_state import (  # noqa: E402
    LivePositionStateMachine,
    LiveStateError,
    live_state_summary,
    load_live_state,
)

BASE_PARAMS = {
    "fast_ma": 2,
    "slow_ma": 3,
    "min_momentum_pct": 0.0,
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.10,
    "position_size_pct": 0.5,
    "vol_target_pct": 0.0,
    "allow_short": False,
}

ZERO_COSTS = {"fee_bps": 0.0, "slippage_bps": 0.0}


def bar(day: int, close: float, *, open_=None, high=None, low=None) -> Bar:
    ts = datetime(2026, 1, 1) + timedelta(days=day)
    o = close if open_ is None else open_
    h = max(o, close) + 0.5 if high is None else high
    low_v = min(o, close) - 0.5 if low is None else low
    return Bar(ts, o, h, low_v, close, 1000.0)


def entry_bars() -> list[Bar]:
    return [
        bar(0, 100.0),
        bar(1, 100.0),
        bar(2, 101.0),
    ]


def setup(tmp: str, *, params=None, costs=None, capital: float = 10000.0):
    data_path = Path(tmp) / "bars.csv"
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, data_path, initial_capital=capital)
    cfg["params"] = {**BASE_PARAMS, **(params or {})}
    cfg["costs"] = {**ZERO_COSTS, **(costs or {})}
    return state_dir, cfg


def fresh_daily_bars(count: int = 400) -> list[Bar]:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    last_open = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    start = last_open - timedelta(days=count - 1)
    base = generate_synthetic(count, seed=42)
    return [
        Bar(start + timedelta(days=i), b.open, b.high, b.low, b.close, b.volume)
        for i, b in enumerate(base)
    ]


class EntryAndPersistenceTests(unittest.TestCase):
    def test_entry_tracks_position_orders_and_equity_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(tmp)
            bars = entry_bars()
            now = datetime(2026, 1, 10, 12, 0)
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars, now=now, bootstrap="all")

            self.assertEqual(res["processed_bars"], 3)
            self.assertEqual(res["new_trades"], 0)
            self.assertEqual(res["actions"], ["open_long"])
            state = res["state"]
            pos = state["position"]
            self.assertIsNotNone(pos)
            self.assertEqual(pos["side"], "long")
            self.assertEqual(pos["entry_price"], 101.0)
            self.assertEqual(pos["entry_time"], "2026-01-03 00:00:00")
            self.assertEqual(state["entry_price"], 101.0)
            spec = InstrumentSpec("BTCUSDT", 0.01, 0.0001, 10.0)
            expected_units = spec.round_quantity(5000.0 / 101.0)
            self.assertAlmostEqual(pos["units"], expected_units, places=8)
            self.assertAlmostEqual(state["cash"], 10000.0, places=6)
            self.assertAlmostEqual(state["equity"], 10000.0, places=6)
            self.assertEqual(state["mark_price"], 101.0)
            self.assertEqual(state["last_processed_bar_ts"], "2026-01-03 00:00:00")
            self.assertEqual(state["bars_processed"], 3)
            self.assertEqual(state["closed_trades"], 0)

            orders = {o["purpose"]: o for o in state["open_orders"]}
            self.assertEqual(set(orders), {"stop_loss", "take_profit"})
            sl, tp = orders["stop_loss"], orders["take_profit"]
            self.assertEqual(sl["side"], "sell")
            self.assertTrue(sl["reduce_only"])
            self.assertEqual(sl["price"], 95.95)
            self.assertEqual(tp["price"], 111.10)
            self.assertEqual(sl["status"], "open")
            self.assertEqual(tp["status"], "open")
            self.assertAlmostEqual(sl["quantity"], pos["units"], places=8)
            intent = f"live:BTCUSDT:{pos['entry_time']}:long"
            self.assertEqual(
                sl["client_order_id"], make_client_order_id(intent, "stop_loss")
            )
            self.assertEqual(
                tp["client_order_id"], make_client_order_id(intent, "take_profit")
            )
            # tick/lot constraints on resting orders
            for order in (sl, tp):
                self.assertAlmostEqual(
                    round(order["price"] / 0.01) * 0.01, order["price"], places=8
                )
                self.assertAlmostEqual(
                    round(order["quantity"] / 0.0001) * 0.0001,
                    order["quantity"],
                    places=8,
                )

            self.assertTrue(state_paths(state_dir)["live_state"].exists())

            # Restart: state is reloaded, and re-running the same closed bars is a no-op.
            restarted = LivePositionStateMachine(state_dir, cfg)
            res2 = restarted.advance(bars, now=now, bootstrap="all")
            self.assertEqual(res2["processed_bars"], 0)
            self.assertEqual(res2["actions"], [])
            state2 = res2["state"]
            self.assertEqual(state2["position"], pos)
            self.assertEqual(state2["open_orders"], state["open_orders"])
            self.assertAlmostEqual(state2["equity"], state["equity"], places=8)
            self.assertEqual(state2["entry_price"], 101.0)

    def test_equity_marks_to_market_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(tmp)
            bars = entry_bars()
            now = datetime(2026, 1, 10, 12, 0)
            machine = LivePositionStateMachine(state_dir, cfg)
            first = machine.advance(bars, now=now, bootstrap="all")
            units = first["state"]["position"]["units"]

            bars2 = bars + [bar(3, 105.0, open_=104.0, high=105.5, low=103.5)]
            restarted = LivePositionStateMachine(state_dir, cfg)
            res = restarted.advance(bars2, now=now)
            self.assertEqual(res["processed_bars"], 1)
            self.assertEqual(res["actions"], [])
            state = res["state"]
            self.assertEqual(state["mark_price"], 105.0)
            expected_equity = 10000.0 + (105.0 - 101.0) * units
            self.assertAlmostEqual(state["equity"], expected_equity, places=4)
            self.assertAlmostEqual(
                state["unrealized_pnl"], (105.0 - 101.0) * units, places=4
            )
            self.assertEqual(state["position"]["entry_price"], 101.0)
            self.assertEqual(len(state["open_orders"]), 2)
            self.assertEqual(state["bars_processed"], 4)

            # Equity survives another restart and cadence still holds.
            restarted2 = LivePositionStateMachine(state_dir, cfg)
            res_again = restarted2.advance(bars2, now=now)
            self.assertEqual(res_again["processed_bars"], 0)
            self.assertAlmostEqual(
                restarted2.state["equity"], expected_equity, places=4
            )

    def test_costs_and_slippage_are_reflected_in_equity(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(
                tmp, costs={"fee_bps": 10.0, "slippage_bps": 5.0}
            )
            bars = entry_bars()
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(
                bars, now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            state = res["state"]
            pos = state["position"]
            self.assertEqual(pos["entry_price"], 101.0 * 1.0005)
            self.assertGreater(state["fees_paid"], 0.0)
            self.assertLess(state["cash"], 10000.0)
            expected_equity = state["cash"] + (101.0 - pos["entry_price"]) * pos["units"]
            self.assertAlmostEqual(state["equity"], expected_equity, places=4)


class ProtectiveOrderTests(unittest.TestCase):
    def _enter(self, tmp: str, params=None):
        state_dir, cfg = setup(tmp, params=params or {"allow_short": False})
        bars = entry_bars()
        now = datetime(2026, 1, 10, 12, 0)
        machine = LivePositionStateMachine(state_dir, cfg)
        res = machine.advance(bars, now=now, bootstrap="all")
        self.assertIsNotNone(res["state"]["position"])
        return state_dir, cfg, bars, now

    def test_stop_loss_gap_exits_closes_orders_and_records_trade(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, now = self._enter(tmp)
            bars2 = bars + [bar(3, 92.0, open_=90.0, high=92.0, low=89.0)]
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars2, now=now)
            self.assertEqual(res["processed_bars"], 1)
            self.assertEqual(res["new_trades"], 1)
            self.assertEqual(res["actions"], ["stop_loss"])
            state = res["state"]
            self.assertIsNone(state["position"])
            self.assertIsNone(state["entry_price"])
            self.assertEqual(state["open_orders"], [])
            self.assertEqual(state["closed_trades"], 1)
            self.assertEqual(len(state["closed_orders"]), 2)
            statuses = {o["purpose"]: o["status"] for o in state["closed_orders"]}
            self.assertEqual(statuses, {"stop_loss": "filled", "take_profit": "canceled"})
            self.assertEqual(state["last_action"], "stop_loss")

            trades = load_ledger(state_dir)
            self.assertEqual(len(trades), 1)
            trade = trades[0]
            self.assertEqual(trade["exit_reason"], "stop_loss")
            self.assertEqual(trade["side"], "long")
            self.assertAlmostEqual(trade["exit_price"], 90.0, places=6)  # adverse gap open
            self.assertLess(trade["pnl"], 0.0)
            self.assertAlmostEqual(state["equity"], state["cash"], places=6)

            # Exit state survives a restart without duplicating the trade.
            restarted = LivePositionStateMachine(state_dir, cfg)
            again = restarted.advance(bars2, now=now)
            self.assertEqual(again["processed_bars"], 0)
            self.assertEqual(len(load_ledger(state_dir)), 1)
            self.assertIsNone(restarted.state["position"])
            self.assertEqual(restarted.state["open_orders"], [])

    def test_take_profit_exits_and_cancels_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, now = self._enter(tmp)
            bars2 = bars + [bar(3, 99.0, open_=100.0, high=115.0, low=98.0)]
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars2, now=now)
            self.assertEqual(res["new_trades"], 1)
            self.assertEqual(res["actions"], ["take_profit"])
            state = res["state"]
            self.assertIsNone(state["position"])
            self.assertEqual(state["open_orders"], [])
            statuses = {o["purpose"]: o["status"] for o in state["closed_orders"]}
            self.assertEqual(statuses, {"stop_loss": "canceled", "take_profit": "filled"})
            trades = load_ledger(state_dir)
            self.assertEqual(trades[0]["exit_reason"], "take_profit")
            self.assertAlmostEqual(trades[0]["exit_price"], 111.10, places=6)
            self.assertGreater(trades[0]["pnl"], 0.0)

    def test_take_profit_gap_fills_at_favorable_gap_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, bars, now = self._enter(tmp)
            # TP is 111.10 (entry 101, +10%); the bar opens at 115, above TP.
            # Close at 99 so the post-exit signal is flat (no immediate re-entry).
            bars2 = bars + [bar(3, 99.0, open_=115.0, high=116.0, low=98.0)]
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars2, now=now)
            self.assertEqual(res["actions"], ["take_profit"])
            trades = load_ledger(state_dir)
            self.assertEqual(trades[0]["exit_reason"], "take_profit")
            self.assertAlmostEqual(trades[0]["exit_price"], 115.0, places=6)

    def test_signal_flip_closes_and_opens_short_with_buy_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(tmp, params={"allow_short": True})
            cfg["execution"]["market_type"] = "futures"
            cfg["execution"]["funding_bps_per_day"] = 0.0
            bars = entry_bars()
            now = datetime(2026, 1, 10, 12, 0)
            machine = LivePositionStateMachine(state_dir, cfg)
            machine.advance(bars, now=now, bootstrap="all")
            bars2 = bars + [bar(3, 99.0, open_=99.0, high=100.0, low=98.0)]
            res = machine.advance(bars2, now=now)
            self.assertEqual(res["new_trades"], 1)
            self.assertEqual(res["actions"], ["close", "open_short"])
            state = res["state"]
            pos = state["position"]
            self.assertIsNotNone(pos)
            self.assertEqual(pos["side"], "short")
            self.assertEqual(pos["entry_price"], 99.0)
            self.assertEqual(state["entry_price"], 99.0)
            orders = {o["purpose"]: o for o in state["open_orders"]}
            self.assertEqual(set(orders), {"stop_loss", "take_profit"})
            self.assertEqual(orders["stop_loss"]["side"], "buy")
            self.assertEqual(orders["stop_loss"]["price"], 103.95)
            self.assertEqual(orders["take_profit"]["side"], "buy")
            self.assertEqual(orders["take_profit"]["price"], 89.10)
            trades = load_ledger(state_dir)
            self.assertEqual(trades[0]["exit_reason"], "signal")
            self.assertEqual(trades[0]["side"], "long")


class CadenceTests(unittest.TestCase):
    def test_only_closed_bars_are_processed_once_per_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(tmp)
            bars = entry_bars()
            machine = LivePositionStateMachine(state_dir, cfg)

            # Bar 3 opens Jan 3 and closes Jan 4 00:00; at Jan 3 12:00 it is still open.
            before_close = datetime(2026, 1, 3, 12, 0)
            res1 = machine.advance(bars, now=before_close, bootstrap="all")
            self.assertEqual(res1["processed_bars"], 2)
            self.assertIsNone(res1["state"]["position"])
            self.assertEqual(
                res1["state"]["last_processed_bar_ts"], "2026-01-02 00:00:00"
            )
            # Same daily close, repeated cycle: no new closed bar -> no action.
            res2 = machine.advance(bars, now=before_close, bootstrap="all")
            self.assertEqual(res2["processed_bars"], 0)
            self.assertEqual(res2["actions"], [])

            after_close = datetime(2026, 1, 4, 1, 0)
            res3 = machine.advance(bars, now=after_close, bootstrap="all")
            self.assertEqual(res3["processed_bars"], 1)
            self.assertEqual(res3["actions"], ["open_long"])
            self.assertIsNotNone(res3["state"]["position"])
            self.assertEqual(
                res3["state"]["last_processed_bar_ts"], "2026-01-03 00:00:00"
            )

            # Additional serve cycles after the daily close do nothing.
            for _ in range(3):
                again = machine.advance(bars, now=after_close, bootstrap="all")
                self.assertEqual(again["processed_bars"], 0)
                self.assertEqual(again["actions"], [])

            # A newly arrived unclosed daily bar is ignored until its close.
            bars_with_open = bars + [bar(3, 105.0)]
            still_same = machine.advance(
                bars_with_open, now=datetime(2026, 1, 4, 12, 0), bootstrap="all"
            )
            self.assertEqual(still_same["processed_bars"], 0)
            self.assertEqual(
                still_same["state"]["last_processed_bar_ts"], "2026-01-03 00:00:00"
            )
            next_close = machine.advance(
                bars_with_open, now=datetime(2026, 1, 5, 1, 0), bootstrap="all"
            )
            self.assertEqual(next_close["processed_bars"], 1)
            self.assertEqual(
                next_close["state"]["last_processed_bar_ts"], "2026-01-04 00:00:00"
            )

    def test_bootstrap_latest_acts_on_latest_closed_bar_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(tmp)
            bars = entry_bars()
            now = datetime(2026, 1, 10, 12, 0)
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars, now=now, bootstrap="latest")
            self.assertEqual(res["processed_bars"], 1)
            self.assertEqual(res["state"]["last_processed_bar_ts"], "2026-01-03 00:00:00")
            self.assertEqual(res["actions"], ["open_long"])
            self.assertIsNotNone(res["state"]["position"])

            # History used for warm-up signals, but only one action per close.
            again = machine.advance(bars, now=now, bootstrap="latest")
            self.assertEqual(again["processed_bars"], 0)


class CliLiveStateTests(unittest.TestCase):
    def _state(self, tmp: str, bars=None):
        bars = bars or fresh_daily_bars(400)
        csv_path = Path(tmp) / "bars.csv"
        save_bars_csv(bars, csv_path)
        state_dir = Path(tmp) / "state"
        init_state(state_dir, csv_path)
        cfg = load_config(state_dir)
        cfg["execution"]["market_type"] = "futures"
        cfg["execution"]["funding_bps_per_day"] = 0.0
        cfg["params"]["allow_short"] = True
        save_config(state_dir, cfg)
        return state_dir, csv_path, bars

    def test_live_and_position_commands_persist_state(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, _ = self._state(tmp, fresh_daily_bars(400))
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["live", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0, out.getvalue())
            first = json.loads(out.getvalue())
            self.assertEqual(first["processed_bars"], 1)
            self.assertIsNotNone(first["position"])
            self.assertIn("entry_price", first)
            self.assertEqual(len(first["open_orders"]), 2)
            self.assertIsNotNone(first["equity"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["live", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0)
            second = json.loads(out.getvalue())
            self.assertEqual(second["processed_bars"], 0)
            self.assertEqual(second["position"], first["position"])
            self.assertEqual(second["open_orders"], first["open_orders"])
            self.assertEqual(second["equity"], first["equity"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["position", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0)
            state = json.loads(out.getvalue())
            self.assertEqual(state["position"], first["position"])
            self.assertEqual(state["open_orders"], first["open_orders"])
            self.assertEqual(state["equity"], first["equity"])
            self.assertEqual(state["entry_price"], first["entry_price"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["status", "--state", str(state_dir)])
            self.assertEqual(rc, 0)
            status = json.loads(out.getvalue())
            self.assertEqual(status["live"]["position"], first["position"])
            self.assertEqual(status["live"]["equity"], first["equity"])
            self.assertEqual(
                len(status["live"]["open_orders"]), len(first["open_orders"])
            )

    def test_serve_cycle_acts_once_per_daily_close(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, bars = self._state(tmp, fresh_daily_bars(600))
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["serve", "--state", str(state_dir), "--once"])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("live: processed_bars=1", out.getvalue())
            state1 = load_live_state(state_dir)
            self.assertIsNotNone(state1)
            self.assertEqual(
                state1["last_processed_bar_ts"], bars[-1].ts.strftime("%Y-%m-%d %H:%M:%S")
            )
            self.assertIsNotNone(state1["position"])
            self.assertEqual(len(state1["open_orders"]), 2)

            # Second serve cycle on the same daily data must not re-act.
            out2 = io.StringIO()
            with redirect_stdout(out2):
                rc2 = cli_main(["serve", "--state", str(state_dir), "--once"])
            self.assertEqual(rc2, 0, out2.getvalue())
            self.assertIn("live: processed_bars=0", out2.getvalue())
            state2 = load_live_state(state_dir)
            self.assertEqual(state2["position"], state1["position"])
            self.assertEqual(state2["open_orders"], state1["open_orders"])
            self.assertEqual(state2["equity"], state1["equity"])
            self.assertEqual(
                state2["last_processed_bar_ts"], state1["last_processed_bar_ts"]
            )

    def test_state_file_errors_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _ = setup(tmp)
            self.assertIsNone(load_live_state(state_dir))
            self.assertIsNone(live_state_summary(state_dir))
            p = state_paths(state_dir)["live_state"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{not json")
            with self.assertRaises(LiveStateError):
                load_live_state(state_dir)

    def test_force_init_clears_live_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup(tmp)
            machine = LivePositionStateMachine(state_dir, cfg)
            machine.advance(
                entry_bars(), now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            self.assertTrue(state_paths(state_dir)["live_state"].exists())
            init_state(state_dir, cfg["data_path"], force=True)
            self.assertFalse(state_paths(state_dir)["live_state"].exists())


if __name__ == "__main__":
    unittest.main()
