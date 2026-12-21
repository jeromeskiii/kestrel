from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.backtest import run_backtest  # noqa: E402
from kestrel.broker import InstrumentSpec, PaperBroker  # noqa: E402
from kestrel.config import init_state, save_config  # noqa: E402
from kestrel.data import Bar  # noqa: E402
from kestrel.execution import build_engine  # noqa: E402
from kestrel.live_state import LivePositionStateMachine  # noqa: E402
from kestrel.risk import (  # noqa: E402
    RiskLimitError,
    advance_protection_bars,
    apply_exit_protection,
    check_order_allowed,
    decay_protection_state,
    default_symbol_protection_state,
    load_risk_state,
    protection_block_reason,
    record_exit,
    resolve_risk_config,
    risk_status,
    symbol_protection_state,
)

PARAMS = {
    "fast_ma": 1,
    "slow_ma": 2,
    "min_momentum_pct": 0.0,
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.5,
    "position_size_pct": 0.5,
    "vol_target_pct": 0.0,
    "allow_short": False,
}
COSTS = {"fee_bps": 25.0, "slippage_bps": 10.0, "min_edge_cost_multiple": 0.0}


def make_bars(rows, start=datetime(2024, 1, 1)):
    return [
        Bar(start + timedelta(days=i), o, h, low, c, 1.0)
        for i, (o, h, low, c) in enumerate(rows)
    ]


# Bar 3 stops out the long but closes higher, so the trend is still up.
STOP_THEN_TREND_ROWS = [
    (100, 100.5, 99.5, 100),
    (100, 101.5, 99.5, 101),
    (101, 102.5, 100.5, 101.5),
    (101.5, 103, 94, 102.5),
    (102.5, 103.5, 102, 103),
    (103, 104, 102.5, 103.5),
    (103.5, 104.5, 103, 104),
    (104, 105, 103.5, 104.5),
    (104.5, 105.5, 104, 105),
    (105, 106, 104.5, 105.5),
    (105.5, 106.5, 105, 106),
]

# Bar 4 re-enters and stops out again on its own entry bar, closing higher.
TWO_LOSS_ROWS = [
    (100, 100.5, 99.5, 100),
    (100, 101.5, 99.5, 101),
    (101, 102.5, 100.5, 101.5),
    (101.5, 103, 94, 102.5),
    (103, 104, 95, 104),
    (104, 105, 103.5, 104.5),
    (104.5, 105.5, 104, 105),
    (105, 106, 104.5, 105.5),
    (105.5, 106.5, 105, 106),
    (106, 107, 105.5, 106.5),
    (106.5, 107.5, 106, 107),
]


def setup_state(tmp: str, *, risk_overrides=None, params=None, costs=None):
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, Path(tmp) / "bars.csv", initial_capital=10000.0)
    cfg["params"].update(params or PARAMS)
    cfg["costs"] = dict(costs or COSTS)
    cfg["risk"].update(risk_overrides or {})
    cfg["risk"].setdefault("max_orders_per_day", 100)
    save_config(state_dir, cfg)
    return state_dir, cfg


class ProtectionRuleTests(unittest.TestCase):
    def test_defaults_are_off(self):
        resolved = resolve_risk_config({})
        self.assertEqual(resolved["cooldown_bars"], 0)
        self.assertEqual(resolved["max_consecutive_losses"], 0)
        sym = default_symbol_protection_state()
        apply_exit_protection(
            sym, reason="stop_loss", pnl=-10.0, cooldown_bars=0, max_consecutive_losses=0
        )
        self.assertEqual(sym["cooldown_remaining"], 0)
        self.assertEqual(sym["lock_remaining"], 0)
        self.assertIsNone(protection_block_reason(sym))

    def test_stop_loss_and_losing_exit_start_cooldown(self):
        sym = default_symbol_protection_state()
        apply_exit_protection(
            sym, reason="signal", pnl=-5.0, cooldown_bars=3, max_consecutive_losses=0
        )
        self.assertEqual(sym["cooldown_remaining"], 3)
        self.assertEqual(sym["consecutive_losses"], 1)
        self.assertIn("cooldown", protection_block_reason(sym))

        # A profitable take-profit does not start a cooldown or block entries.
        win = default_symbol_protection_state()
        apply_exit_protection(
            win, reason="take_profit", pnl=12.0, cooldown_bars=3, max_consecutive_losses=0
        )
        self.assertEqual(win["cooldown_remaining"], 0)
        self.assertEqual(win["consecutive_losses"], 0)
        self.assertIsNone(protection_block_reason(win))

    def test_cooldown_decays_bar_by_bar(self):
        sym = default_symbol_protection_state()
        apply_exit_protection(
            sym, reason="stop_loss", pnl=-5.0, cooldown_bars=2, max_consecutive_losses=0
        )
        decay_protection_state(sym, 1)
        self.assertEqual(sym["cooldown_remaining"], 1)
        self.assertIsNotNone(protection_block_reason(sym))
        decay_protection_state(sym, 1)
        self.assertEqual(sym["cooldown_remaining"], 0)
        self.assertIsNone(protection_block_reason(sym))
        # Extra bars never push counters negative.
        decay_protection_state(sym, 5)
        self.assertEqual(sym["cooldown_remaining"], 0)

    def test_loss_streak_locks_at_cap_and_resets(self):
        sym = default_symbol_protection_state()
        apply_exit_protection(
            sym, reason="stop_loss", pnl=-1.0, cooldown_bars=0, max_consecutive_losses=2
        )
        self.assertEqual(sym["consecutive_losses"], 1)
        self.assertEqual(sym["lock_remaining"], 0)
        self.assertIsNone(protection_block_reason(sym))

        # A win breaks the streak before the cap is reached.
        apply_exit_protection(
            sym, reason="take_profit", pnl=1.0, cooldown_bars=0, max_consecutive_losses=2
        )
        self.assertEqual(sym["consecutive_losses"], 0)

        apply_exit_protection(
            sym, reason="stop_loss", pnl=-1.0, cooldown_bars=0, max_consecutive_losses=2
        )
        apply_exit_protection(
            sym, reason="stop_loss", pnl=-1.0, cooldown_bars=0, max_consecutive_losses=2
        )
        self.assertEqual(sym["lock_remaining"], 1)
        self.assertEqual(sym["consecutive_losses"], 0)
        self.assertIn("loss lock", protection_block_reason(sym))
        decay_protection_state(sym, 1)
        self.assertIsNone(protection_block_reason(sym))


class RiskStatePersistenceTests(unittest.TestCase):
    def test_cooldown_persists_and_blocks_new_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, risk_overrides={"cooldown_bars": 2})
            record_exit(
                state_dir,
                "BTCUSDT",
                reason="stop_loss",
                pnl=-50.0,
                cfg=cfg,
            )
            persisted = load_risk_state(state_dir)["symbols"]["BTCUSDT"]
            self.assertEqual(persisted["cooldown_remaining"], 2)
            self.assertEqual(persisted["last_exit_reason"], "stop_loss")
            self.assertIn("BTCUSDT", risk_status(state_dir, cfg)["protections"])

            with self.assertRaises(RiskLimitError) as ctx:
                check_order_allowed(
                    state_dir, cfg, symbol="BTCUSDT", side="buy", quantity=0.1, price=100.0
                )
            self.assertIn("cooldown", str(ctx.exception))

            # Reduce-only exits stay allowed while the entry gate is closed.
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

            advance_protection_bars(state_dir, 1)
            self.assertEqual(symbol_protection_state(state_dir, "BTCUSDT")["cooldown_remaining"], 1)
            with self.assertRaises(RiskLimitError):
                check_order_allowed(
                    state_dir, cfg, symbol="BTCUSDT", side="buy", quantity=0.1, price=100.0
                )

            advance_protection_bars(state_dir, 1)
            check = check_order_allowed(
                state_dir, cfg, symbol="BTCUSDT", side="buy", quantity=0.1, price=100.0
            )
            self.assertTrue(check["allowed"])

    def test_loss_lock_blocks_until_rest_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(
                tmp, risk_overrides={"max_consecutive_losses": 2}
            )
            record_exit(state_dir, "ETHUSDT", reason="stop_loss", pnl=-10.0, cfg=cfg)
            check_order_allowed(
                state_dir, cfg, symbol="ETHUSDT", side="buy", quantity=0.1, price=100.0
            )
            record_exit(state_dir, "ETHUSDT", reason="stop_loss", pnl=-10.0, cfg=cfg)
            sym = symbol_protection_state(state_dir, "ETHUSDT")
            self.assertEqual(sym["lock_remaining"], 1)
            self.assertEqual(sym["consecutive_losses"], 0)
            with self.assertRaises(RiskLimitError) as ctx:
                check_order_allowed(
                    state_dir, cfg, symbol="ETHUSDT", side="buy", quantity=0.1, price=100.0
                )
            self.assertIn("loss lock", str(ctx.exception))
            advance_protection_bars(state_dir, 1)
            check_order_allowed(
                state_dir, cfg, symbol="ETHUSDT", side="buy", quantity=0.1, price=100.0
            )

    def test_disabled_config_never_writes_protections(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp)
            record_exit(state_dir, "BTCUSDT", reason="stop_loss", pnl=-10.0, cfg=cfg)
            sym = symbol_protection_state(state_dir, "BTCUSDT")
            self.assertEqual(sym["cooldown_remaining"], 0)
            self.assertEqual(sym["lock_remaining"], 0)
            check_order_allowed(
                state_dir, cfg, symbol="BTCUSDT", side="buy", quantity=0.1, price=100.0
            )


class BacktestProtectionTests(unittest.TestCase):
    def test_cooldown_blocks_reentry_and_expires(self):
        bars = make_bars(STOP_THEN_TREND_ROWS)
        base = run_backtest(bars, PARAMS, COSTS, initial_capital=10000.0)
        self.assertEqual(
            [(t.entry_idx, t.exit_idx) for t in base.trades], [(2, 3), (4, 10)]
        )
        self.assertEqual(base.trades[0].exit_reason, "stop_loss")

        for cooldown, expected_entry in ((2, 6), (4, 8)):
            res = run_backtest(
                bars, PARAMS, COSTS, initial_capital=10000.0,
                risk={"cooldown_bars": cooldown},
            )
            self.assertEqual(res.trades[0].exit_reason, "stop_loss")
            self.assertEqual(res.trades[1].entry_idx, expected_entry)
            self.assertEqual(res.trades[1].exit_reason, "end_of_window")
            # Cooldown only delays the entry; it never changes the first trade.
            self.assertEqual(res.trades[0].entry_idx, base.trades[0].entry_idx)
            self.assertEqual(res.trades[0].exit_idx, base.trades[0].exit_idx)

    def test_max_consecutive_losses_locks_after_streak(self):
        bars = make_bars(TWO_LOSS_ROWS)
        base = run_backtest(bars, PARAMS, COSTS, initial_capital=10000.0)
        self.assertEqual(
            [t.entry_idx for t in base.trades], [2, 4, 5]
        )
        self.assertEqual(
            [t.exit_reason for t in base.trades[:2]], ["stop_loss", "stop_loss"]
        )

        res = run_backtest(
            bars, PARAMS, COSTS, initial_capital=10000.0,
            risk={"max_consecutive_losses": 2},
        )
        self.assertEqual([t.entry_idx for t in res.trades], [2, 4, 6])
        self.assertEqual(
            [t.exit_reason for t in res.trades[:2]], ["stop_loss", "stop_loss"]
        )

    def test_zero_risk_config_matches_legacy_backtest(self):
        bars = make_bars(TWO_LOSS_ROWS)
        legacy = run_backtest(bars, PARAMS, COSTS, initial_capital=10000.0)
        explicit_off = run_backtest(
            bars, PARAMS, COSTS, initial_capital=10000.0,
            risk={"cooldown_bars": 0, "max_consecutive_losses": 0},
        )
        self.assertEqual(
            [(t.entry_idx, t.exit_idx, t.pnl) for t in legacy.trades],
            [(t.entry_idx, t.exit_idx, t.pnl) for t in explicit_off.trades],
        )


class LiveMachineProtectionTests(unittest.TestCase):
    def test_live_blocks_reentry_during_cooldown(self):
        bars = make_bars(STOP_THEN_TREND_ROWS)
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, risk_overrides={"cooldown_bars": 2})
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars, now=datetime(2024, 2, 1), bootstrap="all")
            self.assertEqual(res["actions"].count("risk_blocked"), 2)
            self.assertEqual(res["actions"][-1], "open_long")
            self.assertIsNotNone(res["state"]["position"])
            self.assertEqual(res["trades"][0]["exit_reason"], "stop_loss")

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp)
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars, now=datetime(2024, 2, 1), bootstrap="all")
            self.assertNotIn("risk_blocked", res["actions"])
            self.assertEqual(load_risk_state(state_dir)["symbols"], {})

    def test_cooldown_survives_restart_and_blocks_next_bar(self):
        bars = make_bars(STOP_THEN_TREND_ROWS[:4])  # stop fires on bar 3
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, risk_overrides={"cooldown_bars": 2})
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(bars, now=datetime(2024, 2, 1), bootstrap="all")
            self.assertIn("stop_loss", res["actions"])
            self.assertIsNone(res["state"]["position"])
            self.assertEqual(
                symbol_protection_state(state_dir, "BTCUSDT")["cooldown_remaining"], 2
            )

            # "Restart": a new machine reads state/risk.json and stays blocked.
            restarted = LivePositionStateMachine(state_dir, cfg)
            next_bar = make_bars(STOP_THEN_TREND_ROWS[:5])
            res2 = restarted.advance(
                next_bar, now=datetime(2024, 2, 1), bootstrap="all"
            )
            self.assertEqual(res2["processed_bars"], 1)
            self.assertIn("risk_blocked", res2["actions"])
            self.assertIsNone(res2["state"]["position"])
            self.assertEqual(
                symbol_protection_state(state_dir, "BTCUSDT")["cooldown_remaining"], 1
            )

            res3 = restarted.advance(
                make_bars(STOP_THEN_TREND_ROWS[:6]),
                now=datetime(2024, 2, 1),
                bootstrap="all",
            )
            self.assertIn("open_long", res3["actions"])
            self.assertIsNotNone(res3["state"]["position"])

    def test_live_and_backtest_cooldown_delay_agree(self):
        bars = make_bars(STOP_THEN_TREND_ROWS)
        base_bt = run_backtest(bars, PARAMS, COSTS, initial_capital=10000.0)
        base_entry = base_bt.trades[1].entry_idx
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp)
            base_live = LivePositionStateMachine(state_dir, cfg).advance(
                bars, now=datetime(2024, 2, 1), bootstrap="all"
            )
        self.assertEqual(base_live["actions"].count("risk_blocked"), 0)

        for cooldown in (1, 2, 3):
            bt = run_backtest(
                bars, PARAMS, COSTS, initial_capital=10000.0,
                risk={"cooldown_bars": cooldown},
            )
            self.assertEqual(bt.trades[1].entry_idx - base_entry, cooldown)

            with tempfile.TemporaryDirectory() as tmp:
                state_dir, cfg = setup_state(
                    tmp, risk_overrides={"cooldown_bars": cooldown}
                )
                live = LivePositionStateMachine(state_dir, cfg).advance(
                    bars, now=datetime(2024, 2, 1), bootstrap="all"
                )
            self.assertEqual(live["actions"].count("risk_blocked"), cooldown)
            self.assertEqual(live["trades"][0]["exit_reason"], "stop_loss")
            self.assertIsNotNone(live["state"]["position"])

    def test_broker_stop_exit_records_cooldown(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = setup_state(tmp, risk_overrides={"cooldown_bars": 3})
            cfg["params"].update({"allow_short": False})
            cfg["costs"] = {
                "fee_bps": 0.0,
                "slippage_bps": 0.0,
                "min_edge_cost_multiple": 0.0,
            }
            cfg["execution"].update(
                {
                    "broker": "hyperliquid",
                    "venue": "hyperliquid",
                    "market_type": "futures",
                    "symbol": "BTC",
                    "quote_currency": "USDC",
                    "instruments": {
                        "BTC": {"tick_size": 0.1, "lot_size": 0.00001, "min_notional": 10.0}
                    },
                }
            )
            cfg["data"].update({"symbol": "BTC", "source": "hyperliquid"})
            cfg["risk"]["max_position_notional"] = 5000.0
            save_config(state_dir, cfg)
            spec = InstrumentSpec("BTC", 0.1, 0.00001, 10.0)
            paper = PaperBroker(
                {"BTC": spec},
                initial_balances={"USDC": 10000.0},
                quote_currency="USDC",
                market_type="futures",
            )
            paper.set_market_price("BTC", 101.0)
            engine = build_engine(state_dir, cfg, adapter=paper)
            machine = LivePositionStateMachine(state_dir, cfg, engine=engine)

            bars = make_bars(
                [
                    (100, 100.5, 99.5, 100),
                    (100, 100.5, 99.5, 100),
                    (101, 101.5, 100.5, 101),
                ]
            )
            res = machine.advance(
                bars, now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            self.assertIn("open_long", res["actions"])

            # Exchange-side stop fills intraday; the next sync journals it.
            paper.set_market_price("BTC", 90.0)
            stop_bar = Bar(datetime(2024, 1, 4), 101, 101, 90, 90, 1000.0)
            res2 = machine.advance(
                bars + [stop_bar], now=datetime(2026, 1, 11, 12, 0), bootstrap="all"
            )
            self.assertIn("stop_loss", res2["actions"])
            self.assertIsNone(machine.state["position"])
            self.assertEqual(
                symbol_protection_state(state_dir, "BTC")["cooldown_remaining"], 3
            )

            # Rising bars cannot re-enter until the cooldown decays.
            paper.set_market_price("BTC", 93.0)
            rising = make_bars(
                [
                    (100, 100.5, 99.5, 100),
                    (100, 100.5, 99.5, 100),
                    (101, 101.5, 100.5, 101),
                    (101, 101, 90, 90),
                    (90, 93.5, 89.5, 93),
                ]
            )
            res3 = machine.advance(
                rising, now=datetime(2026, 1, 12, 12, 0), bootstrap="all"
            )
            self.assertIn("risk_blocked", res3["actions"])
            self.assertIsNone(machine.state["position"])
            self.assertEqual(
                symbol_protection_state(state_dir, "BTC")["cooldown_remaining"], 2
            )


if __name__ == "__main__":
    unittest.main()
