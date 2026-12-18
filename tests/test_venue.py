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

from kestrel.account import account_summary, load_account  # noqa: E402
from kestrel.backtest import run_backtest  # noqa: E402
from kestrel.broker import InstrumentSpec, OrderRejectedError, OrderRequest, PaperBroker  # noqa: E402
from kestrel.config import (  # noqa: E402
    ConfigError,
    DEFAULT_COSTS,
    DEFAULT_EXECUTION,
    DEFAULT_PARAMS,
    init_state,
    load_config,
    save_config,
    state_paths,
)
from kestrel.data import Bar, generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.execution import ExecutionEngine, build_engine  # noqa: E402
from kestrel.live_state import LivePositionStateMachine  # noqa: E402
from kestrel.review import backtest_window, build_candidates, run_review  # noqa: E402
from kestrel.venue import (  # noqa: E402
    VENUE_FEE_SCHEDULES,
    apply_venue_config,
    funding_bps_per_day,
    funding_cost,
    market_type,
    short_allowed,
    validate_market_config,
)


def make_state(tmp: str, *, capital: float = 10000.0):
    state_dir = Path(tmp) / "state"
    init_state(state_dir, Path(tmp) / "bars.csv", initial_capital=capital)
    return state_dir, load_config(state_dir)


def daily_closes(start: float, step: float, count: int = 6):
    return [
        Bar(
            datetime(2026, 1, 1) + timedelta(days=i),
            start + step * i,
            start + step * i,
            start + step * i,
            start + step * i,
            1000,
        )
        for i in range(count)
    ]


class VenueDefaultsTests(unittest.TestCase):
    def test_defaults_are_long_only_spot_with_retail_fees(self):
        self.assertFalse(DEFAULT_PARAMS["allow_short"])
        self.assertEqual(DEFAULT_EXECUTION["market_type"], "spot")
        self.assertGreater(DEFAULT_COSTS["fee_bps"], 10.0)
        self.assertGreaterEqual(DEFAULT_COSTS["fee_bps"], 20.0)
        self.assertGreaterEqual(DEFAULT_COSTS["slippage_bps"], 10.0)
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            self.assertEqual(cfg["params"]["allow_short"], False)
            self.assertEqual(market_type(cfg), "spot")
            self.assertFalse(short_allowed(cfg))
            self.assertEqual(funding_bps_per_day(cfg), 0.0)
            self.assertEqual(validate_market_config(cfg), "spot")
            self.assertEqual(cfg["costs"]["fee_bps"], DEFAULT_COSTS["fee_bps"])

    def test_venue_schedules_and_apply(self):
        self.assertGreater(
            VENUE_FEE_SCHEDULES["coinbase_spot"]["fee_bps"],
            VENUE_FEE_SCHEDULES["binance_spot"]["fee_bps"],
        )
        self.assertEqual(VENUE_FEE_SCHEDULES["binance_usdm"]["market_type"], "futures")
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            apply_venue_config(cfg, "coinbase_spot")
            self.assertEqual(cfg["costs"]["fee_bps"], 60.0)
            self.assertEqual(cfg["costs"]["slippage_bps"], 10.0)
            self.assertEqual(cfg["execution"]["market_type"], "spot")
            self.assertEqual(cfg["execution"]["venue"], "coinbase_spot")
            self.assertEqual(funding_bps_per_day(cfg), 0.0)

            apply_venue_config(cfg, "binance_usdm")
            self.assertEqual(cfg["execution"]["market_type"], "futures")
            self.assertEqual(cfg["costs"]["fee_bps"], 5.0)
            self.assertEqual(cfg["costs"]["slippage_bps"], 5.0)
            self.assertEqual(funding_bps_per_day(cfg), 3.0)
            self.assertTrue(short_allowed(cfg))
            cfg["params"]["allow_short"] = True
            self.assertEqual(validate_market_config(cfg), "futures")
            with self.assertRaises(ConfigError):
                apply_venue_config(cfg, "does_not_exist")


class InstrumentMismatchTests(unittest.TestCase):
    def test_spot_rejects_allow_short_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            cfg["params"]["allow_short"] = True
            with self.assertRaises(ConfigError) as ctx:
                validate_market_config(cfg)
            self.assertIn("spot", str(ctx.exception))
            self.assertIn("allow_short", str(ctx.exception))
            with self.assertRaises(ConfigError):
                LivePositionStateMachine(state_dir, cfg)
            with self.assertRaises(ConfigError):
                build_engine(state_dir, cfg)
            bars = daily_closes(100, 1)
            with self.assertRaises(ConfigError):
                backtest_window(cfg, bars, "all")

    def test_invalid_market_type_fails_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cfg = make_state(tmp)
            cfg["execution"]["market_type"] = "options"
            with self.assertRaises(ConfigError):
                validate_market_config(cfg)

    def test_spot_broker_cannot_short_but_futures_can(self):
        spec = InstrumentSpec("BTCUSDT", 0.01, 0.0001, 10.0)
        spot = PaperBroker(
            {"BTCUSDT": spec},
            initial_balances={"USDT": 10000.0},
            fee_bps=0.0,
            slippage_bps=0.0,
            market_type="spot",
        )
        spot.set_market_price("BTCUSDT", 100.0)
        with self.assertRaises(OrderRejectedError) as ctx:
            spot.place_order(
                OrderRequest("short-1", "BTCUSDT", "sell", "market", 0.5)
            )
        self.assertIn("spot market cannot short", str(ctx.exception))
        self.assertEqual(spot.get_positions(), {})

        buy = spot.place_order(
            OrderRequest("long-1", "BTCUSDT", "buy", "market", 0.5)
        )
        self.assertEqual(buy.status, "filled")
        sell = spot.place_order(
            OrderRequest(
                "close-1", "BTCUSDT", "sell", "market", 0.5, reduce_only=True
            )
        )
        self.assertEqual(sell.status, "filled")
        self.assertEqual(spot.get_positions(), {})
        # Even without reduce_only, spot cannot sell more than the long position.
        with self.assertRaises(OrderRejectedError):
            spot.place_order(
                OrderRequest("short-again", "BTCUSDT", "sell", "market", 0.1)
            )

        futures = PaperBroker(
            {"BTCUSDT": spec},
            initial_balances={"USDT": 10000.0},
            fee_bps=0.0,
            slippage_bps=0.0,
            market_type="futures",
        )
        futures.set_market_price("BTCUSDT", 100.0)
        short = futures.place_order(
            OrderRequest("fut-short", "BTCUSDT", "sell", "market", 0.5)
        )
        self.assertEqual(short.status, "filled")
        self.assertAlmostEqual(
            futures.get_positions()["BTCUSDT"].quantity, -0.5, places=8
        )

    def test_cli_init_venue_flags_and_spot_sell_rejected(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(generate_synthetic(120, seed=42), csv_path)
            spot_state = Path(tmp) / "spot_state"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "init",
                        "--state",
                        str(spot_state),
                        "--data",
                        str(csv_path),
                        "--allow-short",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("spot is long-only", out.getvalue())
            self.assertFalse(state_paths(spot_state)["config"].exists())

            # Default init is spot long-only and uses conservative fees.
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "init",
                        "--state",
                        str(spot_state),
                        "--data",
                        str(csv_path),
                        "--venue",
                        "coinbase_spot",
                        "--source",
                        "synthetic",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            cfg = load_config(spot_state)
            self.assertEqual(cfg["execution"]["venue"], "coinbase_spot")
            self.assertEqual(cfg["execution"]["market_type"], "spot")
            self.assertFalse(cfg["params"]["allow_short"])
            self.assertEqual(cfg["costs"]["fee_bps"], 60.0)
            self.assertEqual(cfg["costs"]["slippage_bps"], 10.0)

            # Spot sell entry order is rejected with a clear reason.
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "order",
                        "sell",
                        "--state",
                        str(spot_state),
                        "--qty",
                        "0.5",
                        "--mark-price",
                        "100",
                        "--stop-loss",
                        "105",
                        "--take-profit",
                        "90",
                        "--intent-key",
                        "spot-short",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("spot market cannot short", out.getvalue())
            self.assertFalse(state_paths(spot_state)["fills"].exists())

            # Futures venue can enable shorting and carries funding config.
            fut_state = Path(tmp) / "fut_state"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "init",
                        "--state",
                        str(fut_state),
                        "--data",
                        str(csv_path),
                        "--venue",
                        "binance_usdm",
                        "--allow-short",
                        "--source",
                        "synthetic",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            fut_cfg = load_config(fut_state)
            self.assertEqual(fut_cfg["execution"]["market_type"], "futures")
            self.assertTrue(fut_cfg["params"]["allow_short"])
            self.assertEqual(fut_cfg["execution"]["funding_bps_per_day"], 3.0)
            self.assertEqual(fut_cfg["costs"]["fee_bps"], 5.0)

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["status", "--state", str(fut_state)])
            self.assertEqual(rc, 0)
            status = json.loads(out.getvalue())
            self.assertEqual(status["venue"]["market_type"], "futures")
            self.assertTrue(status["venue"]["allow_short"])
            self.assertEqual(status["venue"]["funding_bps_per_day"], 3.0)

    def test_spot_review_filters_short_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            candidates = build_candidates(cfg["params"], allow_short_allowed=False)
            self.assertFalse(
                any(
                    c["variable"] == "allow_short" and c["new"] is True
                    for c in candidates
                )
            )
            all_candidates = build_candidates(cfg["params"])
            self.assertTrue(
                any(
                    c["variable"] == "allow_short" and c["new"] is True
                    for c in all_candidates
                )
            )
            cfg["params"]["allow_short"] = True
            save_config(state_dir, cfg)
            with self.assertRaises(ConfigError):
                run_review(state_dir)


class FundingAndFeeTests(unittest.TestCase):
    def test_funding_cost_sign_and_spot_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            cfg["execution"]["market_type"] = "futures"
            cfg["execution"]["funding_bps_per_day"] = 100.0  # 1% per day
            self.assertAlmostEqual(funding_cost(cfg, 1000.0, "long", 1.0), 10.0)
            self.assertAlmostEqual(funding_cost(cfg, 1000.0, "short", 1.0), -10.0)
            self.assertAlmostEqual(funding_cost(cfg, 1000.0, 1, 0.5), 5.0)
            cfg["execution"]["market_type"] = "spot"
            self.assertEqual(funding_cost(cfg, 1000.0, "long", 1.0), 0.0)

    def test_backtest_accounts_for_long_and_short_funding(self):
        params = {
            **DEFAULT_PARAMS,
            "fast_ma": 1,
            "slow_ma": 2,
            "min_momentum_pct": 0.0,
            "stop_loss_pct": 0.9,
            "take_profit_pct": 10.0,
            "position_size_pct": 0.5,
            "vol_target_pct": 0.0,
            "allow_short": False,
        }
        costs = {"fee_bps": 0.0, "slippage_bps": 0.0}
        up = daily_closes(100, 1)
        base = run_backtest(up, params, costs)
        funded = run_backtest(up, params, costs, funding_bps_per_day=100.0)
        self.assertGreater(len(funded.trades), 0)
        trade = funded.trades[0]
        self.assertEqual(trade.side, "long")
        self.assertGreater(trade.funding, 0.0)
        self.assertAlmostEqual(
            base.final_equity - funded.final_equity, trade.funding, places=2
        )
        self.assertGreater(funded.metrics["total_funding"], 0.0)

        short_params = {**params, "allow_short": True}
        down = daily_closes(105, -1)
        short_base = run_backtest(down, short_params, costs)
        short_funded = run_backtest(
            down, short_params, costs, funding_bps_per_day=100.0
        )
        self.assertGreater(len(short_funded.trades), 0)
        short_trade = short_funded.trades[0]
        self.assertEqual(short_trade.side, "short")
        self.assertLess(short_trade.funding, 0.0)
        self.assertAlmostEqual(
            short_funded.final_equity - short_base.final_equity,
            -short_trade.funding,
            places=2,
        )

    def test_live_state_funding_updates_account_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            cfg["execution"]["market_type"] = "futures"
            cfg["execution"]["funding_bps_per_day"] = 100.0
            cfg["params"] = {
                **cfg["params"],
                "fast_ma": 2,
                "slow_ma": 3,
                "min_momentum_pct": 0.0,
                "stop_loss_pct": 0.9,
                "take_profit_pct": 10.0,
                "position_size_pct": 0.5,
                "vol_target_pct": 0.0,
                "allow_short": True,
            }
            cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
            bars = [
                Bar(datetime(2026, 1, 1), 100, 100, 100, 100, 1000),
                Bar(datetime(2026, 1, 2), 100, 100, 100, 100, 1000),
                Bar(datetime(2026, 1, 3), 101, 101, 101, 101, 1000),
            ]
            machine = LivePositionStateMachine(state_dir, cfg)
            res = machine.advance(
                bars, now=datetime(2026, 1, 10, 12, 0), bootstrap="all"
            )
            self.assertEqual(res["state"]["funding_paid"], 0.0)
            pos = res["state"]["position"]
            self.assertIsNotNone(pos)

            bars2 = bars + [
                Bar(datetime(2026, 1, 4), 102, 102, 102, 102, 1000)
            ]
            res2 = machine.advance(bars2, now=datetime(2026, 1, 10, 12, 0))
            state2 = res2["state"]
            expected_funding = pos["units"] * 102.0 * 0.01
            self.assertAlmostEqual(state2["funding_paid"], expected_funding, places=4)
            self.assertAlmostEqual(
                state2["position"]["funding_cost"], expected_funding, places=4
            )
            account = load_account(state_dir)
            self.assertAlmostEqual(account["funding_paid"], expected_funding, places=4)
            self.assertAlmostEqual(account["equity"], state2["equity"], places=4)
            summary = account_summary(state_dir)
            self.assertAlmostEqual(
                summary["total_funding"], expected_funding, places=4
            )

            # A second holding bar compounds cumulative funding in both ledgers.
            bars3 = bars2 + [
                Bar(datetime(2026, 1, 5), 103, 103, 103, 103, 1000)
            ]
            res3 = machine.advance(bars3, now=datetime(2026, 1, 10, 12, 0))
            expected2 = expected_funding + pos["units"] * 103.0 * 0.01
            self.assertAlmostEqual(
                res3["state"]["funding_paid"], expected2, places=4
            )
            account2 = load_account(state_dir)
            self.assertAlmostEqual(account2["funding_paid"], expected2, places=4)
            self.assertAlmostEqual(
                account2["equity"], res3["state"]["equity"], places=4
            )

    def test_default_execution_fees_match_retail_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg = make_state(tmp)
            engine = build_engine(state_dir, cfg)
            self.assertAlmostEqual(engine.adapter.fee_rate, 25.0 / 10000.0)
            self.assertAlmostEqual(engine.adapter.slip_rate, 10.0 / 10000.0)
            self.assertEqual(engine.adapter.market_type, "spot")
            cfg["costs"] = {"fee_bps": 60.0, "slippage_bps": 10.0}
            engine2 = build_engine(state_dir, cfg)
            self.assertAlmostEqual(engine2.adapter.fee_rate, 60.0 / 10000.0)


if __name__ == "__main__":
    unittest.main()
