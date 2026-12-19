from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.broker import (  # noqa: E402
    InstrumentSpec,
    OrderRequest,
    PaperBroker,
    TransientBrokerError,
    OrderRejectedError,
)
from kestrel.config import (  # noqa: E402
    ConfigError,
    init_state,
    load_config,
    save_config,
    state_paths,
)
from kestrel.data import (  # noqa: E402
    Bar,
    fetch_hyperliquid,
    generate_synthetic,
    save_bars_csv,
)
from kestrel.execution import build_engine  # noqa: E402
from kestrel.hyperliquid import (  # noqa: E402
    HyperliquidBroker,
    _status_from_hl,
    build_hyperliquid_broker,
    client_order_id_to_cloid,
    cloid_to_client_order_id,
)
from kestrel.ledger import load_ledger  # noqa: E402
from kestrel.live_state import LivePositionStateMachine  # noqa: E402
from kestrel.risk import load_risk_state, risk_status  # noqa: E402
from kestrel.security import (  # noqa: E402
    find_inline_secrets,
    load_hyperliquid_credentials,
    security_audit,
)


class FakeResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeExchange:
    def __init__(self, *, fill=True, reject=None, raise_exc=None):
        self.calls = []
        self.cancels = []
        self.fill = fill
        self.reject = reject
        self.raise_exc = raise_exc
        self.oid = 1000

    def order(self, coin, is_buy, sz, limit_px, order_type, reduce_only=False, cloid=None):
        self.calls.append(
            {
                "coin": coin,
                "is_buy": is_buy,
                "sz": sz,
                "limit_px": limit_px,
                "order_type": order_type,
                "reduce_only": reduce_only,
                "cloid": str(cloid),
            }
        )
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.reject is not None:
            return {
                "status": "ok",
                "response": {"type": "order", "data": {"statuses": [{"error": self.reject}]}},
            }
        self.oid += 1
        if order_type.get("limit", {}).get("tif") == "Ioc" and self.fill:
            return {
                "status": "ok",
                "response": {
                    "type": "order",
                    "data": {
                        "statuses": [
                            {
                                "filled": {
                                    "totalSz": str(sz),
                                    "avgPx": str(limit_px),
                                    "oid": self.oid,
                                }
                            }
                        ]
                    },
                },
            }
        return {
            "status": "ok",
            "response": {
                "type": "order",
                "data": {"statuses": [{"resting": {"oid": self.oid}}]},
            },
        }

    def cancel_by_cloid(self, coin, cloid):
        self.cancels.append((coin, str(cloid)))
        return {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"]}}}

    def cancel(self, coin, oid):
        self.cancels.append((coin, oid))
        return {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"]}}}


class FakeInfo:
    def __init__(self):
        self.payloads = {
            "orderStatus": {"status": "unknownOid"},
            "allMids": {"BTC": "45000"},
            "frontendOpenOrders": [],
            "clearinghouseState": {
                "marginSummary": {
                    "accountValue": "125.5",
                    "totalMarginUsed": "25.0",
                },
                "withdrawable": "100.5",
                "assetPositions": [],
            },
            "userFills": [],
        }

    def __call__(self, payload):
        return self.payloads.get(payload.get("type"))


def make_broker(tmp, *, exchange=None, info=None):
    spec = InstrumentSpec("BTC", 0.1, 0.00001, 10.0)
    return HyperliquidBroker(
        {"BTC": spec},
        account_address="0x" + "1" * 40,
        private_key="0x" + "2" * 64,
        network="testnet",
        exchange=exchange or FakeExchange(),
        info_post=info or FakeInfo(),
        state_path=Path(tmp) / "hyperliquid.json",
    )


def hl_candle(dt: datetime, close: float, *, interval_sec: int = 86400):
    open_ms = int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
    close_ms = open_ms + interval_sec * 1000 - 1
    return {
        "t": open_ms,
        "T": close_ms,
        "s": "BTC",
        "i": "1d",
        "o": str(close - 1),
        "h": str(close + 2),
        "l": str(close - 2),
        "c": str(close),
        "v": "123.5",
        "n": 10,
    }


def bar(day: int, close: float) -> Bar:
    ts = datetime(2026, 1, 1) + timedelta(days=day)
    return Bar(ts, close, close + 0.5, close - 0.5, close, 1000.0)


def broker_setup(tmp: str, *, allow_short=False, capital=100.0):
    data_path = Path(tmp) / "bars.csv"
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, data_path, initial_capital=capital)
    cfg["params"].update(
        {
            "fast_ma": 2,
            "slow_ma": 3,
            "position_size_pct": 0.5,
            "stop_loss_pct": 0.05,
            "take_profit_pct": 0.10,
            "allow_short": allow_short,
        }
    )
    cfg["costs"] = {"fee_bps": 0.0, "slippage_bps": 0.0}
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
    cfg["risk"].update({"max_position_notional": 5000.0})
    save_config(state_dir, cfg)
    spec = InstrumentSpec("BTC", 0.1, 0.00001, 10.0)
    paper = PaperBroker(
        {"BTC": spec},
        initial_balances={"USDC": float(capital)},
        quote_currency="USDC",
        market_type="futures",
    )
    paper.set_market_price("BTC", 101.0)
    engine = build_engine(state_dir, cfg, adapter=paper)
    return state_dir, cfg, paper, engine


class HyperliquidDataTests(unittest.TestCase):
    def test_fetch_hyperliquid_filters_unclosed_and_slices_limit(self):
        now = datetime(2026, 1, 5, 12, 0)
        rows = [
            hl_candle(datetime(2026, 1, 1) + timedelta(days=i), 100.0 + i)
            for i in range(5)
        ]
        with mock.patch(
            "kestrel.data.urllib.request.urlopen",
            return_value=FakeResponse(rows),
        ) as m:
            bars = fetch_hyperliquid("BTC", "1d", 3, now=now)
        self.assertEqual(len(bars), 3)
        self.assertEqual(bars[0].ts, datetime(2026, 1, 2))
        self.assertEqual(bars[-1].ts, datetime(2026, 1, 4))
        self.assertEqual(bars[-1].close, 103.0)
        self.assertEqual(bars[-1].volume, 123.5)
        req = m.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.hyperliquid.xyz/info")
        body = json.loads(req.data.decode())
        self.assertEqual(body["type"], "candleSnapshot")
        self.assertEqual(body["req"]["coin"], "BTC")


class HyperliquidConfigTests(unittest.TestCase):
    def test_init_hyperliquid_venue_sets_futures_broker_and_instruments(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(generate_synthetic(120, seed=42), csv_path)
            state_dir = Path(tmp) / "state"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "init",
                        "--state",
                        str(state_dir),
                        "--data",
                        str(csv_path),
                        "--venue",
                        "hyperliquid",
                        "--symbol",
                        "BTC",
                        "--interval",
                        "1d",
                        "--tiny",
                        "--ip-allowlist",
                        "203.0.113.0/24",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            cfg = load_config(state_dir)
            self.assertEqual(cfg["execution"]["broker"], "hyperliquid")
            self.assertEqual(cfg["execution"]["venue"], "hyperliquid")
            self.assertEqual(cfg["execution"]["market_type"], "futures")
            self.assertEqual(cfg["execution"]["symbol"], "BTC")
            self.assertEqual(cfg["execution"]["quote_currency"], "USDC")
            self.assertEqual(cfg["execution"]["hyperliquid_network"], "testnet")
            self.assertEqual(cfg["data"]["source"], "hyperliquid")
            self.assertEqual(cfg["data"]["symbol"], "BTC")
            self.assertTrue(cfg["data"]["refresh_enabled"])
            self.assertEqual(cfg["costs"]["fee_bps"], 4.5)
            self.assertEqual(cfg["costs"]["slippage_bps"], 5.0)
            self.assertEqual(cfg["execution"]["instruments"]["BTC"]["lot_size"], 0.00001)
            self.assertEqual(cfg["execution"]["instruments"]["BTC"]["min_notional"], 10.0)

    def test_hyperliquid_credentials_required_only_when_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(generate_synthetic(120, seed=42), csv_path)
            state_dir = Path(tmp) / "state"
            cfg = init_state(state_dir, csv_path, initial_capital=100.0)
            cfg["execution"]["broker"] = "hyperliquid"
            cfg["execution"]["venue"] = "hyperliquid"
            cfg["execution"]["market_type"] = "futures"
            cfg["security"]["ip_allowlist"] = ["203.0.113.0/24"]
            cfg["risk"].update(
                {
                    "max_position_notional": 25.0,
                    "max_orders_per_day": 3,
                    "max_daily_loss_pct": 2.0,
                }
            )
            save_config(state_dir, cfg)
            self.assertTrue(security_audit(cfg)["ok"])
            audit = security_audit(cfg, require_credentials=True)
            self.assertFalse(audit["ok"])
            self.assertTrue(any("Hyperliquid" in i for i in audit["issues"]))
            env = {
                "KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS": "0x" + "1" * 40,
                "KESTREL_HYPERLIQUID_API_PRIVATE_KEY": "0x" + "2" * 64,
            }
            creds = load_hyperliquid_credentials(cfg, env=env)
            self.assertEqual(creds["account_address"], "0x" + "1" * 40)
            self.assertEqual(creds["private_key"], "0x" + "2" * 64)
            with mock.patch.dict(os.environ, env, clear=False):
                audit = security_audit(cfg, require_credentials=True)
                self.assertTrue(audit["ok"])
                self.assertTrue(audit["credentials"]["hyperliquid_present"])
                text = json.dumps(audit)
                self.assertNotIn("2" * 64, text)

    def test_build_hyperliquid_broker_requires_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _, _ = broker_setup(tmp)
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ConfigError) as ctx:
                    build_hyperliquid_broker(cfg, state_path=state_paths(state_dir)["hyperliquid"])
                self.assertIn("missing Hyperliquid credentials", str(ctx.exception))


class HyperliquidBrokerTests(unittest.TestCase):
    def test_cloid_mapping_is_deterministic_and_reversible(self):
        cid = "kst-0123456789abcdef"
        cloid = client_order_id_to_cloid(cid)
        self.assertEqual(cloid, "0x" + "0" * 16 + "0123456789abcdef")
        self.assertEqual(cloid_to_client_order_id(cloid), cid)
        other = client_order_id_to_cloid("manual-order-1")
        self.assertEqual(other, client_order_id_to_cloid("manual-order-1"))
        self.assertEqual(len(other), 34)
        self.assertIsNone(cloid_to_client_order_id("not-a-cloid"))

    def test_reads_balances_positions_and_open_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = FakeInfo()
            info.payloads["clearinghouseState"] = {
                "marginSummary": {
                    "accountValue": "125.5",
                    "totalMarginUsed": "25.0",
                },
                "withdrawable": "100.5",
                "assetPositions": [
                    {
                        "position": {
                            "coin": "BTC",
                            "szi": "-0.25",
                            "entryPx": "45000.0",
                        }
                    }
                ],
            }
            info.payloads["frontendOpenOrders"] = [
                {
                    "coin": "BTC",
                    "side": "B",
                    "limitPx": "46000",
                    "triggerPx": "46000",
                    "origSz": "0.25",
                    "sz": "0.25",
                    "oid": 777,
                    "timestamp": 1760000000000,
                    "orderType": "Stop Market",
                    "isTrigger": True,
                    "reduceOnly": True,
                    "cloid": "0x" + "0" * 31 + "1",
                }
            ]
            broker = make_broker(tmp, info=info)
            balances = broker.get_balances()
            self.assertEqual(balances["USDC"]["total"], 125.5)
            self.assertEqual(balances["USDC"]["free"], 100.5)
            self.assertEqual(balances["USDC"]["locked"], 25.0)
            pos = broker.get_positions()["BTC"]
            self.assertEqual(pos.quantity, -0.25)
            self.assertEqual(pos.avg_price, 45000.0)
            orders = broker.get_open_orders("BTC")
            self.assertEqual(len(orders), 1)
            self.assertEqual(orders[0].side, "buy")
            self.assertEqual(orders[0].order_type, "stop_loss")
            self.assertEqual(orders[0].purpose, "stop_loss")
            self.assertTrue(orders[0].reduce_only)
            self.assertEqual(orders[0].price, 46000.0)
            self.assertEqual(orders[0].quantity, 0.25)
            self.assertEqual(broker.get_market_price("BTC"), 45000.0)

    def test_perp_balance_fails_closed_when_account_value_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = FakeInfo()
            info.payloads["clearinghouseState"]["marginSummary"] = {}
            broker = make_broker(tmp, info=info)
            with self.assertRaises(TransientBrokerError):
                broker.get_balances()
            info.payloads["clearinghouseState"]["marginSummary"] = {"accountValue": "2.37"}
            with self.assertRaises(TransientBrokerError):
                broker.get_balances()

    def test_unified_account_uses_spot_usdc_collateral(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = FakeInfo()
            info.payloads["userAbstraction"] = "unifiedAccount"
            info.payloads["clearinghouseState"] = {
                "marginSummary": {"accountValue": "0.0", "totalMarginUsed": "0.0"},
                "withdrawable": "0.0",
                "assetPositions": [],
            }
            info.payloads["spotClearinghouseState"] = {
                "balances": [
                    {"coin": "USDC", "token": 0, "total": "1002.52", "hold": "10.0"}
                ],
                "tokenToAvailableAfterMaintenance": [[0, "992.52"]],
            }
            broker = make_broker(tmp, info=info)
            balances = broker.get_balances()
            self.assertEqual(balances["USDC"]["total"], 1002.52)
            self.assertEqual(balances["USDC"]["free"], 992.52)
            self.assertEqual(balances["USDC"]["locked"], 10.0)

    def test_unified_account_fails_closed_without_spot_usdc(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = FakeInfo()
            info.payloads["userAbstraction"] = "unifiedAccount"
            info.payloads["spotClearinghouseState"] = {"balances": []}
            broker = make_broker(tmp, info=info)
            with self.assertRaises(TransientBrokerError):
                broker.get_balances()
            info.payloads["spotClearinghouseState"] = {
                "balances": [{"coin": "USDC", "total": "10.0", "hold": "12.0"}]
            }
            with self.assertRaises(TransientBrokerError):
                broker.get_balances()

    def test_filters_unmanaged_symbols_from_positions_orders_and_fills(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = FakeInfo()
            info.payloads["clearinghouseState"] = {
                "marginSummary": {"accountValue": "18.9", "totalMarginUsed": "11.0"},
                "withdrawable": "7.9",
                "assetPositions": [
                    {"position": {"coin": "SOL", "szi": "0.2", "entryPx": "70.0"}},
                    {"position": {"coin": "BTC", "szi": "0.001", "entryPx": "45000"}},
                ],
            }
            info.payloads["frontendOpenOrders"] = [
                {"coin": "SOL", "side": "A", "limitPx": "80", "sz": "0.2", "oid": 1},
                {"coin": "BTC", "side": "A", "limitPx": "44000", "sz": "0.001", "oid": 2},
            ]
            info.payloads["userFills"] = [
                {"coin": "SOL", "side": "B", "sz": "0.2", "px": "70", "time": 1000, "oid": 1, "tid": 10},
                {"coin": "BTC", "side": "B", "sz": "0.001", "px": "45000", "time": 2000, "oid": 2, "tid": 11},
            ]
            broker = make_broker(tmp, info=info)
            self.assertEqual(set(broker.get_positions()), {"BTC"})
            self.assertEqual({o.symbol for o in broker.get_open_orders()}, {"BTC"})
            self.assertEqual({f.symbol for f in broker.get_fills()}, {"BTC"})

    def test_place_order_retries_without_cloid_when_cloid_signer_rejected(self):
        class CloidRejectExchange(FakeExchange):
            def order(self, coin, is_buy, sz, limit_px, order_type, reduce_only=False, cloid=None):
                if cloid is not None:
                    self.calls.append({"coin": coin, "cloid": str(cloid)})
                    return {
                        "status": "err",
                        "response": "User or API Wallet 0xdead does not exist.",
                    }
                return super().order(coin, is_buy, sz, limit_px, order_type, reduce_only, None)

        with tempfile.TemporaryDirectory() as tmp:
            exchange = CloidRejectExchange()
            broker = make_broker(tmp, exchange=exchange, info=FakeInfo())
            order = broker.place_order(
                OrderRequest("kst-0000000000000002", "BTC", "buy", "market", 0.0005, None, False, "entry")
            )
            self.assertEqual(order.status, "filled")
            self.assertEqual(len(exchange.calls), 2)
            self.assertEqual(exchange.calls[-1]["cloid"], "None")
            self.assertFalse(broker._has_real_cloid("kst-0000000000000002"))

    def test_place_market_limit_and_trigger_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            exchange = FakeExchange()
            info = FakeInfo()
            broker = make_broker(tmp, exchange=exchange, info=info)
            market = broker.place_order(
                OrderRequest(
                    "kst-0000000000000001",
                    "BTC",
                    "buy",
                    "market",
                    0.0005,
                    None,
                    False,
                    "entry",
                )
            )
            self.assertEqual(market.status, "filled")
            self.assertEqual(market.filled_qty, 0.0005)
            self.assertEqual(market.avg_fill_price, 45450.0)
            self.assertEqual(exchange.calls[-1]["order_type"], {"limit": {"tif": "Ioc"}})
            self.assertEqual(exchange.calls[-1]["limit_px"], 45450.0)
            self.assertIn("cloid", exchange.calls[-1])

            limit = broker.place_order(
                OrderRequest(
                    "kst-0000000000000002",
                    "BTC",
                    "sell",
                    "limit",
                    0.0005,
                    46000.0,
                    True,
                    "take_profit",
                )
            )
            self.assertEqual(limit.status, "open")
            self.assertEqual(exchange.calls[-1]["order_type"], {"limit": {"tif": "Gtc"}})
            self.assertEqual(exchange.calls[-1]["limit_px"], 46000.0)
            self.assertTrue(exchange.calls[-1]["reduce_only"])

            stop = broker.place_order(
                OrderRequest(
                    "kst-0000000000000003",
                    "BTC",
                    "sell",
                    "stop_loss",
                    0.0005,
                    43000.0,
                    True,
                    "stop_loss",
                )
            )
            self.assertEqual(stop.status, "open")
            self.assertEqual(
                exchange.calls[-1]["order_type"],
                {"trigger": {"triggerPx": 43000.0, "isMarket": True, "tpsl": "sl"}},
            )
            self.assertEqual(exchange.calls[-1]["limit_px"], 42570.0)

            tp = broker.place_order(
                OrderRequest(
                    "kst-0000000000000004",
                    "BTC",
                    "sell",
                    "take_profit",
                    0.0005,
                    50000.0,
                    True,
                    "take_profit",
                )
            )
            self.assertEqual(tp.status, "open")
            self.assertEqual(
                exchange.calls[-1]["order_type"],
                {"trigger": {"triggerPx": 50000.0, "isMarket": True, "tpsl": "tp"}},
            )
            mapping = json.loads((Path(tmp) / "hyperliquid.json").read_text())
            self.assertIn("kst-0000000000000003", mapping["orders"])
            self.assertEqual(
                mapping["orders"]["kst-0000000000000003"]["purpose"], "stop_loss"
            )

    def test_place_order_rejects_and_maps_transient_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker = make_broker(
                tmp,
                exchange=FakeExchange(reject="Insufficient margin"),
                info=FakeInfo(),
            )
            with self.assertRaises(OrderRejectedError) as ctx:
                broker.place_order(
                    OrderRequest(
                        "kst-0000000000000010",
                        "BTC",
                        "buy",
                        "market",
                        0.0005,
                    )
                )
            self.assertIn("Insufficient margin", str(ctx.exception))

        class ServerDown(Exception):
            status_code = 503

        with tempfile.TemporaryDirectory() as tmp:
            broker = make_broker(
                tmp,
                exchange=FakeExchange(raise_exc=ServerDown("down")),
                info=FakeInfo(),
            )
            with self.assertRaises(TransientBrokerError):
                broker.place_order(
                    OrderRequest(
                        "kst-0000000000000011",
                        "BTC",
                        "buy",
                        "market",
                        0.0005,
                    )
                )

    def test_get_order_fills_and_cancel_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            exchange = FakeExchange()
            info = FakeInfo()
            broker = make_broker(tmp, exchange=exchange, info=info)
            cid = "kst-0000000000000020"
            cloid = client_order_id_to_cloid(cid)
            broker._remember_order(
                cid,
                cloid=cloid,
                oid=555,
                purpose="stop_loss",
                order_type="stop_loss",
                symbol="BTC",
                quantity=0.0005,
                price=43000.0,
                reduce_only=True,
                status="open",
            )
            info.payloads["orderStatus"] = {
                "status": "order",
                "order": {
                    "order": {
                        "coin": "BTC",
                        "side": "A",
                        "limitPx": "42570",
                        "triggerPx": "43000",
                        "sz": "0.0005",
                        "origSz": "0.0005",
                        "oid": 555,
                        "timestamp": 1760000000000,
                        "reduceOnly": True,
                        "isTrigger": True,
                        "cloid": cloid,
                    },
                    "status": "open",
                    "statusTimestamp": 1760000001000,
                },
            }
            order = broker.get_order(cid)
            self.assertEqual(order.status, "open")
            self.assertEqual(order.purpose, "stop_loss")
            self.assertEqual(order.price, 43000.0)
            self.assertTrue(order.reduce_only)

            info.payloads["userFills"] = [
                {
                    "coin": "BTC",
                    "px": "43000",
                    "sz": "0.0005",
                    "side": "A",
                    "time": 1760000002000,
                    "dir": "Close Long",
                    "closedPnl": "0.0",
                    "hash": "0xabc",
                    "oid": 555,
                    "crossed": True,
                    "fee": "0.0096",
                    "tid": 888,
                }
            ]
            fills = broker.get_fills()
            self.assertEqual(len(fills), 1)
            self.assertEqual(fills[0].fill_id, "hl-888")
            self.assertEqual(fills[0].client_order_id, cid)
            self.assertEqual(fills[0].side, "sell")
            self.assertEqual(fills[0].quantity, 0.0005)
            self.assertEqual(fills[0].fee, 0.0096)
            self.assertEqual(fills[0].purpose, "stop_loss")
            self.assertTrue(fills[0].reduce_only)

            canceled = broker.cancel_order(cid)
            self.assertEqual(canceled.status, "canceled")
            self.assertEqual(exchange.cancels[-1][0], "BTC")
            self.assertEqual(exchange.cancels[-1][1], cloid)
            # Terminal orders cancel idempotently without another exchange call.
            info.payloads["orderStatus"]["order"]["status"] = "canceled"
            again = broker.cancel_order(cid)
            self.assertEqual(again.status, "canceled")
            self.assertEqual(len(exchange.cancels), 1)

    def test_status_mapping_and_int_oid_lookup_and_cancel_fallback(self):
        self.assertEqual(_status_from_hl("tickRejected"), "rejected")
        self.assertEqual(_status_from_hl("perpMarginRejected"), "rejected")
        self.assertEqual(_status_from_hl("iocCancelRejected"), "rejected")
        self.assertEqual(_status_from_hl("reduceOnlyCanceled"), "canceled")
        self.assertEqual(_status_from_hl("siblingFilledCanceled"), "canceled")
        self.assertEqual(_status_from_hl("waitingForTrigger"), "open")

        with tempfile.TemporaryDirectory() as tmp:
            seen_oids = []
            exchange = FakeExchange()

            def info_post(payload):
                if payload.get("type") == "orderStatus":
                    oid = payload.get("oid")
                    seen_oids.append((oid, type(oid)))
                    if isinstance(oid, int) and oid == 9876:
                        return {
                            "status": "order",
                            "order": {
                                "order": {
                                    "coin": "BTC",
                                    "side": "A",
                                    "limitPx": "46000",
                                    "sz": "0.001",
                                    "origSz": "0.001",
                                    "oid": 9876,
                                    "timestamp": 1760000000000,
                                },
                                "status": "open",
                            },
                        }
                    return {"status": "unknownOid"}
                return FakeInfo()(payload)

            broker = make_broker(tmp, exchange=exchange, info=info_post)
            # External hl-<oid> order queries by integer oid (not string) and cancels via exchange.cancel.
            order = broker.get_order("hl-9876")
            self.assertIsNotNone(order)
            self.assertEqual(order.order_id, "9876")
            self.assertIn((9876, int), seen_oids)
            self.assertFalse(any(val == "9876" for val, _ in seen_oids))

            broker.cancel_order("hl-9876")
            self.assertEqual(exchange.cancels[-1], ("BTC", 9876))

    def test_cancel_checks_inner_error_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            class FailingCancelExchange(FakeExchange):
                def cancel_by_cloid(self, coin, cloid):
                    return {
                        "status": "ok",
                        "response": {
                            "type": "cancel",
                            "data": {"statuses": [{"error": "Rate limited"}]},
                        },
                    }

                def cancel(self, coin, oid):
                    return {
                        "status": "ok",
                        "response": {
                            "type": "cancel",
                            "data": {"statuses": [{"error": "Rate limited"}]},
                        },
                    }

            info = FakeInfo()
            cid = "kst-0000000000000099"
            info.payloads["orderStatus"] = {
                "status": "order",
                "order": {
                    "order": {
                        "coin": "BTC",
                        "side": "A",
                        "limitPx": "46000",
                        "sz": "0.001",
                        "origSz": "0.001",
                        "oid": 321,
                        "cloid": client_order_id_to_cloid(cid),
                    },
                    "status": "open",
                },
            }
            broker = make_broker(tmp, exchange=FailingCancelExchange(), info=info)
            with self.assertRaises(OrderRejectedError) as ctx:
                broker.cancel_order(cid)
            self.assertIn("Rate limited", str(ctx.exception))

    def test_inline_hyperliquid_private_key_detected(self):
        found = find_inline_secrets({"execution": {"hyperliquid_private_key": "0xabc"}})
        self.assertIn("execution.hyperliquid_private_key", found)

    def test_reconcile_mtm_allows_balance_drift_and_expected_sl_but_halts_manual_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _, _ = broker_setup(tmp)
            exchange = FakeExchange()
            info = FakeInfo()
            broker = make_broker(tmp, exchange=exchange, info=info)
            engine = build_engine(state_dir, cfg, adapter=broker)
            self.assertTrue(engine.start()["ok"])

            # Place bracket: IOC entry fills immediately; orderStatus still returns unknownOid
            # (eventual consistency lag) -> place_bracket must still place SL/TP without failing.
            res = engine.place_bracket(
                "BTC",
                "buy",
                0.0005,
                stop_loss=43000.0,
                take_profit=50000.0,
                intent_key="hl-mtm-1",
            )
            self.assertTrue(res["ok"], res)
            sl_cid = res["stop_loss"]["client_order_id"]
            tp_cid = res["take_profit"]["client_order_id"]
            sl_cloid = client_order_id_to_cloid(sl_cid)
            tp_cloid = client_order_id_to_cloid(tp_cid)

            # Simulate open position + mark-to-market accountValue/funding drift.
            info.payloads["clearinghouseState"] = {
                "marginSummary": {"accountValue": "131.42", "totalMarginUsed": "22.5"},
                "withdrawable": "108.92",
                "assetPositions": [
                    {"position": {"coin": "BTC", "szi": "0.0005", "entryPx": "45450.0"}}
                ],
            }
            info.payloads["frontendOpenOrders"] = [
                {
                    "coin": "BTC",
                    "side": "A",
                    "limitPx": "42570",
                    "triggerPx": "43000",
                    "origSz": "0.0005",
                    "sz": "0.0005",
                    "oid": 1002,
                    "orderType": "Stop Market",
                    "isTrigger": True,
                    "reduceOnly": True,
                    "cloid": sl_cloid,
                },
                {
                    "coin": "BTC",
                    "side": "A",
                    "limitPx": "49500",
                    "triggerPx": "50000",
                    "origSz": "0.0005",
                    "sz": "0.0005",
                    "oid": 1003,
                    "orderType": "Take Profit Market",
                    "isTrigger": True,
                    "reduceOnly": True,
                    "cloid": tp_cloid,
                },
            ]
            # Seed local position snapshot from placement, then drift balance only.
            engine.state["positions"] = {
                "BTC": {"symbol": "BTC", "quantity": 0.0005, "avg_price": 45450.0}
            }
            engine._save()
            rep = engine.reconcile()
            self.assertTrue(rep["ok"], rep)
            self.assertFalse(risk_status(state_dir, cfg)["halted"])

            # Now protective SL fills intraday and HL auto-cancels sibling TP.
            info.payloads["clearinghouseState"]["assetPositions"] = []
            info.payloads["clearinghouseState"]["marginSummary"]["accountValue"] = "124.2"
            info.payloads["frontendOpenOrders"] = []
            order_statuses = {
                sl_cloid: {
                    "status": "order",
                    "order": {
                        "order": {
                            "coin": "BTC",
                            "side": "A",
                            "limitPx": "42570",
                            "triggerPx": "43000",
                            "sz": "0",
                            "origSz": "0.0005",
                            "oid": 1002,
                            "reduceOnly": True,
                            "isTrigger": True,
                            "cloid": sl_cloid,
                        },
                        "status": "filled",
                    },
                },
                tp_cloid: {
                    "status": "order",
                    "order": {
                        "order": {
                            "coin": "BTC",
                            "side": "A",
                            "limitPx": "49500",
                            "triggerPx": "50000",
                            "sz": "0.0005",
                            "origSz": "0.0005",
                            "oid": 1003,
                            "reduceOnly": True,
                            "isTrigger": True,
                            "cloid": tp_cloid,
                        },
                        "status": "reduceOnlyCanceled",
                    },
                },
            }

            def dynamic_info(payload):
                if payload.get("type") == "orderStatus":
                    return order_statuses.get(payload.get("oid"), {"status": "unknownOid"})
                return info(payload)

            broker._info_post = dynamic_info
            rep2 = engine.reconcile()
            self.assertTrue(rep2["ok"], rep2)
            self.assertFalse(risk_status(state_dir, cfg)["halted"])

            # Unexplained manual trade on exchange still triggers mismatch auto-halt.
            info.payloads["clearinghouseState"]["assetPositions"] = [
                {"position": {"coin": "BTC", "szi": "0.001", "entryPx": "45000.0"}}
            ]
            rep3 = engine.reconcile()
            self.assertFalse(rep3["ok"])
            self.assertTrue(risk_status(state_dir, cfg)["halted"])


class HyperliquidLiveLoopTests(unittest.TestCase):
    def test_tiny_perp_equity_does_not_force_min_notional_trade(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, paper, engine = broker_setup(tmp, capital=2.37)
            machine = LivePositionStateMachine(state_dir, cfg, engine=engine)
            res = machine.advance(
                [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0)],
                now=datetime(2026, 1, 10, 12, 0), bootstrap="all",
            )
            self.assertIn("skip_min_notional", res["actions"])
            self.assertEqual(paper.get_positions(), {})
            self.assertEqual(paper.get_open_orders(), [])

    def test_live_broker_mode_places_bracket_and_handles_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, paper, engine = broker_setup(tmp)
            machine = LivePositionStateMachine(state_dir, cfg, engine=engine)
            res = machine.advance(
                [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0)],
                now=datetime(2026, 1, 10, 12, 0),
                bootstrap="all",
            )
            self.assertIn("open_long", res["actions"])
            pos = machine.state["position"]
            self.assertEqual(pos["side"], "long")
            self.assertEqual(pos["entry_price"], 101.0)
            self.assertEqual(len(machine.state["open_orders"]), 2)
            broker_open = paper.get_open_orders("BTC")
            self.assertEqual(
                {o.purpose for o in broker_open}, {"stop_loss", "take_profit"}
            )
            self.assertIn("BTC", paper.get_positions())

            # Exchange-side stop triggers intraday; next bar sync journals close
            # and cancels the resting sibling.
            paper.set_market_price("BTC", 90.0)
            self.assertNotIn("BTC", paper.get_positions())
            res2 = machine.advance(
                [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0), bar(3, 90.0)],
                now=datetime(2026, 1, 11, 12, 0),
                bootstrap="all",
            )
            self.assertIsNone(machine.state["position"])
            self.assertEqual(machine.state["closed_trades"], 1)
            self.assertEqual(machine.state["open_orders"], [])
            self.assertEqual(paper.get_open_orders("BTC"), [])
            ledger = load_ledger(state_dir)
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["exit_reason"], "stop_loss")
            self.assertIn("stop_loss", res2["actions"])

    def test_live_broker_mode_signal_exit_closes_on_broker(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, paper, engine = broker_setup(tmp)
            machine = LivePositionStateMachine(state_dir, cfg, engine=engine)
            machine.advance(
                [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0)],
                now=datetime(2026, 1, 10, 12, 0),
                bootstrap="all",
            )
            self.assertIsNotNone(machine.state["position"])
            # Downtrend signal flips to flat (allow_short=False) -> market sell
            # without hitting the stop (95.95).
            paper.set_market_price("BTC", 98.0)
            res = machine.advance(
                [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0), bar(3, 98.0)],
                now=datetime(2026, 1, 11, 12, 0),
                bootstrap="all",
            )
            self.assertIsNone(machine.state["position"])
            self.assertEqual(machine.state["closed_trades"], 1)
            ledger = load_ledger(state_dir)
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["exit_reason"], "signal")
            self.assertTrue(any("close" in a for a in res["actions"]))

    def test_live_broker_single_counts_daily_orders_and_syncs_intraday_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, paper, engine = broker_setup(tmp)
            cfg["risk"]["max_orders_per_day"] = 3
            save_config(state_dir, cfg)
            machine = LivePositionStateMachine(state_dir, cfg, engine=engine)
            bars = [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0)]
            res = machine.advance(
                bars,
                now=datetime(2026, 1, 10, 12, 0),
                bootstrap="all",
            )
            self.assertIn("open_long", res["actions"])
            # Must count exactly 1 order (not double-counted or wiped by bar.ts).
            self.assertEqual(load_risk_state(state_dir)["daily"]["orders"], 1)

            # Stop triggers intraday BEFORE any new bar closes -> advance with
            # same bars still syncs broker truth, closes trade, cancels sibling.
            paper.set_market_price("BTC", 90.0)
            res2 = machine.advance(
                bars,
                now=datetime(2026, 1, 10, 14, 0),
                bootstrap="all",
            )
            self.assertEqual(res2["processed_bars"], 0)
            self.assertEqual(res2["new_trades"], 1)
            self.assertIn("stop_loss", res2["actions"])
            self.assertIsNone(machine.state["position"])
            self.assertEqual(paper.get_open_orders("BTC"), [])

    def test_live_broker_halts_if_bracket_protection_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, paper, engine = broker_setup(tmp)
            orig_place = paper.place_order

            def reject_stops(req):
                if req.order_type == "stop_loss":
                    raise OrderRejectedError("bad trigger px")
                return orig_place(req)

            paper.place_order = reject_stops
            machine = LivePositionStateMachine(state_dir, cfg, engine=engine)
            res = machine.advance(
                [bar(0, 100.0), bar(1, 100.0), bar(2, 101.0)],
                now=datetime(2026, 1, 10, 12, 0),
                bootstrap="all",
            )
            self.assertIn("open_long_unprotected", res["actions"])
            self.assertTrue(risk_status(state_dir, cfg)["halted"])
            self.assertIn(
                "unprotected_position",
                {r["type"] for r in risk_status(state_dir, cfg)["reasons"]},
            )


if __name__ == "__main__":
    unittest.main()
