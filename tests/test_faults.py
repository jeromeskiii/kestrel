"""Fault-injection tests: real sockets through toxiproxy, real recovery paths.

These cover the wire-observable half of the two High findings: exchange outages,
resets, hangs, and truncated bodies must fail closed, stay bounded, and stay
recoverable — never corrupt state or silently send a second order.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel import http  # noqa: E402
from kestrel.broker import (  # noqa: E402
    InstrumentSpec,
    OrderRequest,
    TransientBrokerError,
)
from kestrel.config import init_state, state_paths  # noqa: E402
from kestrel.data import DataError  # noqa: E402
from kestrel.hyperliquid import HyperliquidBroker  # noqa: E402
from kestrel.live_data import load_data_status, refresh_market_data  # noqa: E402

from toxiproxy_support import (  # noqa: E402
    FakeVenue,
    Toxiproxy,
    json_reply,
    requires_toxiproxy,
)

NOW = datetime(2026, 1, 20, 0, 0)
DAY_MS = 86_400_000
SPEC = InstrumentSpec("BTC", 0.1, 0.00001, 10.0)


def binance_rows(count: int = 40, now: datetime = NOW) -> list[list]:
    """Closed daily klines ending the day before ``now``, newest last."""
    rows = []
    for i in range(count):
        open_ms = int(
            (now - timedelta(days=count - i)).replace(tzinfo=timezone.utc).timestamp()
            * 1000
        )
        rows.append([open_ms, "100", "101", "99", "100.5", "10", open_ms + DAY_MS - 1])
    return rows


def hl_order_status(payload: dict, known: dict) -> dict:
    qty = float(payload.get("quantity") or 0.5)
    oid = payload.get("oid")
    if oid not in known:
        return {"status": "unknownOid"}
    return {
        "status": "order",
        "order": {
            "status": "open",
            "order": {"oid": known[oid], "sz": qty, "origSz": qty, "avgPx": None},
        },
    }


def make_responder():
    """Venue that only knows the orders really accepted through /exchange."""
    accepted: dict[str, int] = {}
    next_oid = 4242

    def respond(method: str, path: str, body: bytes):
        nonlocal next_oid
        payload = json.loads(body) if body else {}
        if "/api/v3/klines" in path:
            return json_reply(binance_rows())
        if path.endswith("/exchange"):
            cloid = str(payload.get("cloid") or "")
            accepted.setdefault(cloid, next_oid)
            next_oid += 1
            return json_reply(
                {
                    "status": "ok",
                    "response": {
                        "data": {
                            "statuses": [{"resting": {"oid": accepted[cloid]}}]
                        }
                    },
                }
            )
        if path.endswith("/info"):
            kind = payload.get("type")
            if kind == "clearinghouseState":
                return json_reply(
                    {
                        "marginSummary": {"accountValue": "1000.0"},
                        "assetPositions": [],
                    }
                )
            if kind == "openOrders":
                return json_reply([])
            if kind == "allMids":
                return json_reply({"BTC": "100.0"})
            return json_reply(hl_order_status(payload, accepted))
        return json_reply({"error": f"unrouted {path}"}, status=404)

    return respond


class FakeExchange:
    """Minimal signed-exchange stand-in that really travels the proxy."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.info = None
        self.attempts = 0

    def order(self, coin, is_buy, qty, limit_px, order_type, **kwargs):
        self.attempts += 1
        cloid = kwargs.get("cloid")
        body = json.dumps(
            {
                "coin": coin,
                "qty": qty,
                "price": limit_px,
                "buy": is_buy,
                "cloid": cloid.to_raw() if hasattr(cloid, "to_raw") else cloid,
            }
        )
        req = http.urllib.request.Request(
            self.base_url + "/exchange",
            data=body.encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return http.get_json(req, attempts=1)


@requires_toxiproxy
class FaultTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(http._next_request.clear)
        for patcher in (
            mock.patch.object(http, "_pace"),
            mock.patch.object(http.random, "uniform", return_value=0.0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.venue = FakeVenue(make_responder())
        self.venue.__enter__()
        self.addCleanup(self.venue.__exit__)
        self.proxy_server = Toxiproxy()
        self.proxy_server.__enter__()
        self.addCleanup(self.proxy_server.__exit__)
        self.proxy = self.proxy_server.proxy(self.venue.port)

    def order_request(self, client_order_id: str = "kst-0123456789abcdef"):
        return OrderRequest(
            client_order_id=client_order_id,
            symbol="BTC",
            side="buy",
            order_type="limit",
            quantity=0.5,
            price=100.0,
        )

    def broker(self, tmp: str) -> HyperliquidBroker:
        return HyperliquidBroker(
            [SPEC],
            account_address="0x" + "1" * 40,
            private_key="0x" + "2" * 64,
            base_url=self.proxy.url,
            state_path=Path(tmp) / "hl.json",
            exchange=FakeExchange(self.proxy.url),
            timeout=10.0,
        )


class HttpFaultTests(FaultTestCase):
    def test_get_json_fails_bounded_then_recovers_when_toxic_clears(self):
        url = self.proxy.url + "/api/v3/klines?symbol=BTCUSDT"
        toxic = self.proxy.add_toxic(
            "reset_peer", stream="upstream", attributes={"timeout": 0}
        )
        with self.assertRaises(http.TransientError) as ctx:
            http.get_json(url, attempts=2, timeout=5)
        self.assertIn("2 attempts", str(ctx.exception))

        self.proxy.remove_toxic(toxic)
        self.assertTrue(http.get_json(url, attempts=2, timeout=5))

    def test_reset_never_reaches_the_upstream(self):
        url = self.proxy.url + "/api/v3/klines?symbol=BTCUSDT"
        self.proxy.add_toxic(
            "reset_peer", stream="upstream", attributes={"timeout": 0}
        )
        with self.assertRaises(http.TransientError):
            http.get_json(url, attempts=3, timeout=5)
        self.assertEqual(self.venue.paths(), [])

    def test_truncated_body_fails_instead_of_returning_partial_json(self):
        url = self.proxy.url + "/api/v3/klines?symbol=BTCUSDT"
        self.proxy.add_toxic("limit_data", attributes={"bytes": 8})
        # Cut mid status line.
        with self.assertRaises(http.TransientError):
            http.get_json(url, attempts=1, timeout=5)

    def test_truncated_payload_retries_and_then_raises(self):
        url = self.proxy.url + "/api/v3/klines?symbol=BTCUSDT"
        self.proxy.add_toxic("limit_data", attributes={"bytes": 220})
        with self.assertRaises(http.TransientError) as ctx:
            http.get_json(url, attempts=2, timeout=5)
        self.assertIn("2 attempts", str(ctx.exception))

    def test_hung_upstream_respects_the_client_timeout(self):
        url = self.proxy.url + "/api/v3/klines?symbol=BTCUSDT"
        self.proxy.add_toxic("timeout", attributes={"timeout": 3000})
        started = time.monotonic()
        with self.assertRaises(http.TransientError):
            http.get_json(url, attempts=1, timeout=0.4)
        self.assertLess(time.monotonic() - started, 3.0)


class DataFailClosedTests(FaultTestCase):
    def setup_state(self, tmp: str):
        data_path = Path(tmp) / "bars.csv"
        state_dir = Path(tmp) / "state"
        cfg = init_state(state_dir, data_path, initial_capital=100.0)
        cfg["data"].update(
            {
                "source": "binance",
                "symbol": "BTCUSDT",
                "interval": "1d",
                "refresh_enabled": True,
                "fetch_limit": 40,
                "base_url": self.proxy.url,
            }
        )
        return state_dir, cfg, data_path

    def test_refresh_fails_closed_and_leaves_the_csv_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, data_path = self.setup_state(tmp)
            self.proxy.add_toxic(
                "reset_peer", stream="upstream", attributes={"timeout": 0}
            )
            before = data_path.read_bytes() if data_path.exists() else None
            with self.assertRaises(DataError):
                refresh_market_data(state_dir, cfg, now=NOW)
            self.assertEqual(
                data_path.read_bytes() if data_path.exists() else None, before
            )
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])
            self.assertIn("fetch failed", status["error"])
            alerts = state_paths(state_dir)["alerts"].read_text()
            self.assertIn("data_error", alerts)

    def test_refresh_recovers_after_the_outage_clears(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = self.setup_state(tmp)
            toxic = self.proxy.add_toxic(
                "reset_peer", stream="upstream", attributes={"timeout": 0}
            )
            with self.assertRaises(DataError):
                refresh_market_data(state_dir, cfg, now=NOW)

            self.proxy.remove_toxic(toxic)
            report = refresh_market_data(state_dir, cfg, now=NOW)
            self.assertTrue(report["ok"])
            self.assertEqual(report["added"], 40)
            self.assertEqual(report["gaps"], [])
            self.assertTrue(load_data_status(state_dir)["ok"])


class BrokerFaultTests(FaultTestCase):
    def test_info_reads_raise_transient_instead_of_returning_junk(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker = self.broker(tmp)
            self.proxy.add_toxic(
                "reset_peer", stream="upstream", attributes={"timeout": 0}
            )
            with self.assertRaises(TransientBrokerError):
                broker.get_positions()
            with self.assertRaises(TransientBrokerError):
                broker.get_open_orders()

    def test_failed_send_is_retryable_and_records_one_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker = self.broker(tmp)
            request = self.order_request()
            toxic = self.proxy.add_toxic(
                "reset_peer", stream="upstream", attributes={"timeout": 0}
            )
            with self.assertRaises(TransientBrokerError):
                broker.place_order(request)
            self.assertEqual(broker.exchange.attempts, 1)

            self.proxy.remove_toxic(toxic)
            order = broker.place_order(request)
            self.assertEqual(order.status, "open")
            self.assertEqual(broker.exchange.attempts, 2)
            self.assertEqual(
                list(broker._state["orders"]), [request.client_order_id]
            )

    def test_duplicate_send_is_idempotent_over_the_wire(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker = self.broker(tmp)
            request = self.order_request()
            broker.place_order(request)
            self.assertEqual(broker.exchange.attempts, 1)

            again = broker.place_order(request)
            self.assertEqual(again.order_id, "4242")
            self.assertEqual(broker.exchange.attempts, 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
