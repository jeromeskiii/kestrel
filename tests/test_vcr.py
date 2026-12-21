from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import vcr
    import yaml
except ImportError:
    vcr = None
    yaml = None

from kestrel import http  # noqa: E402
from kestrel.data import (  # noqa: E402
    DataIntegrityError,
    fetch_binance,
    fetch_coinbase,
    fetch_hyperliquid,
    fetch_ohlcv,
    find_gaps,
)

CASSETTE_DIR = Path(__file__).resolve().parent / "cassettes"
FIXED_NOW = datetime(2026, 12, 20, 12, 0)


def _vcr(cassette_dir: Path = CASSETTE_DIR, *, match_body: bool = False):
    match_on = ["method", "scheme", "host", "port", "path", "query"]
    if match_body:
        match_on.append("body")
    return vcr.VCR(
        cassette_library_dir=str(cassette_dir),
        record_mode="none",
        match_on=match_on,
    )


def _write_cassette(tmp_dir: Path, name: str, interactions: list[dict]) -> Path:
    path = tmp_dir / name
    path.write_text(yaml.safe_dump({"interactions": interactions, "version": 1}, sort_keys=False))
    return path


def _interaction(uri: str, body: object, *, method: str = "GET", req_body: str | None = None, code: int = 200):
    return {
        "request": {
            "body": req_body,
            "headers": {},
            "method": method,
            "uri": uri,
        },
        "response": {
            "body": {"string": body if isinstance(body, str) else json.dumps(body)},
            "headers": {"Content-Type": ["application/json"]},
            "status": {"code": code, "message": "OK" if code == 200 else "Error"},
        },
    }


def _assert_valid_bars(test: unittest.TestCase, bars: list) -> None:
    test.assertTrue(bars)
    for b in bars:
        test.assertIsNone(b.ts.tzinfo)
        test.assertGreater(b.open, 0)
        test.assertGreater(b.high, 0)
        test.assertGreater(b.low, 0)
        test.assertGreater(b.close, 0)
        test.assertGreaterEqual(b.volume, 0)
        test.assertGreaterEqual(b.high, max(b.open, b.close))
        test.assertLessEqual(b.low, min(b.open, b.close))
    test.assertEqual([b.ts for b in bars], sorted({b.ts for b in bars}))


@unittest.skipUnless(
    vcr is not None and yaml is not None,
    "vcrpy not installed (optional dev dependency)",
)
class VcrExchangePayloadTests(unittest.TestCase):
    def setUp(self):
        self._pace = mock.patch.object(http, "_pace")
        self._sleep = mock.patch.object(http.time, "sleep")
        self._pace.start()
        self._sleep.start()

    def tearDown(self):
        self._sleep.stop()
        self._pace.stop()

    def test_coinbase_real_cassette(self):
        with _vcr().use_cassette("coinbase_btcusd_1d.yaml") as cass:
            bars = fetch_coinbase("BTC-USD", 86400, 10, now=FIXED_NOW)
        self.assertEqual(len(cass), 1)
        self.assertEqual(len(bars), 10)
        _assert_valid_bars(self, bars)
        self.assertEqual(bars[-1].ts, datetime(2026, 12, 19))

    def test_hyperliquid_real_cassette(self):
        with _vcr(match_body=True).use_cassette("hyperliquid_btc_1d.yaml") as cass:
            bars = fetch_hyperliquid("BTC", "1d", 5, now=FIXED_NOW)
        self.assertEqual(len(cass), 1)
        self.assertEqual(len(bars), 5)
        _assert_valid_bars(self, bars)
        self.assertEqual(bars[0].ts, datetime(2026, 12, 15))
        self.assertEqual(bars[-1].ts, datetime(2026, 12, 19))

    def test_binance_451_falls_back_to_coinbase_real_cassette(self):
        with _vcr().use_cassette("binance_451_fallback_coinbase.yaml") as cass:
            bars = fetch_ohlcv("BTCUSDT", "1d", 5, now=FIXED_NOW, source="auto")
        self.assertEqual(len(cass), 2)
        self.assertEqual(cass.responses[0]["status"]["code"], 451)
        self.assertEqual(cass.responses[1]["status"]["code"], 200)
        self.assertEqual(len(bars), 5)
        _assert_valid_bars(self, bars)

    def test_binance_paginated_real_cassette(self):
        with _vcr().use_cassette("binance_btcusdt_1d_paginated.yaml") as cass:
            bars = fetch_binance("BTCUSDT", "1d", 1005, now=datetime(2026, 12, 22, 0, 0))
        self.assertEqual(len(cass), 2)
        self.assertEqual(len(bars), 1005)
        _assert_valid_bars(self, bars)
        self.assertEqual(bars[0].ts, datetime(2024, 3, 22))
        self.assertEqual(bars[-1].ts, datetime(2026, 12, 21))

    def test_binance_429_retry_after_cassette(self):
        with _vcr().use_cassette("binance_429_then_ok.yaml") as cass:
            bars = fetch_binance("BTCUSDT", "1d", 2, now=datetime(2026, 12, 22, 0, 0))
        self.assertEqual(len(cass), 2)
        self.assertEqual(cass.play_count, 2)
        self.assertEqual(len(bars), 2)
        _assert_valid_bars(self, bars)

    def test_binance_unclosed_dropped_and_gap_detected(self):
        day1 = 1797638400000  # 2026-12-19 00:00Z
        day3 = day1 + 2 * 86400000  # 2026-12-21 00:00Z (day2 missing)
        day4 = day1 + 3 * 86400000  # unclosed at now=2026-12-22 12:00Z
        rows = [
            [day1, "100", "105", "99", "102", "10", day1 + 86399999],
            [day3, "102", "106", "101", "104", "11", day3 + 86399999],
            [day4, "104", "107", "103", "105", "1", day4 + 86399999],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_cassette(
                tmp_dir,
                "gap.yaml",
                [_interaction("https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=5", rows)],
            )
            with _vcr(tmp_dir).use_cassette("gap.yaml"):
                bars = fetch_binance("BTCUSDT", "1d", 5, now=datetime(2026, 12, 22, 12, 0))
        self.assertEqual(len(bars), 2)
        gaps = find_gaps(bars, "1d")
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]["missing_bars"], 1)

    def test_binance_unsorted_page_still_paginates_backwards(self):
        start = 1711497600000 - 1000 * 86400000
        all_rows = [
            [start + i * 86400000, "100", "105", "99", "102", "5", start + (i + 1) * 86400000 - 1]
            for i in range(1001)
        ]
        # Page 1 arrives newest-first so raw[0][0] is NOT the oldest bar.
        page1 = list(reversed(all_rows[1:]))
        page2 = [all_rows[0]]
        earliest_p1 = all_rows[1][0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_cassette(
                tmp_dir,
                "unsorted.yaml",
                [
                    _interaction(
                        "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=1000",
                        page1,
                    ),
                    _interaction(
                        f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=1&endTime={earliest_p1 - 1}",
                        page2,
                    ),
                ],
            )
            with _vcr(tmp_dir).use_cassette("unsorted.yaml") as cass:
                bars = fetch_binance("BTCUSDT", "1d", 1001, now=datetime(2026, 12, 25, 0, 0))
        self.assertEqual(len(cass), 2)
        self.assertEqual(len(bars), 1001)
        _assert_valid_bars(self, bars)

    def test_binance_rejects_error_object_and_malformed_rows(self):
        url = "https://api.binance.com/api/v3/klines?symbol=BAD&interval=1d&limit=2"
        day1 = 1797638400000
        bad_payloads = [
            ("error_dict", {"code": -1121, "msg": "Invalid symbol."}),
            ("short_row", [[day1, "100", "101"]]),
            ("inverted_ohlc", [[day1, "100", "98", "99", "100", "5", day1 + 86399999]]),
            ("nan_price", [[day1, "NaN", "101", "99", "100", "5", day1 + 86399999]]),
            ("neg_volume", [[day1, "100", "101", "99", "100", "-1", day1 + 86399999]]),
            ("zero_price", [[day1, "0", "101", "0", "100", "5", day1 + 86399999]]),
        ]
        for label, payload in bad_payloads:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                _write_cassette(tmp_dir, f"{label}.yaml", [_interaction(url, payload)])
                with _vcr(tmp_dir).use_cassette(f"{label}.yaml"), self.assertRaises(DataIntegrityError):
                    fetch_binance("BAD", "1d", 2, now=datetime(2026, 12, 25, 0, 0))

    def test_coinbase_rejects_error_object_and_malformed_rows(self):
        url = "https://api.exchange.coinbase.com/products/BAD-USD/candles?granularity=86400"
        day1 = 1797638400
        bad_payloads = [
            ("error_dict", {"message": "NotFound"}),
            ("short_row", [[day1, 99, 101]]),
            ("bad_ts", [[0, 99, 101, 100, 100, 5]]),
            ("high_below_open", [[day1, 99, 100, 102, 100, 5]]),
            ("neg_volume", [[day1, 99, 101, 100, 100, -5]]),
        ]
        for label, payload in bad_payloads:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                _write_cassette(tmp_dir, f"{label}.yaml", [_interaction(url, payload)])
                with _vcr(tmp_dir).use_cassette(f"{label}.yaml"), self.assertRaises(DataIntegrityError):
                    fetch_coinbase("BAD-USD", 86400, 2, now=datetime(2026, 12, 25, 0, 0))

    def test_hyperliquid_rejects_missing_timestamp_and_malformed_rows(self):
        url = "https://api.hyperliquid.xyz/info"
        day1 = 1797638400000
        bad_payloads = [
            ("non_dict_row", ["junk"]),
            ("missing_t", [{"T": day1 + 86399999, "o": "100", "h": "101", "l": "99", "c": "100", "v": "5"}]),
            ("missing_o", [{"t": day1, "T": day1 + 86399999, "h": "101", "l": "99", "c": "100", "v": "5"}]),
            ("inverted_ohlc", [{"t": day1, "T": day1 + 86399999, "o": "100", "h": "98", "l": "99", "c": "100", "v": "5"}]),
            ("inf_volume", [{"t": day1, "T": day1 + 86399999, "o": "100", "h": "101", "l": "99", "c": "100", "v": "Infinity"}]),
        ]
        for label, payload in bad_payloads:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                _write_cassette(tmp_dir, f"{label}.yaml", [_interaction(url, payload, method="POST")])
                with _vcr(tmp_dir).use_cassette(f"{label}.yaml"), self.assertRaises(DataIntegrityError):
                    fetch_hyperliquid("BTC", "1d", 2, now=datetime(2026, 12, 25, 0, 0))


if __name__ == "__main__":
    unittest.main()
