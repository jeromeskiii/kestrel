from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.config import (  # noqa: E402
    init_state,
    load_config,
    state_paths,
)
from kestrel.data import (  # noqa: E402
    Bar,
    DataError,
    DataIntegrityError,
    StaleDataError,
    _parse_ts,
    assess_freshness,
    fetch_binance,
    fetch_coinbase,
    filter_closed_bars,
    find_gaps,
    generate_synthetic,
    interval_seconds,
    load_csv,
    merge_bars,
    normalize_utc,
    save_bars_csv,
)
from kestrel.live_data import (  # noqa: E402
    load_data_status,
    prepare_data_for_cycle,
    refresh_market_data,
)


def daily_bars(start: datetime, closes: list[float]) -> list[Bar]:
    out = []
    for i, close in enumerate(closes):
        ts = start + timedelta(days=i)
        out.append(Bar(ts, close, close + 1, close - 1, close, 100.0))
    return out


def fresh_daily_bars(count: int = 120, now: datetime | None = None) -> list[Bar]:
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    last_open = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    start = last_open - timedelta(days=count - 1)
    base = generate_synthetic(count, seed=42)
    return [
        Bar(start + timedelta(days=i), b.open, b.high, b.low, b.close, b.volume)
        for i, b in enumerate(base)
    ]


class FakeResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def binance_kline(open_dt: datetime, close_price: float = 100.0, interval_sec: int = 86400) -> list:
    open_ms = int(open_dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
    close_ms = open_ms + interval_sec * 1000 - 1
    high = max(100.0, close_price) + 1.0
    low = max(0.01, min(100.0, close_price) - 1.0)
    return [
        open_ms,
        "100",
        str(high),
        str(low),
        str(close_price),
        "10",
        close_ms,
        "0",
        10,
        "0",
        "0",
        "0",
    ]


class UtcAndIntervalTests(unittest.TestCase):
    def test_interval_parsing(self):
        self.assertEqual(interval_seconds("1m"), 60)
        self.assertEqual(interval_seconds("15m"), 900)
        self.assertEqual(interval_seconds("1h"), 3600)
        self.assertEqual(interval_seconds("6h"), 21600)
        self.assertEqual(interval_seconds("1d"), 86400)
        with self.assertRaises(ValueError):
            interval_seconds("10x")

    def test_utc_normalization(self):
        aware = datetime(2026, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=2)))
        self.assertEqual(normalize_utc(aware), datetime(2025, 12, 31, 22, 0))
        self.assertEqual(_parse_ts("2026-01-01T00:00:00Z"), datetime(2026, 1, 1, 0, 0))
        self.assertEqual(_parse_ts("2026-01-01T02:00:00+02:00"), datetime(2026, 1, 1, 0, 0))

    def test_load_csv_normalizes_timezone_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bars.csv"
            path.write_text(
                "timestamp,open,high,low,close,volume\n"
                "2026-01-01T02:00:00+02:00,1,2,0.5,1.5,10\n"
                "2026-01-02T00:00:00Z,2,3,1,2.5,11\n"
                "2026-01-03 00:00:00,3,4,2,3.5,12\n"
            )
            bars = load_csv(path)
            self.assertEqual(bars[0].ts, datetime(2026, 1, 1, 0, 0))
            self.assertEqual(bars[1].ts, datetime(2026, 1, 2, 0, 0))
            self.assertEqual(bars[2].ts, datetime(2026, 1, 3, 0, 0))

    def test_save_csv_writes_utc(self):
        bar = Bar(
            datetime(2026, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=2))),
            1,
            2,
            0.5,
            1.5,
            10,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            save_bars_csv([bar], path)
            self.assertIn("2025-12-31 22:00:00", path.read_text())


class ClosedAndFetchTests(unittest.TestCase):
    def test_filter_closed_bars_drops_current_candle(self):
        bars = daily_bars(datetime(2026, 1, 1), [100, 101])
        now = datetime(2026, 1, 2, 12, 0)
        closed = filter_closed_bars(bars, "1d", now=now)
        self.assertEqual([b.ts for b in closed], [datetime(2026, 1, 1)])

    def test_fetch_binance_filters_unclosed_and_returns_utc(self):
        now = datetime(2026, 1, 2, 12, 0)
        payload = [
            binance_kline(datetime(2026, 1, 1), 101.0),
            binance_kline(datetime(2026, 1, 2), 102.0),
        ]
        with mock.patch(
            "kestrel.data.urllib.request.urlopen",
            return_value=FakeResponse(payload),
        ) as m:
            bars = fetch_binance("btcusdt", "1d", 10, now=now)
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].ts, datetime(2026, 1, 1))
        self.assertEqual(bars[0].close, 101.0)
        url = m.call_args.args[0]
        self.assertIn("symbol=BTCUSDT", url)
        self.assertIn("interval=1d", url)
        self.assertIn("limit=10", url)

    def test_fetch_binance_paginates_past_1000(self):
        now = datetime(2035, 1, 1)
        start = datetime(2026, 1, 1)
        all_rows = [
            binance_kline(start + timedelta(days=i), 100 + i) for i in range(2500)
        ]
        first_open_ms = int(start.replace(tzinfo=timezone.utc).timestamp() * 1000)

        def fake_urlopen(url, timeout=20):
            query = parse_qs(urlparse(url).query)
            want = int(query["limit"][0])
            end_ms = (
                int(query["endTime"][0])
                if "endTime" in query
                else all_rows[-1][0]
            )
            eligible = [r for r in all_rows if r[0] <= end_ms]
            return FakeResponse(eligible[-want:])

        with mock.patch("kestrel.data.urllib.request.urlopen", side_effect=fake_urlopen) as m:
            bars = fetch_binance("BTCUSDT", "1d", 1500, now=now)
        self.assertEqual(len(bars), 1500)
        self.assertEqual(m.call_count, 2)
        second_url = m.call_args_list[1].args[0]
        second_q = parse_qs(urlparse(second_url).query)
        expected_end = first_open_ms + 1500 * 86400000 - 1
        self.assertEqual(int(second_q["endTime"][0]), expected_end)
        self.assertEqual(len({b.ts for b in bars}), 1500)
        self.assertEqual(bars, sorted(bars, key=lambda b: b.ts))
        self.assertEqual(bars[-1].ts, start + timedelta(days=2499))

    def test_fetch_binance_backfills_when_newest_bar_unclosed(self):
        now = datetime(2026, 2, 9, 12, 0)
        start = datetime(2026, 1, 1)
        all_rows = [
            binance_kline(start + timedelta(days=i), 100 + i) for i in range(40)
        ]

        def fake_urlopen(url, timeout=20):
            query = parse_qs(urlparse(url).query)
            want = int(query["limit"][0])
            end_ms = (
                int(query["endTime"][0])
                if "endTime" in query
                else all_rows[-1][0]
            )
            eligible = [r for r in all_rows if r[0] <= end_ms]
            return FakeResponse(eligible[-want:])

        with mock.patch("kestrel.data.urllib.request.urlopen", side_effect=fake_urlopen):
            bars = fetch_binance("BTCUSDT", "1d", 20, now=now)
        self.assertEqual(len(bars), 20)
        self.assertEqual(bars[-1].ts, datetime(2026, 2, 8))
        self.assertEqual(bars[0].ts, datetime(2026, 1, 20))

    def test_fetch_coinbase_filters_unclosed(self):
        now = datetime(2026, 1, 2, 12, 0)
        day1 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        day2 = int(datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp())
        rows = [
            [day1, 99, 102, 100, 101, 10],
            [day2, 100, 103, 101, 102, 11],
        ]
        with mock.patch(
            "kestrel.data.urllib.request.urlopen",
            return_value=FakeResponse(rows),
        ):
            bars = fetch_coinbase("BTC-USD", 86400, 10, now=now)
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].ts, datetime(2026, 1, 1))
        self.assertEqual(bars[0].open, 100.0)
        self.assertEqual(bars[0].close, 101.0)


class MergeGapFreshnessTests(unittest.TestCase):
    def test_merge_dedupes_replaces_and_sorts(self):
        existing = daily_bars(datetime(2026, 1, 1), [100, 101])
        incoming = daily_bars(datetime(2026, 1, 2), [155, 103])
        merged, report = merge_bars(existing, incoming)
        self.assertEqual([b.ts for b in merged], [
            datetime(2026, 1, 1),
            datetime(2026, 1, 2),
            datetime(2026, 1, 3),
        ])
        self.assertEqual(report["added"], 1)
        self.assertEqual(report["duplicates"], 1)
        self.assertEqual(report["updated"], 1)
        self.assertEqual(report["total"], 3)
        self.assertEqual(merged[1].close, 155)

    def test_find_gaps_and_tolerance(self):
        bars = daily_bars(datetime(2026, 1, 1), [100, 101, 102])
        bars.append(Bar(datetime(2026, 1, 5), 103, 104, 102, 103, 100))
        gaps = find_gaps(bars, "1d")
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]["missing_bars"], 1)
        self.assertEqual(find_gaps(bars, "1d", tolerance_bars=1), [])
        self.assertEqual(find_gaps(daily_bars(datetime(2026, 1, 1), [1, 2, 3]), "1d"), [])

    def test_assess_freshness_fresh_stale_and_unclosed(self):
        bars = daily_bars(datetime(2026, 1, 1), [100, 101])
        fresh = assess_freshness(bars, "1d", 2, now=datetime(2026, 1, 3, 12, 0))
        self.assertTrue(fresh["fresh"])
        stale = assess_freshness(bars, "1d", 1, now=datetime(2026, 1, 4, 12, 0))
        self.assertFalse(stale["fresh"])
        self.assertIn("stale", stale["reason"])
        unclosed = assess_freshness(bars, "1d", 2, now=datetime(2026, 1, 2, 12, 0))
        self.assertFalse(unclosed["fresh"])
        self.assertIn("not closed", unclosed["reason"])
        self.assertFalse(assess_freshness([], "1d", 2)["fresh"])


class RefreshTests(unittest.TestCase):
    def _state(self, tmp, bars, *, source="binance", overrides=None, save_csv=True):
        data_path = Path(tmp) / "bars.csv"
        if save_csv:
            save_bars_csv(bars, data_path)
        state_dir = Path(tmp) / "state"
        init_state(
            state_dir,
            data_path,
            data_source=source,
            data_overrides=overrides or {},
        )
        return state_dir, load_config(state_dir), data_path

    def test_refresh_merges_closed_bars_dedupes_and_writes_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = daily_bars(datetime(2026, 1, 1), [100, 101, 102])
            state_dir, cfg, data_path = self._state(tmp, existing)
            now = datetime(2026, 1, 6, 12, 0)
            fetched = (
                daily_bars(datetime(2026, 1, 3), [155])
                + daily_bars(datetime(2026, 1, 4), [104])
                + daily_bars(datetime(2026, 1, 5), [105])
                + daily_bars(datetime(2026, 1, 6), [106])  # unclosed at now
            )
            calls = []

            def fetch_fn(symbol, interval, limit, *, closed_only, now):
                calls.append(
                    {
                        "symbol": symbol,
                        "interval": interval,
                        "limit": limit,
                        "closed_only": closed_only,
                        "now": now,
                    }
                )
                return fetched

            report = refresh_market_data(state_dir, cfg, now=now, fetch_fn=fetch_fn)
            self.assertTrue(report["ok"])
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0]["closed_only"])
            self.assertEqual(calls[0]["now"], now)
            self.assertEqual(calls[0]["limit"], 5)
            self.assertEqual(report["fetched"], 4)
            self.assertEqual(report["dropped_unclosed"], 1)
            self.assertEqual(report["duplicates"], 1)
            self.assertEqual(report["added"], 2)
            self.assertEqual(report["bars"], 5)
            self.assertEqual(report["gaps"], [])
            self.assertTrue(report["freshness"]["fresh"])
            reloaded = load_csv(data_path)
            self.assertEqual(len(reloaded), 5)
            self.assertEqual(reloaded[2].close, 155)
            self.assertEqual(reloaded, sorted(reloaded, key=lambda b: b.ts))
            status = load_data_status(state_dir)
            self.assertTrue(status["ok"])
            self.assertEqual(status["bars"], 5)

    def test_refresh_rejects_gap_after_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = daily_bars(datetime(2026, 1, 1), [100, 101])
            state_dir, cfg, _ = self._state(tmp, existing)
            now = datetime(2026, 1, 5, 12, 0)
            fetched = daily_bars(datetime(2026, 1, 4), [104])

            def fetch_fn(*_args, **_kwargs):
                return fetched

            with self.assertRaises(DataIntegrityError) as ctx:
                refresh_market_data(state_dir, cfg, now=now, fetch_fn=fetch_fn)
            self.assertIn("gap", str(ctx.exception))
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])
            self.assertEqual(len(status["gaps"]), 1)
            self.assertEqual(status["gaps"][0]["missing_bars"], 1)

    def test_refresh_fails_closed_when_fetched_data_still_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = daily_bars(datetime(2026, 1, 1), [100, 101])
            state_dir, cfg, _ = self._state(tmp, existing)
            now = datetime(2026, 1, 10, 12, 0)

            def fetch_fn(*_args, **_kwargs):
                return daily_bars(datetime(2026, 1, 2), [102])

            with self.assertRaises(StaleDataError) as ctx:
                refresh_market_data(state_dir, cfg, now=now, fetch_fn=fetch_fn)
            self.assertIn("stale", str(ctx.exception))
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])
            self.assertFalse(status["freshness"]["fresh"])

    def test_refresh_fetch_failure_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = daily_bars(datetime(2026, 1, 1), [100, 101])
            state_dir, cfg, _ = self._state(tmp, existing)

            def fetch_fn(*_args, **_kwargs):
                raise RuntimeError("network down")

            with self.assertRaises(DataError) as ctx:
                refresh_market_data(
                    state_dir,
                    cfg,
                    now=datetime(2026, 1, 4, 12, 0),
                    fetch_fn=fetch_fn,
                )
            self.assertIn("fetch failed", str(ctx.exception))
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])
            self.assertIn("fetch failed", status["error"])

    def test_refresh_initial_fetch_uses_fetch_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, data_path = self._state(
                tmp,
                [],
                overrides={"fetch_limit": 50, "refresh_enabled": True},
                save_csv=False,
            )
            now = datetime(2026, 1, 4, 12, 0)
            fetched = daily_bars(datetime(2026, 1, 1), [100, 101, 102])
            limits = []

            def fetch_fn(symbol, interval, limit, *, closed_only, now):
                limits.append(limit)
                return fetched

            report = refresh_market_data(state_dir, cfg, now=now, fetch_fn=fetch_fn)
            self.assertTrue(report["ok"])
            self.assertEqual(limits, [50])
            self.assertEqual(report["added"], 3)
            self.assertTrue(data_path.exists())
            self.assertEqual(len(load_csv(data_path)), 3)

    def test_refresh_rejects_synthetic_source_without_fetch_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = daily_bars(datetime(2026, 1, 1), [100, 101])
            state_dir, cfg, _ = self._state(tmp, existing, source="synthetic")
            with self.assertRaises(DataError) as ctx:
                refresh_market_data(state_dir, cfg, now=datetime(2026, 1, 3, 12, 0))
            self.assertIn("cannot refresh data", str(ctx.exception))


class PrepareDataTests(unittest.TestCase):
    def _state(self, tmp, bars, *, source, overrides=None):
        data_path = Path(tmp) / "bars.csv"
        save_bars_csv(bars, data_path)
        state_dir = Path(tmp) / "state"
        init_state(
            state_dir,
            data_path,
            data_source=source,
            data_overrides=overrides or {},
        )
        return state_dir, load_config(state_dir)

    def test_synthetic_skips_live_gate_even_when_old(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = daily_bars(datetime(2020, 1, 1), [100, 101, 102])
            state_dir, cfg = self._state(tmp, old, source="synthetic")
            result = prepare_data_for_cycle(
                state_dir, cfg, now=datetime(2026, 12, 17, 0, 0)
            )
            self.assertTrue(result["report"]["skipped"])
            self.assertEqual(len(result["bars"]), 3)
            self.assertIsNone(load_data_status(state_dir))

    def test_static_file_stale_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = daily_bars(datetime(2020, 1, 1), [100, 101, 102])
            state_dir, cfg = self._state(tmp, old, source="file")
            with self.assertRaises(StaleDataError):
                prepare_data_for_cycle(
                    state_dir, cfg, now=datetime(2026, 1, 1, 12, 0)
                )
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])
            self.assertFalse(status["freshness"]["fresh"])

    def test_static_file_fresh_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars = daily_bars(datetime(2026, 1, 1), [100, 101, 102, 103, 104])
            state_dir, cfg = self._state(tmp, bars, source="file")
            result = prepare_data_for_cycle(
                state_dir, cfg, now=datetime(2026, 1, 6, 12, 0)
            )
            self.assertTrue(result["report"]["ok"])
            self.assertTrue(result["report"]["freshness"]["fresh"])
            self.assertEqual(len(result["bars"]), 5)
            self.assertTrue(load_data_status(state_dir)["ok"])

    def test_static_file_gap_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars = daily_bars(datetime(2026, 1, 1), [100, 101])
            bars.append(Bar(datetime(2026, 1, 4), 103, 104, 102, 103, 100))
            state_dir, cfg = self._state(tmp, bars, source="file")
            with self.assertRaises(DataIntegrityError):
                prepare_data_for_cycle(
                    state_dir, cfg, now=datetime(2026, 1, 6, 12, 0)
                )
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])
            self.assertEqual(len(status["gaps"]), 1)

    def test_live_refresh_path_uses_fetched_closed_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = daily_bars(datetime(2026, 1, 1), [100, 101])
            state_dir, cfg = self._state(
                tmp,
                existing,
                source="binance",
                overrides={"refresh_enabled": True},
            )
            now = datetime(2026, 1, 4, 12, 0)
            fetched = (
                daily_bars(datetime(2026, 1, 2), [111])
                + daily_bars(datetime(2026, 1, 3), [103])
                + daily_bars(datetime(2026, 1, 4), [104])  # unclosed
            )

            def fetch_fn(*_args, **_kwargs):
                return fetched

            result = prepare_data_for_cycle(
                state_dir, cfg, now=now, fetch_fn=fetch_fn
            )
            self.assertTrue(result["report"]["ok"])
            self.assertEqual(result["report"]["added"], 1)
            self.assertEqual(result["report"]["duplicates"], 1)
            self.assertEqual(result["report"]["dropped_unclosed"], 1)
            self.assertEqual(len(result["bars"]), 3)


class LiveDataCliTests(unittest.TestCase):
    def _old_csv(self, tmp, count=120):
        path = Path(tmp) / "old.csv"
        save_bars_csv(generate_synthetic(count, seed=3), path)
        return path

    def test_init_file_source_and_serve_fails_closed_on_stale_csv(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = self._old_csv(tmp)
            state_dir = Path(tmp) / "state"
            with redirect_stdout(io.StringIO()):
                rc = cli_main(
                    ["init", "--state", str(state_dir), "--data", str(csv_path)]
                )
            self.assertEqual(rc, 0)
            cfg = load_config(state_dir)
            self.assertEqual(cfg["data"]["source"], "file")

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["serve", "--state", str(state_dir), "--once"])
            self.assertEqual(rc, 1)
            text = out.getvalue()
            self.assertIn("stale data", text)
            self.assertNotIn("=== serve cycle", text)
            self.assertFalse(state_paths(state_dir)["ledger"].exists())
            self.assertFalse(state_paths(state_dir)["history"].exists())
            self.assertFalse(state_paths(state_dir)["execution"].exists())
            status = load_data_status(state_dir)
            self.assertFalse(status["ok"])

    def test_serve_with_fresh_file_succeeds_and_records_status(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = fresh_daily_bars(600)
            csv_path = Path(tmp) / "fresh.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            with redirect_stdout(io.StringIO()):
                rc = cli_main(
                    ["init", "--state", str(state_dir), "--data", str(csv_path)]
                )
            self.assertEqual(rc, 0)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["serve", "--state", str(state_dir), "--once"])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("startup data:", out.getvalue())
            status = load_data_status(state_dir)
            self.assertTrue(status["ok"])
            self.assertTrue(status["freshness"]["fresh"])
            self.assertTrue(state_paths(state_dir)["live_state"].exists())

    def test_init_refresh_flags_write_config(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = fresh_daily_bars(120)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            with redirect_stdout(io.StringIO()):
                rc = cli_main(
                    [
                        "init",
                        "--state",
                        str(state_dir),
                        "--data",
                        str(csv_path),
                        "--source",
                        "binance",
                        "--symbol",
                        "ETHUSDT",
                        "--interval",
                        "1h",
                        "--refresh",
                        "--max-staleness-bars",
                        "3",
                    ]
                )
            self.assertEqual(rc, 0)
            cfg = load_config(state_dir)
            data = cfg["data"]
            self.assertEqual(data["source"], "binance")
            self.assertEqual(data["symbol"], "ETHUSDT")
            self.assertEqual(data["interval"], "1h")
            self.assertTrue(data["refresh_enabled"])
            self.assertEqual(data["max_staleness_bars"], 3.0)

    def test_refresh_cli_fetches_closed_bars_and_dedupes(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = fresh_daily_bars(5)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(
                state_dir,
                csv_path,
                data_source="binance",
                data_overrides={"refresh_enabled": True},
            )
            last_open = bars[-1].ts
            unclosed = Bar(
                last_open + timedelta(days=1),
                100,
                101,
                99,
                100.5,
                50,
            )
            with mock.patch(
                "kestrel.data.fetch_ohlcv", return_value=list(bars) + [unclosed]
            ) as fetch_mock:
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = cli_main(["refresh", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0, out.getvalue())
            report = json.loads(out.getvalue())
            self.assertTrue(report["ok"])
            self.assertEqual(report["dropped_unclosed"], 1)
            self.assertEqual(report["duplicates"], 5)
            self.assertEqual(report["added"], 0)
            self.assertEqual(report["bars"], 5)
            self.assertTrue(fetch_mock.called)
            kwargs = fetch_mock.call_args.kwargs
            self.assertTrue(kwargs["closed_only"])
            self.assertEqual(kwargs["source"], "binance")
            self.assertTrue(load_data_status(state_dir)["ok"])

    def test_serve_refresh_flag_fetches_before_cycle(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            bars = fresh_daily_bars(600)
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(bars, csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path)
            with mock.patch(
                "kestrel.data.fetch_ohlcv", return_value=list(bars)
            ) as fetch_mock:
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = cli_main(
                        ["serve", "--state", str(state_dir), "--once", "--refresh"]
                    )
            self.assertEqual(rc, 0, out.getvalue())
            text = out.getvalue()
            self.assertIn("startup data:", text)
            self.assertIn("fresh=True", text)
            self.assertEqual(fetch_mock.call_count, 1)
            kwargs = fetch_mock.call_args.kwargs
            self.assertTrue(kwargs["closed_only"])
            self.assertEqual(kwargs["source"], "binance")
            status = load_data_status(state_dir)
            self.assertTrue(status["ok"])
            self.assertEqual(status["source"], "binance")

    def test_fetch_cli_uses_closed_only(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "fetched.csv"
            bars = daily_bars(datetime(2026, 1, 1), [100, 101, 102])
            with mock.patch("kestrel.cli.fetch_ohlcv", return_value=bars) as m:
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = cli_main(
                        [
                            "fetch",
                            "BTCUSDT",
                            "--interval",
                            "1d",
                            "--limit",
                            "1500",
                            "--out",
                            str(out_path),
                        ]
                    )
            self.assertEqual(rc, 0, out.getvalue())
            args, kwargs = m.call_args
            self.assertEqual(args[:3], ("BTCUSDT", "1d", 1500))
            self.assertTrue(kwargs["closed_only"])
            self.assertEqual(kwargs["source"], "auto")
            self.assertTrue(out_path.exists())
            self.assertEqual(len(load_csv(out_path)), 3)


if __name__ == "__main__":
    unittest.main()
