from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel import wallet  # noqa: E402


def _fill(**overrides):
    base = {
        "coin": "BTC",
        "px": 100.0,
        "sz": 1.0,
        "time": 1_700_000_000_000,
        "side": "B",
        "dir": "Open Long",
        "closedPnl": 0.0,
        "fee": 0.1,
        "crossed": False,
        "startPosition": 0.0,
        "tid": 1,
        "oid": 1,
        "hash": "h",
        "twapId": None,
        "source": "fill",
        "notional": 100.0,
        "is_spot": False,
        "entry_direction": 1,
    }
    base.update(overrides)
    return base


class EpisodeTests(unittest.TestCase):
    def test_round_trip_episode_and_skill(self):
        fills = [
            _fill(time=1000, px=100.0, sz=2.0, side="B", dir="Open Long",
                  startPosition=0.0, tid=1, notional=200.0),
            _fill(time=2000, px=110.0, sz=2.0, side="A", dir="Close Long",
                  closedPnl=20.0, fee=0.2, crossed=True, startPosition=2.0,
                  tid=2, notional=220.0, entry_direction=0),
        ]
        closed, opened, mismatches = wallet.reconstruct_episodes(fills)
        self.assertEqual(len(closed), 1)
        self.assertEqual(len(opened), 0)
        self.assertEqual(mismatches, 0)
        ep = closed[0]
        self.assertEqual(ep["side"], "long")
        self.assertEqual(ep["kind"], "perp")
        self.assertAlmostEqual(ep["pnl"], 20.0, places=5)
        self.assertAlmostEqual(ep["fees"], 0.3, places=5)
        self.assertAlmostEqual(ep["net"], 19.7, places=5)
        self.assertAlmostEqual(ep["hold_hours"], 1000 / 3_600_000, places=6)

        skill = wallet.analyze_skill(closed, 0)
        self.assertEqual(skill["n_closed_trades"], 1)
        self.assertEqual(skill["win_rate_pct"], 100.0)
        self.assertAlmostEqual(skill["net_pnl_usd"], 19.7, places=5)
        self.assertEqual(skill["profit_factor"], float("inf"))

    def test_flip_splits_two_episodes(self):
        fills = [
            _fill(time=1000, px=100.0, sz=1.0, side="B", dir="Open Long",
                  startPosition=0.0, tid=1),
            _fill(time=2000, px=110.0, sz=2.0, side="A", dir="Long > Short",
                  closedPnl=10.0, fee=0.2, startPosition=1.0, tid=2,
                  notional=220.0, entry_direction=-1),
            _fill(time=3000, px=100.0, sz=2.0, side="B", dir="Short > Long",
                  closedPnl=10.0, fee=0.1, startPosition=-1.0, tid=3,
                  notional=200.0, entry_direction=1),
            _fill(time=4000, px=95.0, sz=1.0, side="A", dir="Close Long",
                  closedPnl=-5.0, fee=0.1, startPosition=1.0, tid=4,
                  notional=95.0, entry_direction=0),
        ]
        closed, opened, _ = wallet.reconstruct_episodes(fills)
        self.assertEqual(len(closed), 3)
        self.assertEqual([e["side"] for e in closed], ["long", "short", "long"])
        self.assertEqual(len(opened), 0)

    def test_long_short_skill_test_uses_t_distribution(self):
        p = wallet._student_t_two_sided_p(2.0, 30)
        self.assertIsNotNone(p)
        self.assertGreater(p, 0.04)
        self.assertLess(p, 0.06)
        self.assertAlmostEqual(wallet._normal_two_sided_p(0.0), 1.0)


class TimingTests(unittest.TestCase):
    def test_aggregate_timing_momentum(self):
        interval = 900_000
        # rising closes; long entry should align at every lookback
        candles = [(i * interval, 100.0 + i) for i in range(10)]
        entry = _fill(time=5 * interval + 1, coin="BTC", entry_direction=1)
        out = wallet.aggregate_entry_timing(
            [entry],
            {"BTC": candles},
            interval_ms=interval,
            lookbacks=[("15m", interval), ("1h", 4 * interval)],
        )
        for label in ("15m", "1h"):
            row = out["by_lookback"][label]
            self.assertEqual(row["n"], 1)
            self.assertEqual(row["aligned_pct"], 100.0)

    def test_latency_alignment_uses_binance_1s(self):
        base_ms = 1_700_000_000_000
        times = [base_ms + i * 1000 for i in range(30)]
        closes = [100.0 + i * 0.1 for i in range(30)]
        fills = [
            _fill(time=times[20], entry_direction=1, coin="BTC"),
            _fill(time=times[21], entry_direction=-1, coin="BTC", tid=2),
        ]
        out = wallet.latency_alignment(
            fills,
            lambda symbol, date: (times, closes),
            latency_days=1,
        )
        row = out["by_lookback"]["10s"]
        self.assertEqual(row["n"], 2)
        self.assertEqual(row["aligned_pct"], 50.0)

    def test_latency_dedupes_same_timestamp(self):
        base_ms = 1_700_000_000_000
        times = [base_ms + i * 1000 for i in range(30)]
        closes = [100.0 + i for i in range(30)]
        fills = [
            _fill(time=times[20], entry_direction=1, tid=1),
            _fill(time=times[20], entry_direction=1, tid=2),
        ]
        out = wallet.latency_alignment(
            fills,
            lambda symbol, date: (times, closes),
            latency_days=1,
        )
        self.assertEqual(out["n_entries"], 1)
        self.assertEqual(out["by_lookback"]["10s"]["n"], 1)


class ReportTests(unittest.TestCase):
    def test_binance_1s_parser_handles_microseconds(self):
        import io
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "BTCUSDT-1s-2026-12-16.csv",
                "close_time,open,high,low,close,volume\n"
                "1797379200000000,1,1,1,100.5,1\n"
                "1797379201000000,1,1,1,101.0,1\n",
            )
        times, closes = wallet._parse_binance_1s_zip(buf.getvalue())
        self.assertEqual(times[0], 1797379200000)
        self.assertEqual(closes, [100.5, 101.0])

    def test_analyze_wallet_writes_outputs_with_mocked_data(self):
        base_ms = 1_700_000_000_000
        fills = [
            _fill(time=base_ms, px=100.0, sz=1.0, side="B", dir="Open Long",
                  startPosition=0.0, tid=1, notional=100.0),
            _fill(time=base_ms + 3_600_000, px=110.0, sz=1.0, side="A",
                  dir="Close Long", closedPnl=10.0, fee=0.1, crossed=True,
                  startPosition=1.0, tid=2, notional=110.0, entry_direction=0),
        ]
        funding = [{"time": base_ms, "coin": "BTC", "usdc": -0.01, "szi": 1.0, "fundingRate": 0.0}]
        account = {
            "clearinghouse": {"marginSummary": {"accountValue": "1000"},
                              "assetPositions": []},
            "spot": {"balances": []},
            "open_orders": [],
            "portfolio": [],
        }
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(wallet, "fetch_fills", return_value=(fills, False)), \
                mock.patch.object(wallet, "fetch_funding", return_value=funding), \
                mock.patch.object(wallet, "fetch_account", return_value=account), \
                mock.patch.object(wallet, "fetch_candles", return_value=[]), \
                mock.patch.object(wallet, "fetch_binance_1s", return_value=None), \
                mock.patch.object(wallet, "fetch_btc_daily_rv", return_value={}):
            result = wallet.analyze_wallet(
                "0x" + "1" * 40,
                days=30,
                cache_dir=Path(d) / "cache",
                out_dir=Path(d) / "out",
                timing=True,
                latency=True,
            )
            report = Path(result["paths"]["report"]).read_text()
            metrics = json.loads(Path(result["paths"]["metrics"]).read_text())
            charts = Path(result["paths"]["charts"]).read_text()
        self.assertIn("Hyperliquid wallet analysis", report)
        self.assertIn("Skill or luck", report)
        self.assertNotIn("$$", report)
        self.assertEqual(metrics["skill"]["n_closed_trades"], 1)
        self.assertTrue(charts.startswith("<svg"))
        self.assertIn("Cumulative realized PnL", charts)

    def test_cli_parser_has_wallet_command(self):
        from kestrel.cli import build_parser
        args = build_parser().parse_args(["wallet", "0xabc", "--days", "7", "--no-latency"])
        self.assertEqual(args.command, "wallet")
        self.assertEqual(args.address, "0xabc")
        self.assertEqual(args.days, 7)
        self.assertTrue(args.no_latency)


if __name__ == "__main__":
    unittest.main()
