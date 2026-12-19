import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kestrel.cli import cmd_funding
from kestrel.config import init_state
from kestrel.data import Bar, save_bars_csv
from kestrel.funding import (
    FUNDING_ARMS,
    aggregate_daily_funding,
    fetch_hyperliquid_funding,
    funding_for_bars,
    load_daily_funding,
    run_funding_research,
    simulate_funding_carry,
    summarize_returns,
    trailing_means,
    write_daily_funding,
)

COSTS = {"fee_bps": 4.5, "slippage_bps": 5.0}


def make_bars(n=10, start=datetime(2023, 1, 1), price=100.0):
    return [
        Bar(
            ts=start + timedelta(days=i),
            open=price,
            high=price,
            low=price,
            close=price,
            volume=0.0,
        )
        for i in range(n)
    ]


class FundingTests(unittest.TestCase):
    def test_aggregate_daily_funding_and_csv_roundtrip(self):
        day1 = datetime(2023, 5, 12, tzinfo=timezone.utc)
        t0 = int(day1.timestamp() * 1000)
        rows = [
            {"time": t0, "fundingRate": 0.0001},  # 1 bps
            {"time": t0 + 3600 * 1000, "fundingRate": 0.0002},  # 2 bps
            {"time": t0 + 86400 * 1000, "fundingRate": -0.00005},  # -0.5 bps
        ]
        daily = aggregate_daily_funding(rows)
        self.assertEqual(daily, {"2023-05-12": 3.0, "2023-05-13": -0.5})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "funding.csv"
            write_daily_funding(daily, path)
            loaded = load_daily_funding(path)
        self.assertEqual(loaded, daily)

    def test_fetch_paginates_and_dedupes(self):
        t0 = 1683849600000

        class FakeResp:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(self.payload).encode()

        page1 = [
            {"time": t0 + i * 3600000, "fundingRate": 0.0001} for i in range(500)
        ]
        page2 = [
            {"time": t0 + (500 + i) * 3600000, "fundingRate": 0.0002}
            for i in range(2)
        ]
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode()))
            return FakeResp(page1 if len(calls) == 1 else page2)

        with mock.patch("kestrel.funding.urllib.request.urlopen", side_effect=fake_urlopen), \
                mock.patch("kestrel.funding.time.sleep"):
            rows = fetch_hyperliquid_funding("BTC", t0, t0 + 600 * 3600000)
        self.assertEqual(len(rows), 502)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["startTime"], page1[-1]["time"] + 1)
        self.assertEqual(rows[0]["fundingRate"], 0.0001)
        self.assertEqual(rows[-1]["fundingRate"], 0.0002)

    def test_alignment_and_trailing_means(self):
        bars = make_bars(6)
        daily = {f"2023-01-0{i + 1}": float(i + 1) for i in range(5)}
        aligned = funding_for_bars(bars, daily)
        self.assertEqual(aligned[:5], [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertIsNone(aligned[5])
        trail = trailing_means(aligned, 2)
        self.assertIsNone(trail[0])
        self.assertEqual(trail[1], 1.5)
        self.assertEqual(trail[4], 4.5)
        self.assertIsNone(trail[5])

    def test_naked_and_delta_neutral_cost_accounting(self):
        bars = make_bars(6)
        daily = {f"2023-01-0{i + 1}": 2.0 for i in range(6)}
        funding = funding_for_bars(bars, daily)

        naked = simulate_funding_carry(
            bars, funding, "always_short", COSTS, lookback=2, delta_neutral=False
        )
        self.assertEqual(len(naked["daily"]), 4)  # bars 2..5
        self.assertAlmostEqual(sum(d["net_bps"] for d in naked["daily"]), 8.0 - 19.0)
        self.assertEqual(len(naked["episodes"]), 1)
        self.assertAlmostEqual(naked["episodes"][0]["cost_bps"], 19.0)

        neutral = simulate_funding_carry(
            bars, funding, "always_short", COSTS, lookback=2, delta_neutral=True
        )
        self.assertTrue(all(d["price_bps"] == 0.0 for d in neutral["daily"]))
        self.assertAlmostEqual(
            sum(d["net_bps"] for d in neutral["daily"]), 8.0 - 38.0
        )
        self.assertAlmostEqual(neutral["episodes"][0]["cost_bps"], 38.0)

    def test_signal_does_not_use_future_funding(self):
        bars = make_bars(10)
        base_daily = {f"2023-01-{i + 1:02d}": 2.0 for i in range(10)}
        funding = funding_for_bars(bars, base_daily)
        mutated = list(funding)
        for i in range(6, 10):
            mutated[i] = -50.0
        base = simulate_funding_carry(bars, funding, "carry_sign", COSTS, lookback=2)
        alt = simulate_funding_carry(bars, mutated, "carry_sign", COSTS, lookback=2)
        base_by_idx = {d["idx"]: d for d in base["daily"]}
        alt_by_idx = {d["idx"]: d for d in alt["daily"]}
        for idx in base_by_idx:
            if idx <= 5:
                self.assertEqual(base_by_idx[idx], alt_by_idx[idx])

    def test_summarize_returns_edge_cases(self):
        empty = summarize_returns([], n_boot=10, seed=1)
        self.assertEqual(empty["days"], 0)
        one = summarize_returns([5.0], n_boot=10, seed=1)
        self.assertEqual(one["days"], 1)
        self.assertEqual(one["sharpe"], 0.0)

    def test_research_pipeline_pools_equal_weight(self):
        bars = make_bars(200, start=datetime(2023, 1, 1))
        daily = {
            (datetime(2023, 1, 1) + timedelta(days=i)).strftime("%Y-%m-%d"): 2.0
            for i in range(200)
        }
        res = run_funding_research(
            [("a", bars, daily), ("b", bars, daily)],
            COSTS,
            lookback=7,
            n_folds=2,
            cost_multiples=(1.0,),
            n_boot=20,
            seed=7,
        )
        self.assertEqual([a["name"] for a in res["assets"]], ["a", "b"])
        self.assertIn("dn_always", res["pooled_equal_weight"]["1x"])
        for arm in FUNDING_ARMS:
            self.assertIn(arm, res["assets"][0]["arms"])

    def test_cmd_funding_json_text_read_only(self):
        bars = make_bars(400, start=datetime(2020, 1, 1))
        daily = {
            (datetime(2020, 1, 1) + timedelta(days=i)).strftime("%Y-%m-%d"): 2.0
            for i in range(400)
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            bars_path = p / "bars.csv"
            funding_path = p / "funding.csv"
            save_bars_csv(bars, bars_path)
            write_daily_funding(daily, funding_path)
            state_dir = p / "state"
            init_state(state_dir, bars_path)
            before = {
                f.name: f.read_bytes()
                for f in state_dir.iterdir()
                if f.is_file()
            }
            args = SimpleNamespace(
                state=str(state_dir),
                dataset=[f"alpha={bars_path},{funding_path}"],
                lookback=7,
                folds=2,
                cost_multiples="1,1.5",
                funding_multiple=1.0,
                bootstrap_iters=20,
                seed=7,
                json=True,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cmd_funding(args), 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["assets"][0]["name"], "alpha")
            self.assertIn("1.5x", payload["assets"][0]["cost_stress"])
            self.assertGreater(
                payload["assets"][0]["arms"]["dn_always"]["full"]["days"], 0
            )
            args.json = False
            text_buf = io.StringIO()
            with redirect_stdout(text_buf):
                self.assertEqual(cmd_funding(args), 0)
            self.assertIn("funding carry", text_buf.getvalue())
            self.assertIn("dn_always", text_buf.getvalue())
            after = {
                f.name: f.read_bytes()
                for f in state_dir.iterdir()
                if f.is_file()
            }
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
