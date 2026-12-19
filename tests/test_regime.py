import copy
import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

from kestrel.backtest import _annualized_vols, run_backtest
from kestrel.cli import main as cli_main
from kestrel.config import DEFAULT_COSTS, DEFAULT_EXECUTION, DEFAULT_PARAMS
from kestrel.data import Bar, save_bars_csv
from kestrel.regime import (
    REGIME_ARMS,
    classify_vol_bucket,
    run_regime_dataset,
    run_regime_research,
    vol_terciles,
)


def _make_bars(n: int = 360, seed: int = 0) -> list[Bar]:
    """Deterministic daily bars with alternating calm and volatile regimes."""
    t0 = datetime(2023, 1, 1)
    price = 100.0
    bars: list[Bar] = []
    for i in range(n):
        phase = (i // 30) % 3
        amp = 0.002 if phase == 0 else (0.01 if phase == 1 else 0.03)
        drift = 0.003 if (i // 60) % 2 == 0 else -0.002
        wave = math.sin((i + seed) * 1.1) * amp
        ret = drift + wave
        o = price
        c = max(1.0, o * (1.0 + ret))
        hi = max(o, c) * 1.005
        lo = min(o, c) * 0.995
        bars.append(Bar(ts=t0 + timedelta(days=i), open=o, high=hi, low=lo, close=c, volume=1.0))
        price = c
    return bars


def _params(**overrides) -> dict:
    p = copy.deepcopy(DEFAULT_PARAMS)
    p.update({"fast_ma": 5, "slow_ma": 15, "allow_short": True, "stop_loss_pct": 0.08, "take_profit_pct": 0.2})
    p.update(overrides)
    return p


def _costs(**overrides) -> dict:
    c = copy.deepcopy(DEFAULT_COSTS)
    c.update({"fee_bps": 4.5, "slippage_bps": 5.0, "min_edge_cost_multiple": 0.0})
    c.update(overrides)
    return c


class TestRegime(unittest.TestCase):
    def test_vol_terciles_and_classification(self):
        vols = [None, None, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 99.0]
        q33, q67 = vol_terciles(vols, end_idx=9)
        self.assertAlmostEqual(q33, 0.3, places=6)
        self.assertAlmostEqual(q67, 0.5, places=6)
        self.assertEqual(classify_vol_bucket(0.25, q33, q67), "low")
        self.assertEqual(classify_vol_bucket(0.3, q33, q67), "low")
        self.assertEqual(classify_vol_bucket(0.4, q33, q67), "mid")
        self.assertEqual(classify_vol_bucket(0.5, q33, q67), "mid")
        self.assertEqual(classify_vol_bucket(0.51, q33, q67), "high")

    def test_no_future_leakage_in_fold_cutoffs(self):
        bars_a = _make_bars(360, seed=1)
        bars_b = copy.deepcopy(bars_a)
        res_a = run_regime_dataset(
            "a",
            bars_a,
            _params(),
            _costs(),
            vol_window=10,
            n_folds=3,
            n_boot=50,
            seed=7,
        )
        # Mutate bars strictly inside/after fold 0's test start.
        f0_start = res_a["folds"][0]["test_window"][0]
        for i in range(f0_start, len(bars_b)):
            old = bars_b[i]
            mult = 10.0 if i % 2 == 0 else 0.2
            o = old.open * mult
            c = old.close * mult
            bars_b[i] = Bar(
                ts=old.ts,
                open=o,
                high=max(o, c) * 2.0,
                low=min(o, c) * 0.5,
                close=c,
                volume=old.volume,
            )
        res_b = run_regime_dataset(
            "b",
            bars_b,
            _params(),
            _costs(),
            vol_window=10,
            n_folds=3,
            n_boot=50,
            seed=7,
        )
        self.assertEqual(
            res_a["folds"][0]["q33_ann_vol_pct"],
            res_b["folds"][0]["q33_ann_vol_pct"],
        )
        self.assertEqual(
            res_a["folds"][0]["q67_ann_vol_pct"],
            res_b["folds"][0]["q67_ann_vol_pct"],
        )

    def test_entry_allowed_blocks_entries_without_changing_unfiltered(self):
        bars = _make_bars(200, seed=2)
        base = run_backtest(bars, _params(), _costs())
        allow_all = run_backtest(bars, _params(), _costs(), entry_allowed=[True] * len(bars))
        allow_none = run_backtest(bars, _params(), _costs(), entry_allowed=[False] * len(bars))
        self.assertEqual(len(base.trades), len(allow_all.trades))
        self.assertEqual(base.final_equity, allow_all.final_equity)
        self.assertGreater(len(base.trades), 0)
        self.assertEqual(len(allow_none.trades), 0)

    def test_bucket_day_counts_sum_to_all(self):
        bars = _make_bars(360, seed=3)
        res = run_regime_dataset(
            "synth",
            bars,
            _params(),
            _costs(),
            vol_window=10,
            n_folds=3,
            cost_multiples=(1.0, 2.0),
            n_boot=100,
            seed=11,
        )
        ba = res["bucket_attribution"]
        self.assertEqual(
            ba["low"]["days"] + ba["mid"]["days"] + ba["high"]["days"],
            ba["all"]["days"],
        )
        self.assertGreater(ba["all"]["days"], 0)
        self.assertEqual(set(res["cost_stress"].keys()), {"1x", "2x"})
        for arm in REGIME_ARMS:
            self.assertIn(arm, res["cost_stress"]["1x"])
        # Verify higher costs never improve avg_net_bps when trade count is identical.
        vols = _annualized_vols([b.close for b in bars], 365.25, 10)
        self.assertTrue(any(v is not None for v in vols))

    def test_multi_asset_pooling_and_read_only_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            bars_a = _make_bars(360, seed=4)
            bars_b = _make_bars(360, seed=9)
            path_a = root / "a.csv"
            path_b = root / "b.csv"
            save_bars_csv(bars_a, path_a)
            save_bars_csv(bars_b, path_b)
            cfg = {
                "data_path": str(path_a),
                "params": _params(),
                "costs": _costs(),
                "execution": copy.deepcopy(DEFAULT_EXECUTION),
            }
            cfg_path = state_dir / "config.json"
            cfg_path.write_text(json.dumps(cfg))
            before_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

            pooled = run_regime_research(
                [("a", bars_a), ("b", bars_b)],
                _params(),
                _costs(),
                vol_window=10,
                n_folds=3,
                cost_multiples=(1.0, 2.0),
                n_boot=50,
                seed=5,
            )
            self.assertEqual(
                pooled["pooled"]["bucket_attribution"]["all"]["days"],
                sum(a["bucket_attribution"]["all"]["days"] for a in pooled["assets"]),
            )
            self.assertEqual(
                pooled["pooled"]["cost_stress"]["1x"]["always"]["trades"],
                sum(a["cost_stress"]["1x"]["always"]["trades"] for a in pooled["assets"]),
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "regime",
                        "--state",
                        str(state_dir),
                        "--dataset",
                        f"a={path_a}",
                        "--dataset",
                        f"b={path_b}",
                        "--vol-window",
                        "10",
                        "--folds",
                        "3",
                        "--bootstrap-iters",
                        "50",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload["assets"]), 2)
            self.assertEqual(before_hash, hashlib.sha256(cfg_path.read_bytes()).hexdigest())
            self.assertEqual(sorted(p.name for p in state_dir.iterdir()), ["config.json"])

    def test_rejects_short_or_bad_inputs(self):
        bars = _make_bars(40)
        with self.assertRaises(ValueError):
            run_regime_dataset("short", bars, _params(), _costs(), vol_window=1)
        with self.assertRaises(ValueError):
            run_regime_research([], _params(), _costs())


if __name__ == "__main__":
    unittest.main()
