import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kestrel.cli import cmd_drift
from kestrel.config import init_state, load_config, save_config
from kestrel.data import save_bars_csv
from kestrel.drift import drift_report
from kestrel.edge_model import freeze_edge_spec
from test_research import COSTS, PARAMS, make_bars


class DriftTests(unittest.TestCase):
    def test_no_oos_data_right_after_freeze(self):
        bars = make_bars(600)
        spec = freeze_edge_spec(bars, PARAMS, 10)
        rep = drift_report(bars, PARAMS, spec, window=100)
        self.assertEqual(rep["status"], "no_oos_data")
        self.assertTrue(all(b["in_sample"] for b in rep["blocks"]))

    def test_oos_blocks_flag_when_model_overpredicts(self):
        bars = make_bars(800)
        spec = freeze_edge_spec(bars[:500], PARAMS, 10)
        spec["intercept"] += 0.5  # model now wildly over-predicts edge
        rep = drift_report(bars, PARAMS, spec, window=100)
        self.assertEqual(rep["bars_after_fit"], 300)
        self.assertEqual(rep["status"], "alert")
        self.assertFalse(rep["blocks"][-1]["in_sample"])

    def test_small_window_rejected(self):
        bars = make_bars(300)
        spec = freeze_edge_spec(bars, PARAMS, 10)
        with self.assertRaises(ValueError):
            drift_report(bars, PARAMS, spec, window=20)

    def test_cmd_drift_is_read_only_and_needs_spec(self):
        bars = make_bars(600)
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "x.csv"
            save_bars_csv(bars, csv)
            state = Path(d) / "state"
            init_state(state, csv)
            args = SimpleNamespace(state=str(state), data=str(csv), window=100, json=True)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cmd_drift(args), 1)
            cfg = load_config(state)
            cfg["costs"] = {**COSTS, "edge_model": freeze_edge_spec(bars, cfg["params"], 10)}
            save_config(state, cfg)
            before = (state / "config.json").read_bytes()
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cmd_drift(args), 0)
            self.assertEqual(json.loads(buf.getvalue())["status"], "no_oos_data")
            self.assertEqual((state / "config.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
