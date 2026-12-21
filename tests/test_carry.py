"""Funding-carry paper challenger tests."""

import json
import tempfile
import unittest
from pathlib import Path

from kestrel.carry import (
    advance_carry,
    carry_verdict,
    load_carry_rows,
    register_carry,
    summarize_carry,
)
from kestrel.config import load_config, save_config
from kestrel.funding import write_daily_funding


def _champion_state(tmp: Path) -> Path:
    state = tmp / "state"
    state.mkdir()
    cfg = {
        "data_path": "data/hl_btc.csv",
        "data": {"symbol": "BTC"},
        "params": {},
        "costs": {"fee_bps": 4.5, "slippage_bps": 5.0},
        "execution": {"broker": "paper"},
    }
    save_config(state, cfg)
    return state


def _funding_csv(path: Path, days: dict[str, float]) -> None:
    write_daily_funding(days, path)


class CarryTests(unittest.TestCase):
    def test_register_and_advance_are_idempotent_and_net_of_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = _champion_state(tmp)
            funding = tmp / "funding_btc.csv"
            # positive funding every day -> always short perp collects it
            _funding_csv(funding, {f"2026-01-{d:02d}": 2.0 for d in range(1, 16)})
            challenger = tmp / "state-carry"
            prereg = register_carry(
                state,
                challenger,
                name="carry-dn",
                funding_csv=str(funding),
                start_date="2026-01-09",
            )
            self.assertEqual(prereg["forward_start_date"], "2026-01-09")
            self.assertEqual(prereg["costs"]["legs"], 2)
            self.assertTrue((challenger / "funding.csv").exists())
            self.assertTrue((challenger / "PREREG.json").exists())
            self.assertEqual(prereg["decision_rules"]["checkpoints_days"], [30, 90, 180])

            step = advance_carry(challenger)
            self.assertEqual(step["appended"], 7)  # Jan 9..15 inclusive
            rows = load_carry_rows(challenger)
            self.assertEqual(len(rows), 7)
            first = rows[0]
            # entry cost = 2 legs * (4.5 + 5.0) = 19 bps charged once, on day 1
            self.assertEqual(first["gross_bps"], 2.0)
            self.assertAlmostEqual(first["cost_bps"], 19.0)
            self.assertAlmostEqual(first["net_bps"], 2.0 - 19.0)
            # subsequent days hold the position: no further cost
            self.assertAlmostEqual(rows[1]["cost_bps"], 0.0)
            self.assertAlmostEqual(rows[1]["net_bps"], 2.0)

            # re-running appends nothing (idempotent)
            again = advance_carry(challenger)
            self.assertEqual(again["appended"], 0)
            self.assertEqual(len(load_carry_rows(challenger)), 7)

            # new funding day gets appended on next run
            _funding_csv(funding, {f"2026-01-{d:02d}": 2.0 for d in range(1, 17)})
            more = advance_carry(challenger)
            self.assertEqual(more["appended"], 1)
            self.assertEqual(load_carry_rows(challenger)[-1]["date"], "2026-01-16")

    def test_register_refuses_existing_challenger(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = _champion_state(tmp)
            funding = tmp / "funding_btc.csv"
            _funding_csv(funding, {"2026-01-01": 1.0})
            challenger = tmp / "state-carry"
            register_carry(state, challenger, name="a", funding_csv=str(funding))
            with self.assertRaises(ValueError):
                register_carry(state, challenger, name="b", funding_csv=str(funding))

    def test_summary_and_verdict_checkpoints(self):
        rows = [
            {"gross_bps": 3.0, "cost_bps": 1.0, "net_bps": 2.0}
            for _ in range(30)
        ]
        summary = summarize_carry(rows)
        self.assertEqual(summary["days"], 30)
        self.assertAlmostEqual(summary["mean_net_bps"], 2.0)
        self.assertAlmostEqual(summary["cum_net_bps"], 60.0)
        self.assertAlmostEqual(summary["cost_stress_mean_bps"], 1.0)
        verdict = carry_verdict(summary)
        self.assertEqual(verdict["verdict"], "pending")  # t = 0, not enough

        losing = [
            {"gross_bps": -3.0, "cost_bps": 1.0, "net_bps": -4.0}
            for _ in range(30)
        ]
        self.assertEqual(carry_verdict(summarize_carry(losing))["verdict"], "retire")

        # 181 winning days all identical mean -> zero variance -> t = 0 -> retire
        flat_win = [
            {"gross_bps": 3.0, "cost_bps": 1.0, "net_bps": 2.0}
            for _ in range(181)
        ]
        self.assertEqual(
            carry_verdict(summarize_carry(flat_win))["verdict"], "retire"
        )

        # noisy but strong positive: t well above 2.2 -> promote at day 180
        noisy = []
        for i in range(181):
            net = 5.0 if i % 2 == 0 else 1.0
            noisy.append({"gross_bps": net + 1.0, "cost_bps": 1.0, "net_bps": net})
        summary = summarize_carry(noisy)
        self.assertGreater(summary["t"], 2.2)
        verdict = carry_verdict(summary)
        self.assertEqual(verdict["verdict"], "promote", verdict)

        # fewer than 30 days is pending unless cumulative is negative
        self.assertEqual(
            carry_verdict(summarize_carry(rows[:5]))["verdict"], "pending"
        )

    def test_carry_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = _champion_state(tmp)
            funding = tmp / "funding_btc.csv"
            _funding_csv(funding, {"2026-01-01": 1.0, "2026-01-02": 2.0})
            challenger = tmp / "state-carry"
            register_carry(state, challenger, name="x", funding_csv=str(funding))
            cfg = load_config(challenger)
            self.assertEqual(cfg["mode"], "read_only")
            self.assertEqual(cfg["carry"]["start_date"], "2026-01-03")
            self.assertEqual(cfg["carry"]["arm"], "dn_always")
            prereg = json.loads((challenger / "PREREG.json").read_text())
            self.assertEqual(prereg["funding_snapshot_days"], 2)


if __name__ == "__main__":
    unittest.main()
