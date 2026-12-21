"""Durability tests for the remaining state writers (fsync sweep)."""

from __future__ import annotations

import builtins
import errno
import os
import stat
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_write_faults import _assert_no_tmp_files, _inject_file_fault  # noqa: E402

from kestrel.account import (  # noqa: E402
    _append_fill_rows,
    _save_account,
    load_fills,
    record_fills,
)
from kestrel.broker import InstrumentSpec, PaperBroker  # noqa: E402
from kestrel.config import (  # noqa: E402
    atomic_write_text,
    state_paths,
)
from kestrel.data import Bar, save_bars_csv  # noqa: E402
from kestrel.execution import save_execution_state  # noqa: E402
from kestrel.funding import write_daily_funding  # noqa: E402
from kestrel.hyperliquid import HyperliquidBroker  # noqa: E402
from kestrel.ledger import append_trades, load_ledger  # noqa: E402
from kestrel.live_data import _save_data_status  # noqa: E402
from kestrel.live_state import save_live_state  # noqa: E402
from kestrel.monitor import emit_alert, load_alerts, run_monitor  # noqa: E402
from kestrel.risk import _save_risk_state, set_manual_halt  # noqa: E402


@contextmanager
def _record_fsyncs():
    """Record regular files and dirs passed to os.fsync inside config helpers."""
    fd_names: dict[int, str] = {}
    files: list[str] = []
    dirs: list[str] = []
    real_mkstemp = tempfile.mkstemp
    real_open = builtins.open
    real_fsync = os.fsync

    def wrapped_mkstemp(*args, **kwargs):
        fd, name = real_mkstemp(*args, **kwargs)
        base = Path(name).name
        # .<target>.<random>.tmp -> <target>
        fd_names[fd] = base[1:].rsplit(".", 2)[0]
        return fd, name

    def wrapped_open(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        if "a" in mode:
            fd_names[f.fileno()] = Path(file).name
        return f

    def record_fsync(fd):
        mode = os.fstat(fd).st_mode
        if stat.S_ISDIR(mode):
            dirs.append(str(fd))
        elif stat.S_ISREG(mode):
            files.append(fd_names.get(fd, ""))
        return real_fsync(fd)

    with (
        mock.patch("kestrel.config.tempfile.mkstemp", side_effect=wrapped_mkstemp),
        mock.patch("kestrel.config.open", side_effect=wrapped_open, create=True),
        mock.patch("kestrel.config.os.fsync", side_effect=record_fsync),
    ):
        yield files, dirs


def _make_state_dir(tmp: str) -> Path:
    sd = Path(tmp) / "state"
    sd.mkdir(parents=True, exist_ok=True)
    return sd


def _write_broker_state(sd: Path) -> None:
    spec = InstrumentSpec("BTCUSDT", 0.01, 0.0001, 10.0)
    broker = PaperBroker([spec], state_path=state_paths(sd)["broker"])
    broker._save()


def _write_hyperliquid_state(sd: Path) -> None:
    broker = object.__new__(HyperliquidBroker)
    broker.state_path = state_paths(sd)["hyperliquid"]
    broker._state = {"orders": {}, "cloid_to_cid": {}, "oid_to_cid": {}}
    broker._save_state()


def _sample_trade():
    return SimpleNamespace(
        entry_time="2026-01-01T00:00:00",
        exit_time="2026-01-02T00:00:00",
        side="long",
        entry_price=100.0,
        exit_price=110.0,
        units=1.0,
        pnl=10.0,
        fees=0.5,
        exit_reason="take_profit",
    )


WRITER_CASES = {
    "risk.json": lambda sd: _save_risk_state(sd, {"halted": True}),
    "HALT": lambda sd: set_manual_halt(sd, "operator stop"),
    "account.json": lambda sd: _save_account(sd, {"equity": 1234.0}),
    "live_state.json": lambda sd: save_live_state(sd, {"position": None}),
    "monitor.json": lambda sd: run_monitor(sd, {}),
    "broker.json": _write_broker_state,
    "execution.json": lambda sd: save_execution_state(sd, {"open": True}),
    "hyperliquid.json": _write_hyperliquid_state,
    "data_status.json": lambda sd: _save_data_status(sd, {"ok": True}),
    "bars.csv": lambda sd: save_bars_csv(
        [Bar.__new__(Bar)], sd / "bars.csv"
    ),
    "funding.csv": lambda sd: write_daily_funding({"2026-01-01": 1.5}, sd / "funding.csv"),
    "PREREG.json": lambda sd: atomic_write_text(sd / "PREREG.json", "{}\n"),
}


class StateWriterAtomicFaultTests(unittest.TestCase):
    def test_mid_write_failure_preserves_previous_file_and_cleans_tmp(self):
        for name, write in WRITER_CASES.items():
            # save_bars_csv needs real Bar fields; use a minimal valid bar.
            if name == "bars.csv":
                from datetime import datetime

                write = lambda sd, n=name: save_bars_csv(  # noqa: E731
                    [Bar(datetime(2026, 1, 1), 1.0, 2.0, 0.5, 1.5, 10.0)],
                    sd / n,
                )
            with self.subTest(writer=name), tempfile.TemporaryDirectory() as tmp:
                sd = _make_state_dir(tmp)
                target = sd / name
                original = b'{"stale": true}\n'
                target.write_bytes(original)
                with _inject_file_fault(
                    match_name=name,
                    phase="write",
                    err=OSError(errno.ENOSPC, "No space left on device"),
                    partial_bytes=5,
                ) as hits:
                    with self.assertRaises(OSError) as ctx:
                        write(sd)
                self.assertEqual(ctx.exception.errno, errno.ENOSPC)
                self.assertGreaterEqual(hits(), 1)
                self.assertEqual(target.read_bytes(), original)
                _assert_no_tmp_files(self, sd)

    def test_every_writer_fsyncs_file_and_parent_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = _make_state_dir(tmp)
            with _record_fsyncs() as (files, dirs):
                for name, write in WRITER_CASES.items():
                    if name == "bars.csv":
                        from datetime import datetime

                        write = lambda s, n=name: save_bars_csv(  # noqa: E731
                            [Bar(datetime(2026, 1, 1), 1.0, 2.0, 0.5, 1.5, 10.0)],
                            s / n,
                        )
                    write(sd)
            for expected in (
                "risk.json",
                "HALT",
                "account.json",
                "live_state.json",
                "monitor.json",
                "broker.json",
                "execution.json",
                "hyperliquid.json",
                "data_status.json",
                "bars.csv",
                "funding.csv",
                "PREREG.json",
            ):
                self.assertIn(expected, files, f"{expected} was not fsynced")
            self.assertTrue(dirs, "expected parent directory fsyncs")


class AppendDurabilityTests(unittest.TestCase):
    def test_alert_append_fsyncs_and_recovers_on_fresh_line_after_torn_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = _make_state_dir(tmp)
            with _inject_file_fault(
                match_name="alerts.jsonl",
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
                partial_bytes=12,
            ):
                with self.assertRaises(OSError):
                    emit_alert(sd, None, "stale_data", "first alert")
            alerts_path = state_paths(sd)["alerts"]
            self.assertFalse(alerts_path.read_bytes().endswith(b"\n"))

            with _record_fsyncs() as (files, dirs):
                emit_alert(sd, None, "stale_data", "second alert")
            self.assertIn("alerts.jsonl", files)
            self.assertTrue(dirs, "first alert append should fsync the directory")
            alerts = load_alerts(sd)
            self.assertEqual([a["message"] for a in alerts], ["second alert"])
            self.assertTrue(alerts_path.read_bytes().endswith(b"\n"))

    def test_ledger_fsync_failure_retry_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = _make_state_dir(tmp)
            trade = _sample_trade()
            with _record_fsyncs() as (files, dirs):
                self.assertEqual(append_trades(sd, [trade], run_id="r1"), 1)
            self.assertIn("ledger.csv", files)
            self.assertTrue(dirs)
            self.assertEqual(len(load_ledger(sd)), 1)

            with tempfile.TemporaryDirectory() as tmp2:
                sd2 = _make_state_dir(tmp2)
                with _inject_file_fault(
                    match_name="ledger.csv",
                    phase="fsync",
                    err=OSError(errno.EIO, "Simulated fsync error"),
                ):
                    with self.assertRaises(OSError):
                        append_trades(sd2, [trade], run_id="r1")
                # Row was written before fsync failed; retry must see it and skip.
                self.assertEqual(append_trades(sd2, [trade], run_id="r1"), 0)
                self.assertEqual(len(load_ledger(sd2)), 1)

    def test_record_fills_fsync_failure_retry_builds_account_without_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = _make_state_dir(tmp)
            fill = {
                "fill_id": "f-1",
                "ts": "2026-01-01T00:00:00Z",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 1.0,
                "price": 100.0,
                "fee": 0.5,
                "order_id": "o-1",
                "client_order_id": "c-1",
                "purpose": "entry",
                "reduce_only": False,
                "source": "test",
            }
            with _inject_file_fault(
                match_name="fills.csv",
                phase="fsync",
                err=OSError(errno.EIO, "Simulated fsync error"),
            ):
                with self.assertRaises(OSError):
                    record_fills(sd, [fill], initial_capital=10000.0)
            # Retry sees the row already in fills.csv, rebuilds account, returns 0.
            self.assertEqual(record_fills(sd, [fill], initial_capital=10000.0), 0)
            self.assertEqual(len(load_fills(sd)), 1)
            self.assertTrue(state_paths(sd)["account"].exists())

    def test_fill_append_rows_durable_and_single_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = _make_state_dir(tmp)
            rows = [
                {
                    "fill_id": "f-1",
                    "ts": "2026-01-01T00:00:00Z",
                    "symbol": "BTCUSDT",
                    "side": "buy",
                    "quantity": 1.0,
                    "price": 100.0,
                    "fee": 0.0,
                    "reduce_only": False,
                }
            ]
            with _record_fsyncs() as (files, dirs):
                _append_fill_rows(sd, rows)
            self.assertIn("fills.csv", files)
            self.assertTrue(dirs)
            self.assertEqual(len(load_fills(sd)), 1)


class WalletCacheDurabilityTests(unittest.TestCase):
    def test_cache_write_is_atomic_and_fsyncs(self):
        from kestrel.wallet import _cache_read, _cache_write

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "cache" / "wallet.json.gz"
            _cache_write(target, {"version": 1, "rows": [1, 2, 3]})
            self.assertEqual(_cache_read(target), {"version": 1, "rows": [1, 2, 3]})
            original = target.read_bytes()
            with _inject_file_fault(
                match_name="wallet.json.gz",
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
                partial_bytes=4,
            ):
                with self.assertRaises(OSError):
                    _cache_write(target, {"version": 2})
            self.assertEqual(target.read_bytes(), original)
            _assert_no_tmp_files(self, Path(tmp))


if __name__ == "__main__":
    unittest.main()
