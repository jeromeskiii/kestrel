from __future__ import annotations

import builtins
import errno
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.config import (  # noqa: E402
    append_jsonl,
    atomic_write_text,
    init_state,
    load_baseline,
    load_config,
    save_baseline,
    set_mode,
    state_paths,
)
from kestrel.data import generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.memory import load_entries  # noqa: E402
from kestrel.promotion import (  # noqa: E402
    PromotionError,
    load_promotion_intent,
    reconcile_promotions,
)
from kestrel.review import compute_baseline, run_review  # noqa: E402


def _make_review_state(tmp: str):
    csv_path = Path(tmp) / "bars.csv"
    bars = generate_synthetic(2600, seed=42)
    save_bars_csv(bars, csv_path)
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, csv_path, initial_capital=10000.0)
    save_baseline(state_dir, compute_baseline(cfg, bars))
    set_mode(state_dir, "write")
    return state_dir, cfg, bars


class _PartialWriteFile:
    """Proxy file object that writes a prefix then raises OSError."""

    def __init__(self, inner, limit: int, err: OSError):
        self._inner = inner
        self._limit = limit
        self._err = err

    def write(self, data):
        chunk = data[: self._limit]
        self._inner.write(chunk)
        self._inner.flush()
        raise self._err

    def flush(self):
        return self._inner.flush()

    def fileno(self):
        return self._inner.fileno()

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)


@contextmanager
def _inject_file_fault(
    *,
    match_name,
    phase: str,
    err: OSError,
    partial_bytes: int = 20,
    occurrence: int = 1,
):
    """Inject a fault on the Nth write/fsync/replace targeting a matching filename."""
    fd_names: dict[int, str] = {}
    hits = 0
    real_mkstemp = tempfile.mkstemp
    real_fdopen = os.fdopen
    real_open = builtins.open
    real_fsync = os.fsync
    real_replace = os.replace

    def _matches(name: str) -> bool:
        return match_name(name) if callable(match_name) else name == match_name

    def _target_from_tmp(tmp_name: str) -> str:
        base = Path(tmp_name).name
        if base.startswith(".") and base.endswith(".tmp"):
            # .<target>.<random>.tmp -> <target>
            return base[1:].rsplit(".", 2)[0]
        return base

    def _should_fail(name: str) -> bool:
        nonlocal hits
        if not _matches(name):
            return False
        hits += 1
        return hits == occurrence

    def wrapped_mkstemp(*args, **kwargs):
        fd, name = real_mkstemp(*args, **kwargs)
        fd_names[fd] = _target_from_tmp(name)
        return fd, name

    def wrapped_fdopen(fd, mode="r", *args, **kwargs):
        f = real_fdopen(fd, mode, *args, **kwargs)
        name = fd_names.get(fd, "")
        if phase == "write" and _should_fail(name):
            return _PartialWriteFile(f, partial_bytes, err)
        return f

    def wrapped_open(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        name = Path(file).name
        if "a" in mode:
            fd_names[f.fileno()] = name
            if phase == "write" and _should_fail(name):
                return _PartialWriteFile(f, partial_bytes, err)
        return f

    def wrapped_fsync(fd):
        name = fd_names.get(fd, "")
        if phase == "fsync" and stat.S_ISREG(os.fstat(fd).st_mode) and _should_fail(name):
            raise err
        return real_fsync(fd)

    def wrapped_replace(src, dst):
        name = Path(dst).name
        if phase == "replace" and _should_fail(name):
            raise err
        return real_replace(src, dst)

    with (
        mock.patch("kestrel.config.tempfile.mkstemp", side_effect=wrapped_mkstemp),
        mock.patch("kestrel.config.os.fdopen", side_effect=wrapped_fdopen),
        mock.patch("kestrel.config.open", side_effect=wrapped_open, create=True),
        mock.patch("kestrel.config.os.fsync", side_effect=wrapped_fsync),
        mock.patch("kestrel.config.os.replace", side_effect=wrapped_replace),
    ):
        yield lambda: hits


def _assert_no_tmp_files(test: unittest.TestCase, state_dir: Path) -> None:
    leftovers = list(state_dir.rglob("*.tmp"))
    test.assertEqual(leftovers, [], f"leftover temp files: {leftovers}")


def _parse_valid_jsonl(path: Path) -> list[dict]:
    items = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


class AtomicWriteFaultTests(unittest.TestCase):
    def _assert_consistent(self, state_dir: Path, cfg_before: dict, review_no: int = 1):
        cfg_after = load_config(state_dir)
        self.assertEqual(cfg_after["version"], cfg_before["version"] + 1)
        self.assertEqual(cfg_after["mode"], "read_only")
        baseline = load_baseline(state_dir)
        self.assertEqual(baseline["version"], cfg_after["version"])
        self.assertEqual(baseline["params"], cfg_after["params"])
        decisions = [e for e in load_entries(state_dir) if e.get("kind") == "decision"]
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["review_no"], review_no)
        history = _parse_valid_jsonl(state_paths(state_dir)["history"])
        applied = [h for h in history if h.get("review_no") == review_no and h.get("applied")]
        self.assertEqual(len(applied), 1)
        self.assertTrue(Path(applied[0]["report"]).exists())
        intent = load_promotion_intent(state_dir)
        self.assertEqual(intent["status"], "committed")
        _assert_no_tmp_files(self, state_dir)

    def test_enospc_mid_write_preserves_target_and_cleans_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            original = '{"version": 1}\n'
            target.write_text(original)
            with _inject_file_fault(
                match_name="state.json",
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
                partial_bytes=8,
            ):
                with self.assertRaises(OSError) as ctx:
                    atomic_write_text(target, '{"version": 2, "extra": "payload"}\n')
            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(target.read_text(), original)
            _assert_no_tmp_files(self, Path(tmp))

    def test_enospc_on_pending_intent_leaves_state_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            cfg_bytes = paths["config"].read_bytes()
            with _inject_file_fault(
                match_name="promotion_intent.json",
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
            ) as hit_count:
                with self.assertRaises(OSError) as ctx:
                    run_review(state_dir)
            self.assertEqual(hit_count(), 1)
            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(paths["config"].read_bytes(), cfg_bytes)
            self.assertFalse(paths["promotion_intent"].exists())
            self.assertFalse(paths["memory"].exists())
            self.assertFalse(paths["history"].exists())
            self.assertEqual(list(paths["reviews"].glob("*.md")), [])
            _assert_no_tmp_files(self, state_dir)

    def test_fsync_failure_on_config_preserves_v1_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            cfg_bytes = paths["config"].read_bytes()
            with _inject_file_fault(
                match_name="config.json",
                phase="fsync",
                err=OSError(errno.EIO, "Simulated fsync I/O error"),
            ) as hit_count:
                with self.assertRaises(OSError) as ctx:
                    run_review(state_dir)
            self.assertEqual(hit_count(), 1)
            self.assertEqual(ctx.exception.errno, errno.EIO)
            self.assertEqual(paths["config"].read_bytes(), cfg_bytes)
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")
            _assert_no_tmp_files(self, state_dir)

            res = reconcile_promotions(state_dir)
            self.assertEqual(res["status"], "recovered")
            self._assert_consistent(state_dir, cfg_before)

    def test_replace_failure_on_config_preserves_v1_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            cfg_bytes = paths["config"].read_bytes()
            with _inject_file_fault(
                match_name="config.json",
                phase="replace",
                err=OSError(errno.EXDEV, "Simulated replace failure"),
            ) as hit_count:
                with self.assertRaises(OSError) as ctx:
                    run_review(state_dir)
            self.assertEqual(hit_count(), 1)
            self.assertEqual(ctx.exception.errno, errno.EXDEV)
            self.assertEqual(paths["config"].read_bytes(), cfg_bytes)
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")
            _assert_no_tmp_files(self, state_dir)

            res = reconcile_promotions(state_dir)
            self.assertEqual(res["status"], "recovered")
            self._assert_consistent(state_dir, cfg_before)

    def test_report_write_failure_leaves_no_truncated_report_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            with _inject_file_fault(
                match_name=lambda n: n.endswith(".md"),
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
                partial_bytes=32,
            ) as hit_count:
                with self.assertRaises(OSError) as ctx:
                    run_review(state_dir)
            self.assertEqual(hit_count(), 1)
            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(list(paths["reviews"].glob("*.md")), [])
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")
            _assert_no_tmp_files(self, state_dir)

            res = reconcile_promotions(state_dir)
            self.assertEqual(res["status"], "recovered")
            self._assert_consistent(state_dir, cfg_before)

    def test_replace_failure_on_committed_intent_recovers_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            with _inject_file_fault(
                match_name="promotion_intent.json",
                phase="replace",
                err=OSError(errno.ENOSPC, "No space left on device"),
                occurrence=2,
            ) as hit_count:
                with self.assertRaises(OSError):
                    run_review(state_dir)
            self.assertEqual(hit_count(), 2)
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")
            _assert_no_tmp_files(self, state_dir)

            res = reconcile_promotions(state_dir)
            self.assertEqual(res["status"], "recovered")
            self._assert_consistent(state_dir, cfg_before)

            again = reconcile_promotions(state_dir)
            self.assertEqual(again["status"], "committed")
            self._assert_consistent(state_dir, cfg_before)

    def test_torn_memory_jsonl_recovers_on_fresh_line_without_duplicating(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            with _inject_file_fault(
                match_name="memory.jsonl",
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
                partial_bytes=25,
            ) as hit_count:
                with self.assertRaises(OSError) as ctx:
                    run_review(state_dir)
            self.assertEqual(hit_count(), 1)
            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            raw_before = paths["memory"].read_bytes()
            self.assertTrue(len(raw_before) > 0)
            self.assertFalse(raw_before.endswith(b"\n"))
            self.assertEqual(load_entries(state_dir), [])
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")

            res = reconcile_promotions(state_dir)
            self.assertEqual(res["status"], "recovered")
            self._assert_consistent(state_dir, cfg_before)
            self.assertEqual(reconcile_promotions(state_dir)["status"], "committed")
            self.assertEqual(len(load_entries(state_dir)), 1)

    def test_torn_history_jsonl_recovers_on_fresh_line_without_duplicating(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            with _inject_file_fault(
                match_name="history.jsonl",
                phase="write",
                err=OSError(errno.ENOSPC, "No space left on device"),
                partial_bytes=25,
            ) as hit_count:
                with self.assertRaises(OSError) as ctx:
                    run_review(state_dir)
            self.assertEqual(hit_count(), 1)
            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            raw_before = paths["history"].read_bytes()
            self.assertTrue(len(raw_before) > 0)
            self.assertFalse(raw_before.endswith(b"\n"))
            self.assertEqual(_parse_valid_jsonl(paths["history"]), [])
            self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")

            res = reconcile_promotions(state_dir)
            self.assertEqual(res["status"], "recovered")
            self._assert_consistent(state_dir, cfg_before)
            self.assertEqual(reconcile_promotions(state_dir)["status"], "committed")
            self.assertEqual(len(_parse_valid_jsonl(paths["history"])), 1)

    def test_fsync_failure_after_jsonl_write_does_not_duplicate(self):
        for target_name in ("memory.jsonl", "history.jsonl"):
            with self.subTest(target=target_name), tempfile.TemporaryDirectory() as tmp:
                state_dir, cfg_before, _ = _make_review_state(tmp)
                with _inject_file_fault(
                    match_name=target_name,
                    phase="fsync",
                    err=OSError(errno.EIO, "Simulated post-write fsync error"),
                ) as hit_count:
                    with self.assertRaises(OSError) as ctx:
                        run_review(state_dir)
                self.assertEqual(hit_count(), 1)
                self.assertEqual(ctx.exception.errno, errno.EIO)
                self.assertEqual(load_promotion_intent(state_dir)["status"], "pending")

                res = reconcile_promotions(state_dir)
                self.assertEqual(res["status"], "recovered")
                self._assert_consistent(state_dir, cfg_before)

    def test_full_promotion_fsyncs_every_artifact_and_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg_before, _ = _make_review_state(tmp)
            fd_names: dict[int, str] = {}
            fsynced_files: list[str] = []
            dir_fsyncs = 0
            real_mkstemp = tempfile.mkstemp
            real_open = builtins.open
            real_fsync = os.fsync

            def wrapped_mkstemp(*args, **kwargs):
                fd, name = real_mkstemp(*args, **kwargs)
                base = Path(name).name
                fd_names[fd] = base[1:].rsplit(".", 2)[0]
                return fd, name

            def wrapped_open(file, mode="r", *args, **kwargs):
                f = real_open(file, mode, *args, **kwargs)
                if "a" in mode:
                    fd_names[f.fileno()] = Path(file).name
                return f

            def record_fsync(fd):
                nonlocal dir_fsyncs
                mode = os.fstat(fd).st_mode
                if stat.S_ISDIR(mode):
                    dir_fsyncs += 1
                elif stat.S_ISREG(mode):
                    fsynced_files.append(fd_names.get(fd, ""))
                return real_fsync(fd)

            with (
                mock.patch("kestrel.config.tempfile.mkstemp", side_effect=wrapped_mkstemp),
                mock.patch("kestrel.config.open", side_effect=wrapped_open, create=True),
                mock.patch("kestrel.config.os.fsync", side_effect=record_fsync),
            ):
                res = run_review(state_dir)
            self.assertTrue(res["applied"])
            for expected in (
                "promotion_intent.json",
                "config.json",
                "baseline.json",
                "memory.jsonl",
                "history.jsonl",
            ):
                self.assertIn(expected, fsynced_files)
            self.assertTrue(any(n.endswith(".md") for n in fsynced_files))
            # pending + committed intent both fsynced.
            self.assertGreaterEqual(fsynced_files.count("promotion_intent.json"), 2)
            self.assertGreaterEqual(dir_fsyncs, 2)
            self._assert_consistent(state_dir, cfg_before)

    def test_corrupt_promotion_intent_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, _, _ = _make_review_state(tmp)
            paths = state_paths(state_dir)
            cfg_bytes = paths["config"].read_bytes()
            paths["promotion_intent"].write_text('{"status": "pending", "id": "broken')

            with self.assertRaises(PromotionError):
                reconcile_promotions(state_dir)
            with self.assertRaises(PromotionError):
                run_review(state_dir)
            self.assertEqual(paths["config"].read_bytes(), cfg_bytes)
            self.assertFalse(paths["memory"].exists())

    def test_append_jsonl_prepends_newline_after_unterminated_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log.jsonl"
            p.write_bytes(b'{"partial": ')
            append_jsonl(p, {"ok": True})
            parsed = _parse_valid_jsonl(p)
            self.assertEqual(parsed, [{"ok": True}])
            self.assertTrue(p.read_bytes().endswith(b"\n"))


if __name__ == "__main__":
    unittest.main()
