from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_GOALS = {
    "target_return_pct_30d": 5.0,
    "min_sharpe": 1.0,
    "max_drawdown_pct": 20.0,
    "failure_floor_pct": -15.0,
    "reflection_cadence_days": 7,
    "min_trades_for_review": 5,
    "min_sharpe_improvement_pct": 10.0,
    "oos_gate_sharpe_slack": 0.10,
    "oos_gate_max_dd_slack_pct": 5.0,
    "observation_bars": 21,
}

DEFAULT_PARAMS = {
    "fast_ma": 20,
    "slow_ma": 50,
    "min_momentum_pct": 0.0,
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.12,
    "position_size_pct": 0.5,
    "vol_target_pct": 0.0,
    "allow_short": True,
}

# Discrete grid explored one variable at a time.
PARAM_GRID = {
    "fast_ma": [10, 15, 20, 30, 40],
    "slow_ma": [40, 50, 60, 80, 100],
    "min_momentum_pct": [0.0, 0.005, 0.01, 0.02, 0.03],
    "stop_loss_pct": [0.03, 0.05, 0.08, 0.12],
    "take_profit_pct": [0.06, 0.10, 0.15, 0.25],
    "position_size_pct": [0.25, 0.5, 0.75, 1.0],
    "vol_target_pct": [0.0, 0.10, 0.15, 0.20, 0.25],
    "allow_short": [True, False],
}

DEFAULT_COSTS = {"fee_bps": 10.0, "slippage_bps": 5.0}
MODES = ("read_only", "write")
LOCK_TTL_SECONDS = 2 * 60 * 60


class ConfigError(Exception):
    pass


class LockError(Exception):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def state_paths(state_dir) -> dict[str, Path]:
    s = Path(state_dir)
    return {
        "state": s,
        "config": s / "config.json",
        "baseline": s / "baseline.json",
        "ledger": s / "ledger.csv",
        "memory": s / "memory.jsonl",
        "history": s / "history.jsonl",
        "reviews": s / "reviews",
        "lock": s / ".lock",
    }


def _portable_data_path(data_path) -> str:
    """Store data under the working directory relative to it, else absolute.

    Keeps a state directory usable after the project (and its data/) is moved;
    commands are expected to run from the directory used for `init`.
    """
    resolved = Path(data_path).resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def init_state(state_dir, data_path, initial_capital: float = 10000.0, force: bool = False) -> dict:
    p = state_paths(state_dir)
    p["state"].mkdir(parents=True, exist_ok=True)
    p["reviews"].mkdir(parents=True, exist_ok=True)
    if p["config"].exists() and not force:
        raise ConfigError(f"{p['config']} already exists (use --force to reset)")
    cfg = {
        "created_at": utc_now(),
        "mode": "read_only",
        "version": 1,
        "data_path": _portable_data_path(data_path),
        "initial_capital": float(initial_capital),
        "params": dict(DEFAULT_PARAMS),
        "costs": dict(DEFAULT_COSTS),
        "goals": dict(DEFAULT_GOALS),
    }
    save_config(state_dir, cfg)
    if force:
        for key in ("baseline", "ledger", "history", "memory"):
            p[key].unlink(missing_ok=True)
        for report in p["reviews"].glob("*-review-*.md"):
            report.unlink()
    return cfg


def save_config(state_dir, cfg: dict) -> None:
    p = state_paths(state_dir)["config"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    tmp.replace(p)


def load_config(state_dir) -> dict:
    p = state_paths(state_dir)["config"]
    if not p.exists():
        raise ConfigError(f"{p} not found; run `python -m kestrel init` first")
    cfg = json.loads(p.read_text())
    # Forward-compatible defaults for configs written by older versions.
    for key, value in DEFAULT_PARAMS.items():
        cfg.setdefault("params", {}).setdefault(key, value)
    return cfg


def set_mode(state_dir, mode: str) -> dict:
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}")
    cfg = load_config(state_dir)
    cfg["mode"] = mode
    save_config(state_dir, cfg)
    return cfg


def load_baseline(state_dir) -> dict | None:
    p = state_paths(state_dir)["baseline"]
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_baseline(state_dir, baseline: dict) -> None:
    p = state_paths(state_dir)["baseline"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(baseline, indent=2) + "\n")
    tmp.replace(p)


def resolve_data_path(cfg: dict) -> Path:
    return Path(cfg["data_path"])


@contextmanager
def state_lock(state_dir, force: bool = False, ttl: int = LOCK_TTL_SECONDS):
    """Single-writer lock so two optimizers never mutate the strategy at once."""
    lock_path = state_paths(state_dir)["lock"]
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            info = json.loads(lock_path.read_text() or "{}")
        except Exception:
            info = {}
        age = time.time() - lock_path.stat().st_mtime
        if force or age > ttl:
            lock_path.unlink(missing_ok=True)
        else:
            raise LockError(
                f"state is locked by {info or 'unknown'} (age {age:.0f}s); "
                "use `python -m kestrel unlock --force` to clear"
            )
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise LockError(
            f"state is locked by another process ({lock_path}); "
            "use `python -m kestrel unlock --force` to clear"
        ) from None
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "acquired_at": utc_now()}).encode())
    finally:
        os.close(fd)
    try:
        yield lock_path
    finally:
        lock_path.unlink(missing_ok=True)


def lock_info(state_dir) -> dict | None:
    p = state_paths(state_dir)["lock"]
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text() or "{}")
    except Exception:
        return {"raw": p.read_text()}
