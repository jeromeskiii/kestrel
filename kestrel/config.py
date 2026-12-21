from __future__ import annotations

import copy
import json
import os
import tempfile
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
    "allow_short": False,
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

# Retail-conservative taker fee + slippage (per side). Binance VIP0 spot is
# ~10 bps, but retail venues/tiers commonly run 25-60 bps; configure or use
# --venue to match the actual account tier.
# min_edge_cost_multiple: entries need expected edge >= multiple x round-trip
# cost (see cost_engine). 0 disables the gate so existing behaviour is unchanged.
DEFAULT_COSTS = {"fee_bps": 25.0, "slippage_bps": 10.0, "min_edge_cost_multiple": 0.0}
DEFAULT_RISK = {
    "max_position_notional": 10000.0,
    "max_daily_loss_pct": 5.0,
    "max_orders_per_day": 10,
    "max_drawdown_pct": 20.0,
    "failure_floor_pct": -15.0,
    "cooldown_bars": 0,
    "max_consecutive_losses": 0,
}
DEFAULT_SECURITY = {
    "api_key_source": "env",  # env | keychain; never inline in config
    "api_key_env": "KESTREL_API_KEY",
    "api_secret_env": "KESTREL_API_SECRET",
    "keychain_service": "kestrel",
    "trade_only": True,
    "withdrawal_enabled": False,
    "ip_allowlist": [],
    "require_ip_allowlist": True,
}
DEFAULT_OPS = {
    "alert_webhook_url": None,
    "alert_webhook_timeout_seconds": 3.0,
    "alert_webhook_headers": {},
    "alert_webhook_api_key_env": "DD_API_KEY",
    "lock_stuck_seconds": 600.0,
    "require_launch_limits": True,
    "max_launch_capital": 250.0,
    "max_launch_position_notional": 50.0,
    "max_launch_orders_per_day": 5,
}
DEFAULT_DATA = {
    "source": "synthetic",
    "symbol": "BTCUSDT",
    "interval": "1d",
    "refresh_enabled": False,
    "max_staleness_bars": 2,
    "gap_tolerance_bars": 0,
    "fetch_limit": 1000,
    "max_fetch_bars": 5000,
    "base_url": None,
}
DEFAULT_EXECUTION = {
    "broker": "paper",
    "venue": "retail_conservative",
    "market_type": "spot",
    "funding_bps_per_day": 3.0,
    "symbol": "BTCUSDT",
    "quote_currency": "USDT",
    "tick_size": 0.01,
    "lot_size": 0.0001,
    "min_notional": 10.0,
    "instruments": {
        "BTCUSDT": {"tick_size": 0.01, "lot_size": 0.0001, "min_notional": 10.0}
    },
    "max_retries": 3,
    "retry_backoff_seconds": 0.1,
    "order_timeout_seconds": 1.0,
    "poll_interval_seconds": 0.05,
    "paper_partial_fill_ratio": 1.0,
    "hyperliquid_network": "mainnet",
    "hyperliquid_slippage": 0.01,
    "hyperliquid_account_env": "KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS",
    "hyperliquid_private_key_env": "KESTREL_HYPERLIQUID_API_PRIVATE_KEY",
}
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
        "fills": s / "fills.csv",
        "account": s / "account.json",
        "memory": s / "memory.jsonl",
        "history": s / "history.jsonl",
        "reviews": s / "reviews",
        "execution": s / "execution.json",
        "broker": s / "broker.json",
        "hyperliquid": s / "hyperliquid.json",
        "live_state": s / "live_state.json",
        "risk": s / "risk.json",
        "halt": s / "HALT",
        "promotion_intent": s / "promotion_intent.json",
        "alerts": s / "alerts.jsonl",
        "monitor": s / "monitor.json",
        "data_status": s / "data_status.json",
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


def init_state(
    state_dir,
    data_path,
    initial_capital: float = 10000.0,
    force: bool = False,
    data_source: str | None = None,
    data_overrides: dict | None = None,
) -> dict:
    p = state_paths(state_dir)
    p["state"].mkdir(parents=True, exist_ok=True)
    p["reviews"].mkdir(parents=True, exist_ok=True)
    if p["config"].exists() and not force:
        raise ConfigError(f"{p['config']} already exists (use --force to reset)")
    data_cfg = copy.deepcopy(DEFAULT_DATA)
    if data_source:
        data_cfg["source"] = str(data_source)
    if data_overrides:
        data_cfg.update(data_overrides)
    cfg = {
        "created_at": utc_now(),
        "mode": "read_only",
        "version": 1,
        "data_path": _portable_data_path(data_path),
        "initial_capital": float(initial_capital),
        "params": dict(DEFAULT_PARAMS),
        "costs": dict(DEFAULT_COSTS),
        "goals": dict(DEFAULT_GOALS),
        "execution": copy.deepcopy(DEFAULT_EXECUTION),
        "data": data_cfg,
        "risk": copy.deepcopy(DEFAULT_RISK),
        "security": copy.deepcopy(DEFAULT_SECURITY),
        "ops": copy.deepcopy(DEFAULT_OPS),
    }
    save_config(state_dir, cfg)
    if force:
        for key in (
            "baseline",
            "ledger",
            "fills",
            "account",
            "history",
            "memory",
            "execution",
            "broker",
            "hyperliquid",
            "live_state",
            "risk",
            "halt",
            "promotion_intent",
            "alerts",
            "monitor",
            "data_status",
        ):
            p[key].unlink(missing_ok=True)
        for report in p["reviews"].glob("*-review-*.md"):
            report.unlink()
    return cfg


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    """Write bytes atomically via temp file + fsync + replace + dir fsync."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=p.parent, prefix=f".{p.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(p.parent)


def atomic_write_text(path: Path | str, text: str) -> None:
    """Write text atomically via temp file + fsync + replace + dir fsync."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=p.parent, prefix=f".{p.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(p.parent)


def append_text(path: Path | str, text: str) -> None:
    """Durably append text, starting on a fresh line after torn writes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existed = p.exists()
    payload = text.encode("utf-8")
    if existed and p.stat().st_size > 0:
        with open(p, "rb") as rf:
            rf.seek(-1, os.SEEK_END)
            if rf.read(1) != b"\n":
                payload = b"\n" + payload
    with open(p, "ab") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(p.parent)


def append_jsonl(path: Path | str, entry: dict) -> None:
    """Durably append one JSON line, starting on a fresh line after torn writes."""
    append_text(path, json.dumps(entry) + "\n")


def save_config(state_dir, cfg: dict) -> None:
    p = state_paths(state_dir)["config"]
    atomic_write_text(p, json.dumps(cfg, indent=2) + "\n")


def load_config(state_dir) -> dict:
    p = state_paths(state_dir)["config"]
    if not p.exists():
        raise ConfigError(f"{p} not found; run `python -m kestrel init` first")
    cfg = json.loads(p.read_text())
    # Forward-compatible defaults for configs written by older versions.
    for key, value in DEFAULT_PARAMS.items():
        cfg.setdefault("params", {}).setdefault(key, value)
    exec_cfg = cfg.setdefault("execution", {})
    if isinstance(exec_cfg, dict):
        for key, value in DEFAULT_EXECUTION.items():
            if key == "instruments":
                if not exec_cfg.get("instruments"):
                    exec_cfg["instruments"] = copy.deepcopy(value)
            else:
                exec_cfg.setdefault(key, copy.deepcopy(value))
    data_cfg = cfg.setdefault("data", {})
    if isinstance(data_cfg, dict):
        for key, value in DEFAULT_DATA.items():
            data_cfg.setdefault(key, copy.deepcopy(value))
    goals = cfg.get("goals", {}) if isinstance(cfg.get("goals"), dict) else {}
    risk_defaults = copy.deepcopy(DEFAULT_RISK)
    if goals.get("failure_floor_pct") is not None:
        risk_defaults["failure_floor_pct"] = float(goals["failure_floor_pct"])
    if goals.get("max_drawdown_pct") is not None:
        risk_defaults["max_drawdown_pct"] = float(goals["max_drawdown_pct"])
    risk_cfg = cfg.setdefault("risk", {})
    if isinstance(risk_cfg, dict):
        for key, value in risk_defaults.items():
            risk_cfg.setdefault(key, copy.deepcopy(value))
    sec_cfg = cfg.setdefault("security", {})
    if isinstance(sec_cfg, dict):
        for key, value in DEFAULT_SECURITY.items():
            sec_cfg.setdefault(key, copy.deepcopy(value))
    ops_cfg = cfg.setdefault("ops", {})
    if isinstance(ops_cfg, dict):
        for key, value in DEFAULT_OPS.items():
            ops_cfg.setdefault(key, copy.deepcopy(value))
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
    atomic_write_text(p, json.dumps(baseline, indent=2) + "\n")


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
