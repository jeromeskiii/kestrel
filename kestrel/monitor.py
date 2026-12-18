from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import timezone
from pathlib import Path

from .config import state_paths, utc_now
from .data import (
    assess_freshness,
    find_gaps,
    load_csv,
    normalize_utc,
    utc_now_dt,
)
from .security import ops_cfg


def _sanitize_details(value):
    if isinstance(value, dict):
        return {str(k): _sanitize_details(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_details(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def emit_alert(
    state_dir,
    cfg: dict | None,
    alert_type: str,
    message: str,
    *,
    severity: str = "warning",
    details: dict | None = None,
) -> dict:
    """Append an alert to state/alerts.jsonl and optionally POST a webhook."""
    entry = {
        "ts": utc_now(),
        "type": str(alert_type),
        "severity": str(severity),
        "message": str(message),
        "details": _sanitize_details(details or {}),
    }
    p = state_paths(state_dir)["alerts"]
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    ops = ops_cfg(cfg)
    url = ops.get("alert_webhook_url")
    if url:
        try:
            req = urllib.request.Request(
                str(url),
                data=json.dumps(entry).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            timeout = float(ops.get("alert_webhook_timeout_seconds", 3.0))
            with urllib.request.urlopen(req, timeout=timeout):
                pass
        except Exception:  # noqa: BLE001 - alerting must not break trading
            pass
    return entry


def load_alerts(state_dir, limit: int | None = None) -> list[dict]:
    p = state_paths(state_dir)["alerts"]
    if not p.exists():
        return []
    alerts = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            alerts.append(item)
    if limit is not None:
        limit = int(limit)
        if limit >= 0:
            alerts = alerts[-limit:] if limit else []
    return alerts


def check_stale_data(state_dir, cfg: dict, *, now=None) -> dict:
    data_cfg = cfg.get("data", {}) or {}
    source = str(data_cfg.get("source", "synthetic")).lower()
    if source == "synthetic":
        return {"name": "stale_data", "ok": True, "skipped": True}
    interval = str(data_cfg.get("interval", "1d"))
    max_bars = float(data_cfg.get("max_staleness_bars", 2))
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    try:
        bars = load_csv(cfg["data_path"])
    except Exception as exc:  # noqa: BLE001
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            f"data unavailable: {exc}",
            severity="critical",
            details={"source": source, "error": str(exc)},
        )
        return {"name": "stale_data", "ok": False, "reason": str(exc)}
    gaps = find_gaps(
        bars,
        interval,
        tolerance_bars=int(data_cfg.get("gap_tolerance_bars", 0)),
    )
    freshness = assess_freshness(
        bars, interval, max_staleness_bars=max_bars, now=now_naive
    )
    if gaps:
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            f"data has {len(gaps)} gap(s)",
            severity="critical",
            details={"gaps": gaps[:3], "freshness": freshness},
        )
        return {
            "name": "stale_data",
            "ok": False,
            "gaps": gaps,
            "freshness": freshness,
        }
    if not freshness.get("fresh"):
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            f"stale data: {freshness.get('reason')}",
            severity="critical",
            details=freshness,
        )
        return {
            "name": "stale_data",
            "ok": False,
            "freshness": freshness,
        }
    return {"name": "stale_data", "ok": True, "freshness": freshness}


def check_lock_stuck(state_dir, cfg: dict, *, now=None) -> dict:
    p = state_paths(state_dir)["lock"]
    if not p.exists():
        return {"name": "lock_stuck", "ok": True, "locked": False}
    ops = ops_cfg(cfg)
    threshold = float(ops.get("lock_stuck_seconds", 600.0))
    current = (
        time.time()
        if now is None
        else normalize_utc(now).replace(tzinfo=timezone.utc).timestamp()
    )
    try:
        age = max(0.0, current - p.stat().st_mtime)
    except OSError:
        age = 0.0
    info = {}
    try:
        info = json.loads(p.read_text() or "{}")
    except (json.JSONDecodeError, ValueError, OSError):
        info = {}
    pid = info.get("pid") if isinstance(info, dict) else None
    alive = None
    if isinstance(pid, int):
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
        except OSError:
            alive = False
    stuck = age > threshold or alive is False
    if stuck:
        emit_alert(
            state_dir,
            cfg,
            "lock_stuck",
            f"state lock stuck (pid={pid}, age={age:.0f}s)",
            severity="critical",
            details={
                "pid": pid,
                "age_seconds": round(age, 1),
                "threshold_seconds": threshold,
                "alive": alive,
                "lock": info,
            },
        )
    return {
        "name": "lock_stuck",
        "ok": not stuck,
        "locked": True,
        "stuck": stuck,
        "pid": pid,
        "age_seconds": round(age, 1),
        "alive": alive,
    }


def check_drawdown(
    state_dir, cfg: dict, *, now=None, account: dict | None = None
) -> dict:
    from .risk import evaluate_risk

    report = evaluate_risk(state_dir, cfg, account=account, now=now)
    breach_types = [
        r.get("type")
        for r in report.get("reasons", [])
        if isinstance(r, dict)
        and r.get("type") in ("max_daily_loss", "max_drawdown", "failure_floor")
    ]
    return {
        "name": "drawdown_breach",
        "ok": not breach_types,
        "halted": bool(report.get("halted")),
        "breach_types": breach_types,
        "equity": report.get("equity"),
        "drawdown_pct": report.get("drawdown_pct"),
        "total_return_pct": report.get("total_return_pct"),
    }


def check_order_errors(state_dir, cfg: dict) -> dict:
    from .execution import load_execution_state

    try:
        state = load_execution_state(state_dir)
    except Exception:  # noqa: BLE001
        state = {"orders": {}}
    orders = state.get("orders", {}) if isinstance(state, dict) else {}
    rejected = [
        o for o in orders.values() if isinstance(o, dict) and o.get("status") == "rejected"
    ]
    existing = load_alerts(state_dir)
    alerted = {
        (a.get("details") or {}).get("client_order_id")
        for a in existing
        if a.get("type") == "order_error"
    }
    for order in rejected:
        cid = order.get("client_order_id")
        if cid and cid not in alerted:
            emit_alert(
                state_dir,
                cfg,
                "order_error",
                f"order rejected: {order.get('reject_reason') or 'rejected'}",
                severity="warning",
                details={
                    "client_order_id": cid,
                    "symbol": order.get("symbol"),
                    "side": order.get("side"),
                    "reason": order.get("reject_reason"),
                },
            )
            alerted.add(cid)
    return {
        "name": "order_errors",
        "ok": not rejected,
        "rejected_orders": len(rejected),
        "client_order_ids": [o.get("client_order_id") for o in rejected],
    }


def run_monitor(state_dir, cfg: dict, *, now=None) -> dict:
    checks = [
        check_stale_data(state_dir, cfg, now=now),
        check_lock_stuck(state_dir, cfg, now=now),
        check_drawdown(state_dir, cfg, now=now),
        check_order_errors(state_dir, cfg),
    ]
    report = {
        "checked_at": utc_now(),
        "ok": all(bool(c.get("ok")) for c in checks),
        "checks": checks,
        "alerts_count": len(load_alerts(state_dir)),
    }
    p = state_paths(state_dir)["monitor"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)
    return report
