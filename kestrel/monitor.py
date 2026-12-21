from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import timezone

from .config import append_jsonl, atomic_write_text, state_paths, utc_now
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


def _is_datadog_url(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc.lower()
    return "datadoghq" in host or "datadog" in host


_DD_ALERT_TYPE = {
    "info": "info",
    "warning": "warning",
    "error": "error",
    "critical": "error",
}


def _webhook_payload(url: str, entry: dict) -> dict:
    """Build the POST body: Datadog Events v2 shape for Datadog, raw entry otherwise."""
    if not _is_datadog_url(url):
        return entry
    details = entry.get("details") or {}
    text_parts = [entry["message"]]
    if details:
        text_parts.append(json.dumps(details, sort_keys=True, default=str))
    return {
        "data": {
            "attributes": {
                "title": f"kestrel {entry['type']}",
                "text": "\n".join(text_parts),
                "alert_type": _DD_ALERT_TYPE.get(entry.get("severity"), "warning"),
                "source_type_name": "kestrel",
                "tags": [
                    "service:kestrel",
                    f"alert_type:{entry['type']}",
                    f"severity:{entry.get('severity')}",
                ],
            }
        }
    }


def _webhook_headers(url: str, ops: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    extra = ops.get("alert_webhook_headers")
    if isinstance(extra, dict):
        for key, value in extra.items():
            headers[str(key)] = str(value)
    if _is_datadog_url(url) and "DD-API-KEY" not in headers:
        env_name = str(ops.get("alert_webhook_api_key_env") or "DD_API_KEY")
        api_key = os.environ.get(env_name, "").strip()
        if api_key:
            headers["DD-API-KEY"] = api_key
    return headers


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
    append_jsonl(p, entry)
    ops = ops_cfg(cfg)
    url = ops.get("alert_webhook_url")
    if url:
        try:
            url = str(url)
            req = urllib.request.Request(
                url,
                data=json.dumps(_webhook_payload(url, entry)).encode(),
                headers=_webhook_headers(url, ops),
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
    atomic_write_text(p, json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
