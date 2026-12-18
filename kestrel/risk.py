from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .account import account_summary, load_account
from .config import DEFAULT_RISK, state_paths, utc_now
from .data import _parse_ts as parse_timestamp, normalize_utc, utc_now_dt
from .monitor import emit_alert


class RiskError(Exception):
    """Base class for hard risk-control blocks."""


class RiskHaltError(RiskError):
    """Trading is halted (manual kill switch or automatic risk stop)."""


class RiskLimitError(RiskError):
    """A pre-trade risk limit (notional, orders/day) would be breached."""


def resolve_risk_config(cfg: dict | None) -> dict:
    cfg = cfg or {}
    risk = dict(DEFAULT_RISK)
    goals = cfg.get("goals") if isinstance(cfg.get("goals"), dict) else {}
    if goals.get("failure_floor_pct") is not None:
        risk["failure_floor_pct"] = float(goals["failure_floor_pct"])
    if goals.get("max_drawdown_pct") is not None:
        risk["max_drawdown_pct"] = float(goals["max_drawdown_pct"])
    raw = cfg.get("risk")
    if isinstance(raw, dict):
        for key, value in raw.items():
            if value is not None:
                risk[key] = value
    return {
        "max_position_notional": float(risk.get("max_position_notional", 0.0) or 0.0),
        "max_daily_loss_pct": float(risk.get("max_daily_loss_pct", 0.0) or 0.0),
        "max_orders_per_day": int(risk.get("max_orders_per_day", 0) or 0),
        "max_drawdown_pct": float(risk.get("max_drawdown_pct", 0.0) or 0.0),
        "failure_floor_pct": float(risk.get("failure_floor_pct", 0.0) or 0.0),
    }


def _default_risk_state() -> dict:
    return {
        "version": 1,
        "halted": False,
        "reasons": [],
        "halted_at": None,
        "updated_at": None,
        "last_check_at": None,
        "daily": {
            "date": None,
            "start_equity": None,
            "orders": 0,
            "equity": None,
            "daily_pnl_pct": 0.0,
        },
    }


def load_risk_state(state_dir) -> dict:
    p = state_paths(state_dir)["risk"]
    if not p.exists():
        return _default_risk_state()
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError) as exc:
        raise RiskError(f"invalid risk state {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise RiskError(f"invalid risk state {p}: expected object")
    base = _default_risk_state()
    base.update(data)
    if not isinstance(base.get("reasons"), list):
        base["reasons"] = []
    daily = _default_risk_state()["daily"]
    if isinstance(data.get("daily"), dict):
        daily.update(data["daily"])
    base["daily"] = daily
    return base


def _save_risk_state(state_dir, state: dict) -> None:
    p = state_paths(state_dir)["risk"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def manual_halt_info(state_dir) -> dict | None:
    p = state_paths(state_dir)["halt"]
    if not p.exists():
        return None
    try:
        raw = p.read_text().strip()
    except OSError:
        raw = ""
    info = {"reason": "manual halt", "at": None}
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                info.update(parsed)
            else:
                info["reason"] = raw
        except (json.JSONDecodeError, ValueError):
            info["reason"] = raw
    info["path"] = str(p)
    return info


def set_manual_halt(state_dir, reason: str = "manual halt") -> dict:
    p = state_paths(state_dir)["halt"]
    p.parent.mkdir(parents=True, exist_ok=True)
    info = {"halted": True, "reason": str(reason), "at": utc_now()}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(p)
    info["path"] = str(p)
    return info


def clear_halts(state_dir) -> dict:
    """Clear the manual halt flag and acknowledge/clear auto-halt reasons."""
    p = state_paths(state_dir)["halt"]
    p.unlink(missing_ok=True)
    state = load_risk_state(state_dir)
    state["halted"] = False
    state["reasons"] = []
    state["halted_at"] = None
    state["updated_at"] = utc_now()
    _save_risk_state(state_dir, state)
    return state


def _add_reason(state: dict, reason_type: str, detail: str, at: str) -> bool:
    reasons = state.setdefault("reasons", [])
    for reason in reasons:
        if isinstance(reason, dict) and reason.get("type") == reason_type:
            reason["detail"] = detail
            reason["at"] = at
            state["halted"] = True
            if not state.get("halted_at"):
                state["halted_at"] = at
            return False
    reasons.append({"type": reason_type, "detail": detail, "at": at})
    state["halted"] = True
    if not state.get("halted_at"):
        state["halted_at"] = at
    return True


def record_auto_halt(state_dir, reason_type: str, detail: str, *, now=None) -> dict:
    state = load_risk_state(state_dir)
    at = (
        normalize_utc(now).strftime("%Y-%m-%dT%H:%M:%SZ")
        if isinstance(now, datetime)
        else utc_now()
    )
    _add_reason(state, reason_type, detail, at)
    state["updated_at"] = utc_now()
    _save_risk_state(state_dir, state)
    return state


def risk_status(state_dir, cfg: dict | None = None) -> dict:
    state = load_risk_state(state_dir)
    manual = manual_halt_info(state_dir)
    reasons = [r for r in state.get("reasons", []) if isinstance(r, dict)]
    if manual is not None:
        reasons = [
            r for r in reasons if not (isinstance(r, dict) and r.get("type") == "manual")
        ]
        reasons.append(
            {
                "type": "manual",
                "detail": manual.get("reason", "manual halt"),
                "at": manual.get("at"),
            }
        )
    halted = bool(state.get("halted") or manual is not None)
    result = {
        "halted": halted,
        "manual_halt": manual is not None,
        "manual": manual,
        "reasons": reasons,
        "halted_at": state.get("halted_at")
        or (manual.get("at") if manual is not None else None),
        "daily": state.get("daily", {}),
        "last_check_at": state.get("last_check_at"),
        "updated_at": state.get("updated_at"),
    }
    if cfg is not None:
        result["limits"] = resolve_risk_config(cfg)
    return result


def _parse_point_time(ts):
    try:
        return parse_timestamp(str(ts))
    except Exception:  # noqa: BLE001
        return None


def evaluate_risk(state_dir, cfg: dict, account: dict | None = None, *, now=None) -> dict:
    """Update daily risk state and auto-halt on drawdown/failure-floor/daily loss."""
    cfg = cfg or {}
    risk_cfg = resolve_risk_config(cfg)
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    today = now_naive.strftime("%Y-%m-%d")
    initial = float(cfg.get("initial_capital", 10000.0))
    if isinstance(account, dict) and "equity" in account and "max_drawdown_pct" in account:
        summary = account
    else:
        summary = account_summary(state_dir, initial_capital=initial)
    initial = float(summary.get("initial_capital", initial))
    current_equity = float(summary.get("equity", initial))
    total_return_pct = float(summary.get("total_return_pct", 0.0))
    max_drawdown_pct = float(summary.get("max_drawdown_pct", 0.0))

    raw_account = load_account(state_dir) or {}
    state = load_risk_state(state_dir)
    daily = state.get("daily") or _default_risk_state()["daily"]

    prev_equity = None
    points = []
    for point in raw_account.get("equity_curve") or []:
        if not isinstance(point, dict):
            continue
        dt = _parse_point_time(point.get("ts"))
        if dt is None:
            continue
        try:
            eq = float(point.get("equity"))
        except (TypeError, ValueError):
            continue
        points.append((dt, eq))
    points.sort(key=lambda item: item[0])
    for dt, eq in points:
        if dt.strftime("%Y-%m-%d") < today:
            prev_equity = eq

    if daily.get("date") != today:
        baseline = prev_equity if prev_equity is not None else initial
        daily = {
            "date": today,
            "start_equity": round(float(baseline), 8),
            "orders": 0,
            "equity": round(current_equity, 8),
            "daily_pnl_pct": 0.0,
        }
        state["daily"] = daily
    start_eq = float(daily.get("start_equity") or initial)
    daily_pnl_pct = (
        (current_equity / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
    )
    daily["equity"] = round(current_equity, 8)
    daily["daily_pnl_pct"] = round(daily_pnl_pct, 4)

    at = utc_now()
    breached: list[tuple[str, str]] = []
    max_daily_loss = risk_cfg["max_daily_loss_pct"]
    if max_daily_loss > 0 and daily_pnl_pct <= -abs(max_daily_loss):
        detail = f"daily loss {daily_pnl_pct:.2f}% <= -{abs(max_daily_loss):.2f}%"
        if _add_reason(state, "max_daily_loss", detail, at):
            breached.append(("max_daily_loss", detail))
    max_dd_limit = risk_cfg["max_drawdown_pct"]
    if max_dd_limit > 0 and max_drawdown_pct >= max_dd_limit:
        detail = f"drawdown {max_drawdown_pct:.2f}% >= {max_dd_limit:.2f}%"
        if _add_reason(state, "max_drawdown", detail, at):
            breached.append(("max_drawdown", detail))
    failure_floor = risk_cfg["failure_floor_pct"]
    if total_return_pct <= failure_floor:
        detail = f"total return {total_return_pct:.2f}% <= {failure_floor:.2f}%"
        if _add_reason(state, "failure_floor", detail, at):
            breached.append(("failure_floor", detail))

    state["last_check_at"] = at
    state["updated_at"] = at
    _save_risk_state(state_dir, state)
    for reason_type, detail in breached:
        emit_alert(
            state_dir,
            cfg,
            "drawdown_breach",
            f"{reason_type}: {detail}",
            severity="critical",
            details={
                "reason": reason_type,
                "detail": detail,
                "equity": round(current_equity, 4),
                "total_return_pct": round(total_return_pct, 4),
                "drawdown_pct": round(max_drawdown_pct, 4),
                "daily_pnl_pct": round(daily_pnl_pct, 4),
            },
        )

    status = risk_status(state_dir, cfg)
    status.update(
        {
            "equity": round(current_equity, 4),
            "total_return_pct": round(total_return_pct, 4),
            "drawdown_pct": round(max_drawdown_pct, 4),
            "daily_pnl_pct": round(daily_pnl_pct, 4),
        }
    )
    return status


def check_order_allowed(
    state_dir,
    cfg: dict,
    *,
    symbol: str,
    side: str,
    quantity: float,
    price: float | None = None,
    reduce_only: bool = False,
    current_position_qty: float | None = None,
    account: dict | None = None,
    now=None,
    count_order: bool = True,
) -> dict:
    """Hard pre-trade gate: halt flag, max position notional, max orders/day.

    Reduce-only orders (protective stops/take-profits/exits) remain allowed
    while halted or at the order/day cap so risk can always be reduced.
    """
    if reduce_only:
        return {"allowed": True, "reduce_only": True}
    risk_cfg = resolve_risk_config(cfg)
    report = evaluate_risk(state_dir, cfg, account=account, now=now)
    if report["halted"]:
        reason_text = "; ".join(
            f"{r.get('type')}: {r.get('detail', '')}"
            for r in report.get("reasons", [])
            if isinstance(r, dict)
        )
        raise RiskHaltError(f"trading halted: {reason_text or 'kill switch engaged'}")

    side = str(side).lower()
    if side not in ("buy", "sell"):
        raise RiskLimitError(f"invalid side for risk check: {side}")
    qty = float(quantity)
    if qty <= 0:
        raise RiskLimitError("order quantity must be positive")

    if current_position_qty is None:
        raw = load_account(state_dir) or {}
        pos = (raw.get("positions") or {}).get(str(symbol).upper())
        current_position_qty = float(pos.get("quantity", 0.0)) if pos else 0.0
    cap = risk_cfg["max_position_notional"]
    notional = None
    if cap > 0 and price is not None and float(price) > 0:
        delta = qty if side == "buy" else -qty
        projected_qty = abs(float(current_position_qty) + delta)
        notional = projected_qty * float(price)
        if notional > cap + 1e-6:
            raise RiskLimitError(
                f"max position notional exceeded: {notional:.2f} > {cap:.2f}"
            )

    state = load_risk_state(state_dir)
    daily = state.get("daily") or _default_risk_state()["daily"]
    max_orders = risk_cfg["max_orders_per_day"]
    orders_today = int(daily.get("orders", 0))
    if max_orders > 0 and orders_today >= max_orders:
        raise RiskLimitError(
            f"max orders/day reached: {orders_today} >= {max_orders}"
        )
    if count_order:
        daily["orders"] = orders_today + 1
        state["daily"] = daily
        state["updated_at"] = utc_now()
        _save_risk_state(state_dir, state)
        orders_today += 1
    return {
        "allowed": True,
        "orders_today": orders_today,
        "notional": None if notional is None else round(notional, 4),
    }
