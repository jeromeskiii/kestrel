from __future__ import annotations

import json
from pathlib import Path

from . import data as data_mod
from .config import state_paths, utc_now
from .monitor import emit_alert
from .data import (
    DataError,
    DataIntegrityError,
    StaleDataError,
    assess_freshness,
    filter_closed_bars,
    find_gaps,
    interval_seconds,
    load_csv,
    merge_bars,
    normalize_utc,
    save_bars_csv,
    utc_now_dt,
)


def load_data_status(state_dir) -> dict | None:
    p = state_paths(state_dir)["data_status"]
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _save_data_status(state_dir, report: dict) -> None:
    p = state_paths(state_dir)["data_status"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def _default_fetch(source: str, base_url: str | None = None):
    def _fetch(symbol, interval, limit, *, closed_only, now):
        return data_mod.fetch_ohlcv(
            symbol,
            interval,
            limit,
            closed_only=closed_only,
            now=now,
            source=source,
            base_url=base_url,
        )

    return _fetch


def refresh_market_data(
    state_dir,
    cfg: dict,
    *,
    now=None,
    fetch_fn=None,
) -> dict:
    """Fetch closed bars, merge/dedupe, gap-check, and enforce freshness.

    Writes state/data_status.json and raises DataError subclasses on failure so
    callers fail closed instead of trading on a stale CSV.
    """
    data_cfg = cfg.get("data", {}) or {}
    source = str(data_cfg.get("source", "synthetic")).lower()
    symbol = str(data_cfg.get("symbol", "BTCUSDT"))
    interval = str(data_cfg.get("interval", "1d"))
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    report = {
        "ok": False,
        "skipped": False,
        "refreshed_at": utc_now(),
        "source": source,
        "symbol": symbol,
        "interval": interval,
        "now": now_naive.strftime("%Y-%m-%d %H:%M:%S"),
        "bars": 0,
        "fetch_limit": 0,
        "fetched": 0,
        "dropped_unclosed": 0,
        "existing": 0,
        "incoming": 0,
        "added": 0,
        "duplicates": 0,
        "updated": 0,
        "total": 0,
        "gaps": [],
        "freshness": assess_freshness([], interval, 2, now=now_naive),
        "error": None,
    }

    if fetch_fn is None:
        if source not in ("binance", "coinbase", "hyperliquid", "auto"):
            msg = (
                f"cannot refresh data for source {source!r}; "
                "set data.source to binance, coinbase, or hyperliquid"
            )
            report["error"] = msg
            _save_data_status(state_dir, report)
            emit_alert(
                state_dir,
                cfg,
                "data_error",
                msg,
                severity="critical",
                details={"source": source, "error": msg},
            )
            raise DataError(msg)
        fetch_fn = _default_fetch(source, data_cfg.get("base_url"))

    data_path = Path(cfg["data_path"])
    try:
        existing = (
            load_csv(data_path, min_bars=0) if data_path.exists() else []
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        report["error"] = f"failed to load existing bars: {exc}"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "data_error",
            report["error"],
            severity="critical",
            details={"source": source, "error": report["error"]},
        )
        raise DataError(report["error"]) from exc

    sec = interval_seconds(interval)
    if existing:
        last_ts = max(normalize_utc(b.ts) for b in existing)
        elapsed_steps = int(max(0.0, (now_naive - last_ts).total_seconds()) // sec)
        limit = max(2, elapsed_steps + 2)
        limit = min(limit, int(data_cfg.get("max_fetch_bars", 5000)))
    else:
        limit = int(data_cfg.get("fetch_limit", 1000))
    report["fetch_limit"] = limit

    try:
        fetched_raw = fetch_fn(
            symbol, interval, limit, closed_only=True, now=now_naive
        )
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"fetch failed: {exc}"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "data_error",
            report["error"],
            severity="critical",
            details={
                "source": source,
                "symbol": symbol,
                "interval": interval,
                "error": str(exc),
            },
        )
        raise DataError(report["error"]) from exc
    if fetched_raw is None:
        fetched_raw = []
    fetched_raw = list(fetched_raw)
    report["fetched"] = len(fetched_raw)

    fetched = filter_closed_bars(fetched_raw, interval, now=now_naive)
    report["dropped_unclosed"] = len(fetched_raw) - len(fetched)
    merged, merge_report = merge_bars(existing, fetched)
    report.update(merge_report)
    report["bars"] = len(merged)

    gaps = find_gaps(
        merged,
        interval,
        tolerance_bars=int(data_cfg.get("gap_tolerance_bars", 0)),
    )
    freshness = assess_freshness(
        merged,
        interval,
        max_staleness_bars=float(data_cfg.get("max_staleness_bars", 2)),
        now=now_naive,
    )
    report["gaps"] = gaps
    report["freshness"] = freshness

    if merged:
        try:
            save_bars_csv(merged, data_path)
        except OSError as exc:
            report["error"] = f"failed to write bars: {exc}"
            _save_data_status(state_dir, report)
            emit_alert(
                state_dir,
                cfg,
                "data_error",
                report["error"],
                severity="critical",
                details={"source": source, "error": report["error"]},
            )
            raise DataError(report["error"]) from exc

    report["ok"] = not gaps and bool(freshness.get("fresh"))
    if gaps:
        report["error"] = f"data gaps detected: {len(gaps)} gap(s)"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            f"data gaps detected after refresh: {len(gaps)} gap(s)",
            severity="critical",
            details={"source": source, "gaps": gaps[:3]},
        )
        raise DataIntegrityError(
            f"data gaps detected after refresh: {len(gaps)} gap(s); "
            f"first gap {gaps[0]['from']} -> {gaps[0]['to']} "
            f"({gaps[0]['missing_bars']} missing bars)"
        )
    if not freshness.get("fresh"):
        report["error"] = f"stale data: {freshness.get('reason')}"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            f"stale data: {freshness.get('reason')}",
            severity="critical",
            details=freshness,
        )
        raise StaleDataError(report["error"])
    if len(merged) < 3:
        report["ok"] = False
        report["error"] = f"insufficient bars after refresh: {len(merged)} (need at least 3)"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            report["error"],
            severity="critical",
            details={"source": source, "bars": len(merged)},
        )
        raise DataIntegrityError(report["error"])
    _save_data_status(state_dir, report)
    return report


def prepare_data_for_cycle(
    state_dir,
    cfg: dict,
    *,
    now=None,
    fetch_fn=None,
    refresh_override: bool | None = None,
) -> dict:
    """Refresh (when configured) and validate bars before a live cycle.

    Synthetic demo data skips the live gate. Non-synthetic sources must either
    refresh successfully or pass the freshness/gap gate; any failure raises
    DataError subclasses so the caller does not trade on stale data.
    """
    data_cfg = cfg.get("data", {}) or {}
    source = str(data_cfg.get("source", "synthetic")).lower()
    refresh_enabled = bool(data_cfg.get("refresh_enabled", False))
    if refresh_override is not None:
        refresh_enabled = bool(refresh_override)
    data_path = Path(cfg["data_path"])

    if source == "synthetic" and not refresh_enabled:
        return {
            "bars": load_csv(data_path),
            "report": {
                "ok": True,
                "skipped": True,
                "source": source,
                "refreshed_at": None,
                "bars": None,
                "gaps": [],
                "freshness": {"fresh": True, "reason": None},
                "error": None,
            },
        }

    if refresh_enabled or source in ("binance", "coinbase", "auto"):
        report = refresh_market_data(state_dir, cfg, now=now, fetch_fn=fetch_fn)
        return {"bars": load_csv(data_path), "report": report}

    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    interval = str(data_cfg.get("interval", "1d"))
    try:
        bars = load_csv(data_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        report = {
            "ok": False,
            "skipped": False,
            "refreshed_at": None,
            "source": source,
            "symbol": data_cfg.get("symbol"),
            "interval": interval,
            "bars": 0,
            "gaps": [],
            "freshness": assess_freshness([], interval, 2, now=now_naive),
            "error": f"failed to load bars: {exc}",
        }
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "data_error",
            report["error"],
            severity="critical",
            details={"source": source, "error": report["error"]},
        )
        raise DataError(report["error"]) from exc

    gaps = find_gaps(
        bars,
        interval,
        tolerance_bars=int(data_cfg.get("gap_tolerance_bars", 0)),
    )
    freshness = assess_freshness(
        bars,
        interval,
        max_staleness_bars=float(data_cfg.get("max_staleness_bars", 2)),
        now=now_naive,
    )
    report = {
        "ok": not gaps and bool(freshness.get("fresh")),
        "skipped": False,
        "refreshed_at": None,
        "source": source,
        "symbol": data_cfg.get("symbol"),
        "interval": interval,
        "bars": len(bars),
        "gaps": gaps,
        "freshness": freshness,
        "error": None,
    }
    if gaps:
        report["error"] = f"data gaps detected: {len(gaps)} gap(s)"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            report["error"],
            severity="critical",
            details={"source": source, "gaps": gaps[:3]},
        )
        raise DataIntegrityError(
            f"data gaps detected: {len(gaps)} gap(s); first gap "
            f"{gaps[0]['from']} -> {gaps[0]['to']} "
            f"({gaps[0]['missing_bars']} missing bars)"
        )
    if not freshness.get("fresh"):
        report["error"] = f"stale data: {freshness.get('reason')}"
        _save_data_status(state_dir, report)
        emit_alert(
            state_dir,
            cfg,
            "stale_data",
            f"stale data: {freshness.get('reason')}",
            severity="critical",
            details=freshness,
        )
        raise StaleDataError(report["error"])
    _save_data_status(state_dir, report)
    return {"bars": bars, "report": report}
