from __future__ import annotations

import csv
import json
import math
import random
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

from .http import get_json


class DataError(Exception):
    """Base class for data freshness/integrity failures (fail closed)."""


class StaleDataError(DataError):
    """The latest closed bar is too old to trade on."""


class DataIntegrityError(DataError):
    """The bar series is malformed, gapped, or otherwise unusable."""


@dataclass(frozen=True)
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


def _parse_finite_float(value, field: str, source: str) -> float:
    if isinstance(value, bool):
        raise DataIntegrityError(f"{source}: invalid {field} value {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise DataIntegrityError(
            f"{source}: invalid {field} value {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise DataIntegrityError(f"{source}: non-finite {field} value {value!r}")
    return num


def _parse_epoch(value, field: str, source: str) -> int:
    if isinstance(value, bool):
        raise DataIntegrityError(f"{source}: invalid {field} timestamp {value!r}")
    try:
        ts = int(value)
    except (TypeError, ValueError) as exc:
        raise DataIntegrityError(
            f"{source}: invalid {field} timestamp {value!r}"
        ) from exc
    if ts <= 0:
        raise DataIntegrityError(f"{source}: non-positive {field} timestamp {ts}")
    return ts


def _validate_bar(bar: Bar, source: str) -> Bar:
    for field in ("open", "high", "low", "close"):
        val = getattr(bar, field)
        if not math.isfinite(val) or val <= 0:
            raise DataIntegrityError(f"{source}: invalid {field}={val!r} at {bar.ts}")
    if not math.isfinite(bar.volume) or bar.volume < 0:
        raise DataIntegrityError(f"{source}: invalid volume={bar.volume!r} at {bar.ts}")
    if bar.high < bar.low:
        raise DataIntegrityError(
            f"{source}: high ({bar.high}) < low ({bar.low}) at {bar.ts}"
        )
    if bar.high < max(bar.open, bar.close) or bar.low > min(bar.open, bar.close):
        raise DataIntegrityError(
            f"{source}: OHLC bounds violated at {bar.ts} "
            f"(o={bar.open} h={bar.high} l={bar.low} c={bar.close})"
        )
    return bar


_INTERVAL_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def interval_seconds(interval: str) -> int:
    """Convert an interval like 1m/5m/1h/6h/1d into seconds."""
    text = str(interval).strip().lower()
    if len(text) < 2:
        raise ValueError(f"invalid interval: {interval!r}")
    unit = text[-1]
    if unit not in _INTERVAL_UNITS:
        raise ValueError(f"invalid interval: {interval!r}")
    try:
        value = int(text[:-1])
    except ValueError as exc:
        raise ValueError(f"invalid interval: {interval!r}") from exc
    if value <= 0:
        raise ValueError(f"invalid interval: {interval!r}")
    return value * _INTERVAL_UNITS[unit]


def normalize_utc(dt: datetime) -> datetime:
    """Normalize a datetime to naive UTC (the repo's internal convention)."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def utc_now_dt() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _with_ts(bar: Bar, ts: datetime) -> Bar:
    if bar.ts == ts:
        return bar
    return Bar(ts, bar.open, bar.high, bar.low, bar.close, bar.volume)


def normalize_bars(bars: list[Bar]) -> list[Bar]:
    return [_with_ts(b, normalize_utc(b.ts)) for b in bars]


def filter_closed_bars(bars: list[Bar], interval: str, now=None) -> list[Bar]:
    """Keep only bars whose close time (open + interval) is at or before now."""
    sec = interval_seconds(interval)
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    out = []
    for bar in bars:
        ts = normalize_utc(bar.ts)
        close_ts = ts + timedelta(seconds=sec)
        if close_ts <= now_naive:
            out.append(_with_ts(bar, ts))
    out.sort(key=lambda b: b.ts)
    return out


def merge_bars(existing: list[Bar], incoming: list[Bar]) -> tuple[list[Bar], dict]:
    """Merge and dedupe bars by UTC timestamp; incoming bars replace matches."""
    merged: dict[datetime, Bar] = {}
    for bar in existing:
        ts = normalize_utc(bar.ts)
        merged[ts] = _with_ts(bar, ts)
    existing_count = len(merged)
    added = duplicates = updated = 0
    for bar in incoming:
        ts = normalize_utc(bar.ts)
        norm = _with_ts(bar, ts)
        if ts in merged:
            duplicates += 1
            old = merged[ts]
            if (old.open, old.high, old.low, old.close, old.volume) != (
                norm.open,
                norm.high,
                norm.low,
                norm.close,
                norm.volume,
            ):
                updated += 1
        else:
            added += 1
        merged[ts] = norm
    ordered = [merged[ts] for ts in sorted(merged)]
    return ordered, {
        "existing": existing_count,
        "incoming": len(incoming),
        "added": added,
        "duplicates": duplicates,
        "updated": updated,
        "total": len(ordered),
    }


def find_gaps(bars: list[Bar], interval: str, tolerance_bars: int = 0) -> list[dict]:
    """Detect missing bars between consecutive timestamps."""
    if len(bars) < 2:
        return []
    ordered = sorted(normalize_bars(bars), key=lambda b: b.ts)
    sec = interval_seconds(interval)
    gaps = []
    for prev, nxt in zip(ordered, ordered[1:]):
        delta = (nxt.ts - prev.ts).total_seconds()
        if delta <= 0:
            continue
        steps = max(1, int(round(delta / sec)))
        missing = steps - 1
        if missing > int(tolerance_bars):
            gaps.append(
                {
                    "from": prev.ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "to": nxt.ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "missing_bars": missing,
                    "delta_seconds": delta,
                }
            )
    return gaps


def assess_freshness(
    bars: list[Bar], interval: str, max_staleness_bars: float = 2.0, now=None
) -> dict:
    """Measure staleness from the latest closed bar's close time."""
    sec = interval_seconds(interval)
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    max_sec = max(0.0, float(max_staleness_bars)) * sec
    result = {
        "fresh": False,
        "reason": None,
        "last_bar_ts": None,
        "last_bar_close": None,
        "age_seconds": None,
        "max_staleness_seconds": round(max_sec, 3),
    }
    if not bars:
        result["reason"] = "no bars"
        return result
    ordered = sorted(normalize_bars(bars), key=lambda b: b.ts)
    last_ts = ordered[-1].ts
    last_close = last_ts + timedelta(seconds=sec)
    age = (now_naive - last_close).total_seconds()
    result["last_bar_ts"] = last_ts.strftime("%Y-%m-%d %H:%M:%S")
    result["last_bar_close"] = last_close.strftime("%Y-%m-%d %H:%M:%S")
    result["age_seconds"] = round(age, 3)
    if age < -1.0:
        result["reason"] = "latest bar is not closed yet (close time is in the future)"
    elif age > max_sec + 1e-6:
        result["reason"] = (
            f"stale data: latest closed bar closed {age:.1f}s ago "
            f"(max {max_sec:.1f}s)"
        )
    else:
        result["fresh"] = True
    return result


def generate_synthetic(n_bars: int = 2600, seed: int = 42, start: datetime | None = None) -> list[Bar]:
    """Regime-switching daily random walk with OHLC wicks. Deterministic per seed."""
    start = start or datetime(2018, 1, 1)
    rng = random.Random(seed)
    price = 100.0
    regime_left = 0
    mu = sigma = 0.0
    regimes = [
        (0.0022, 0.012),
        (-0.0014, 0.018),
        (0.0003, 0.009),
        (0.0030, 0.020),
    ]
    bars: list[Bar] = []
    for i in range(n_bars):
        if regime_left <= 0:
            mu, sigma = rng.choice(regimes)
            regime_left = rng.randint(60, 220)
        regime_left -= 1
        o = price
        ret = rng.gauss(mu, sigma)
        c = max(0.01, o * (1.0 + ret))
        wick_up = abs(rng.gauss(0.0, sigma * 0.5))
        wick_dn = abs(rng.gauss(0.0, sigma * 0.5))
        h = max(o, c) * (1.0 + wick_up)
        low = max(0.01, min(o, c) * (1.0 - wick_dn))
        vol = max(1.0, rng.gauss(500000, 100000))
        bars.append(
            Bar(
                ts=start + timedelta(days=i),
                open=round(o, 5),
                high=round(h, 5),
                low=round(low, 5),
                close=round(c, 5),
                volume=round(vol, 2),
            )
        )
        price = c
    return bars


def save_bars_csv(bars: list[Bar], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for b in bars:
            ts = normalize_utc(b.ts)
            w.writerow(
                [
                    ts.strftime("%Y-%m-%d %H:%M:%S"),
                    b.open,
                    b.high,
                    b.low,
                    b.close,
                    b.volume,
                ]
            )
    tmp.replace(path)


def _parse_ts(raw: str) -> datetime:
    raw = raw.strip()
    iso = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        return normalize_utc(datetime.fromisoformat(iso))
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d.%m.%Y %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognized timestamp format: {raw!r}")


def load_csv(path, min_bars: int = 3) -> list[Bar]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    bars: list[Bar] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            norm = {}
            for k, v in row.items():
                if k is None:
                    continue
                norm[k.strip().lower()] = v.strip() if isinstance(v, str) else v
            ts_raw = norm.get("timestamp") or norm.get("time") or norm.get("date") or norm.get("gmt time")
            if not ts_raw:
                continue
            try:
                o = float(norm["open"])
                h = float(norm["high"])
                low = float(norm["low"])
                c = float(norm["close"])
                vol = float(norm.get("volume") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            bars.append(Bar(_parse_ts(ts_raw), o, h, low, c, vol))
    bars.sort(key=lambda b: b.ts)
    if len(bars) < min_bars:
        raise ValueError(f"{path} contains too few valid bars ({len(bars)})")
    return bars


def fetch_binance(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    limit: int = 1000,
    *,
    closed_only: bool = True,
    now=None,
    base_url: str | None = None,
) -> list[Bar]:
    """Fetch Binance klines, paginating past the 1000-per-request cap."""
    limit = int(limit)
    if limit <= 0:
        return []
    sec = interval_seconds(interval)
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    now_ms = int(now_naive.replace(tzinfo=timezone.utc).timestamp() * 1000)
    bars_by_ts: dict[datetime, Bar] = {}
    end_ms = None
    while len(bars_by_ts) < limit:
        want = min(1000, limit - len(bars_by_ts))
        url = (
            (base_url or "https://api.binance.com").rstrip("/")
            + "/api/v3/klines"
            f"?symbol={symbol.upper()}&interval={interval}&limit={want}"
        )
        if end_ms is not None:
            url += f"&endTime={int(end_ms)}"
        raw = get_json(url, timeout=20)
        if not isinstance(raw, list):
            raise DataIntegrityError(
                f"binance: expected list response, got {type(raw).__name__}"
            )
        if not raw:
            break
        earliest_open_ms = None
        for k in raw:
            if not isinstance(k, (list, tuple)) or len(k) < 6:
                raise DataIntegrityError(f"binance: malformed kline row {k!r}")
            open_ms = _parse_epoch(k[0], "open_ms", "binance")
            if earliest_open_ms is None or open_ms < earliest_open_ms:
                earliest_open_ms = open_ms
            if closed_only:
                close_ms = (
                    _parse_epoch(k[6], "close_ms", "binance")
                    if len(k) > 6
                    else open_ms + sec * 1000 - 1
                )
                if close_ms >= now_ms:
                    continue
            ts = datetime.fromtimestamp(open_ms / 1000, tz=timezone.utc).replace(tzinfo=None)
            bars_by_ts[ts] = _validate_bar(
                Bar(
                    ts=ts,
                    open=_parse_finite_float(k[1], "open", "binance"),
                    high=_parse_finite_float(k[2], "high", "binance"),
                    low=_parse_finite_float(k[3], "low", "binance"),
                    close=_parse_finite_float(k[4], "close", "binance"),
                    volume=_parse_finite_float(k[5], "volume", "binance"),
                ),
                "binance",
            )
        if len(raw) < want:
            break
        # Binance returns the most recent rows first; page backwards by endTime
        # so backfills older than one 1000-row page still reach the newest bar.
        next_end_ms = earliest_open_ms - 1
        if end_ms is not None and next_end_ms >= end_ms:
            break
        end_ms = next_end_ms
    ordered = [bars_by_ts[ts] for ts in sorted(bars_by_ts)]
    return ordered[-limit:]


def fetch_coinbase(
    product: str,
    granularity: int,
    limit: int,
    *,
    closed_only: bool = True,
    now=None,
    base_url: str | None = None,
) -> list[Bar]:
    """Public Coinbase Exchange candles (single page, ~350 bars max)."""
    url = (
        (base_url or "https://api.exchange.coinbase.com").rstrip("/")
        + f"/products/{product}/candles?"
        + urlencode({"granularity": int(granularity)})
    )
    req = urllib.request.Request(url, headers={"User-Agent": "kestrel/0.1"})
    raw = get_json(req, timeout=20)
    if not isinstance(raw, list):
        raise DataIntegrityError(
            f"coinbase: expected list response, got {type(raw).__name__}"
        )
    parsed_rows = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            raise DataIntegrityError(f"coinbase: malformed candle row {row!r}")
        parsed_rows.append((_parse_epoch(row[0], "open_ts", "coinbase"), row))
    parsed_rows.sort(key=lambda item: item[0])
    if closed_only:
        now_naive = normalize_utc(now) if now is not None else utc_now_dt()
        now_ts = int(now_naive.replace(tzinfo=timezone.utc).timestamp())
        parsed_rows = [
            item for item in parsed_rows if item[0] + int(granularity) <= now_ts
        ]
    bars_by_ts: dict[datetime, Bar] = {}
    for open_ts, row in parsed_rows:
        ts = datetime.fromtimestamp(open_ts, tz=timezone.utc).replace(tzinfo=None)
        bars_by_ts[ts] = _validate_bar(
            Bar(
                ts=ts,
                open=_parse_finite_float(row[3], "open", "coinbase"),
                high=_parse_finite_float(row[2], "high", "coinbase"),
                low=_parse_finite_float(row[1], "low", "coinbase"),
                close=_parse_finite_float(row[4], "close", "coinbase"),
                volume=_parse_finite_float(row[5], "volume", "coinbase"),
            ),
            "coinbase",
        )
    ordered = [bars_by_ts[ts] for ts in sorted(bars_by_ts)]
    return ordered[-int(limit):]


_HYPERLIQUID_API_URL = "https://api.hyperliquid.xyz"
_HYPERLIQUID_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "8h", "12h",
    "1d", "3d", "1w", "1M",
}


def fetch_hyperliquid(
    symbol: str = "BTC",
    interval: str = "1d",
    limit: int = 1000,
    *,
    closed_only: bool = True,
    now=None,
    base_url: str | None = None,
) -> list[Bar]:
    """Fetch closed Hyperliquid candles (perps coin name, e.g. BTC)."""
    limit = int(limit)
    if limit <= 0:
        return []
    if interval not in _HYPERLIQUID_INTERVALS:
        raise ValueError(
            f"unsupported Hyperliquid interval {interval!r}; "
            f"choose from {sorted(_HYPERLIQUID_INTERVALS)}"
        )
    sec = 30 * 86400 if interval == "1M" else interval_seconds(interval)
    now_naive = normalize_utc(now) if now is not None else utc_now_dt()
    now_ms = int(now_naive.replace(tzinfo=timezone.utc).timestamp() * 1000)
    start_ms = now_ms - (limit + 2) * sec * 1000
    url = (base_url or _HYPERLIQUID_API_URL).rstrip("/") + "/info"
    body = json.dumps(
        {
            "type": "candleSnapshot",
            "req": {
                "coin": str(symbol),
                "interval": interval,
                "startTime": int(start_ms),
                "endTime": int(now_ms),
            },
        }
    ).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    raw = get_json(req, timeout=20)
    if isinstance(raw, dict):
        if raw.get("error"):
            raise RuntimeError(f"hyperliquid: {raw['error']}")
        raw = raw.get("data", raw)
    if not isinstance(raw, list):
        raise RuntimeError(f"hyperliquid: unexpected candles response {raw!r}")
    bars_by_ts: dict[datetime, Bar] = {}
    for row in raw:
        if not isinstance(row, dict):
            raise DataIntegrityError(f"hyperliquid: malformed candle row {row!r}")
        open_ms = _parse_epoch(row.get("t"), "t", "hyperliquid")
        close_ms = (
            _parse_epoch(row["T"], "T", "hyperliquid")
            if row.get("T") is not None
            else open_ms + sec * 1000 - 1
        )
        if closed_only and close_ms >= now_ms:
            continue
        ts = datetime.fromtimestamp(
            open_ms / 1000, tz=timezone.utc
        ).replace(tzinfo=None)
        bars_by_ts[ts] = _validate_bar(
            Bar(
                ts=ts,
                open=_parse_finite_float(row.get("o"), "o", "hyperliquid"),
                high=_parse_finite_float(row.get("h"), "h", "hyperliquid"),
                low=_parse_finite_float(row.get("l"), "l", "hyperliquid"),
                close=_parse_finite_float(row.get("c"), "c", "hyperliquid"),
                volume=_parse_finite_float(row.get("v"), "v", "hyperliquid"),
            ),
            "hyperliquid",
        )
    ordered = [bars_by_ts[ts] for ts in sorted(bars_by_ts)]
    # Hyperliquid timestamps are ms, close time T is inclusive; drop anything
    # still open and keep the most recent `limit` closed bars.
    return ordered[-limit:]


_COINBASE_GRANULARITY = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}


def fetch_ohlcv(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    limit: int = 1000,
    *,
    closed_only: bool = True,
    now=None,
    source: str = "auto",
    base_url: str | None = None,
) -> list[Bar]:
    """Fetch public OHLCV data: Binance/Coinbase fallback or Hyperliquid."""
    limit = int(limit)
    source = str(source or "auto").lower()
    if source not in ("auto", "binance", "coinbase", "hyperliquid"):
        raise ValueError(f"unknown data source: {source!r}")
    if source == "hyperliquid":
        return sorted(
            fetch_hyperliquid(
                symbol,
                interval,
                limit,
                closed_only=closed_only,
                now=now,
                base_url=base_url,
            ),
            key=lambda b: b.ts,
        )
    errors: list[str] = []
    if source in ("auto", "binance"):
        try:
            bars = fetch_binance(
                symbol,
                interval,
                limit,
                closed_only=closed_only,
                now=now,
                base_url=base_url,
            )
            return sorted(bars, key=lambda b: b.ts)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"binance: {exc}")
            if source == "binance":
                raise RuntimeError("; ".join(errors)) from exc
    if interval not in _COINBASE_GRANULARITY:
        errors.append(f"coinbase: unsupported interval {interval!r}")
        raise RuntimeError("; ".join(errors))
    base = symbol.upper()
    product = base[:-4] + "-USD" if base.endswith("USDT") else base
    try:
        bars = fetch_coinbase(
            product,
            _COINBASE_GRANULARITY[interval],
            limit,
            closed_only=closed_only,
            now=now,
            base_url=base_url,
        )
        if bars:
            return sorted(bars, key=lambda b: b.ts)
        errors.append("coinbase: empty response")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"coinbase: {exc}")
    raise RuntimeError("; ".join(errors))


def extend_synthetic(bars: list[Bar], n_bars: int, seed: int = 123) -> list[Bar]:
    """Append `n_bars` synthetic bars after the last bar (simulates new data arriving)."""
    rng = random.Random(seed)
    price = bars[-1].close
    ts = bars[-1].ts
    out = list(bars)
    regimes = [(0.0022, 0.012), (-0.0014, 0.018), (0.0003, 0.009), (0.0030, 0.020)]
    mu, sigma = rng.choice(regimes)
    regime_left = 0
    for _ in range(n_bars):
        if regime_left <= 0:
            mu, sigma = rng.choice(regimes)
            regime_left = rng.randint(20, 60)
        regime_left -= 1
        o = price
        ret = rng.gauss(mu, sigma)
        c = max(0.01, o * (1.0 + ret))
        wick_up = abs(rng.gauss(0.0, sigma * 0.5))
        wick_dn = abs(rng.gauss(0.0, sigma * 0.5))
        h = max(o, c) * (1.0 + wick_up)
        low = max(0.01, min(o, c) * (1.0 - wick_dn))
        vol = max(1.0, rng.gauss(500000, 100000))
        ts = ts + timedelta(days=1)
        out.append(
            Bar(
                ts=ts,
                open=round(o, 5),
                high=round(h, 5),
                low=round(low, 5),
                close=round(c, 5),
                volume=round(vol, 2),
            )
        )
        price = c
    return out


def split_indices(n: int) -> dict[str, tuple[int, int]]:
    if n < 30:
        raise ValueError("need at least 30 bars to split into windows")
    train_end = int(n * 0.60)
    val_end = int(n * 0.80)
    return {
        "train": (0, train_end),
        "validation": (train_end, val_end),
        "test": (val_end, n),
        "all": (0, n),
    }
