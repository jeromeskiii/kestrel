"""Hyperliquid wallet forensic analyzer (stdlib-only).

Answers three questions about any Hyperliquid wallet from public data:

1. What does it do?      -> instruments, sizing, maker/taker, direction bias,
                            entry timing vs prior price moves, seconds-level
                            latency alignment vs Binance 1s klines.
2. Skill or luck?        -> round-trip trade win rate, profit factor, t-test,
                            coin-flip test, concentration, fee sensitivity.
3. Does it still work?   -> net realized PnL after fees + funding, recent
                            decay, BTC realized-vol regime, live exposure.

Data: Hyperliquid public info API (fills, TWAP slices, funding, account state,
candles) and Binance Vision 1s klines for short-window latency alignment.
No API key needed and no third-party Python packages.
"""

from __future__ import annotations

import bisect
import gzip
import io
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

MAINNET_API_URL = "https://api.hyperliquid.xyz"
TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
BINANCE_VISION_KLINES = "https://data.binance.vision/data/spot/daily/klines"

SPOT_DIRS = {"Buy", "Sell", "Spot Dust Conversion"}
ENTRY_DIRECTION = {
    "Open Long": 1,
    "Short > Long": 1,
    "Buy": 1,
    "Open Short": -1,
    "Long > Short": -1,
    "Sell": -1,
}
CANDLE_INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}
TIMING_LOOKBACKS = [
    ("15m", 15 * 60_000),
    ("1h", 3_600_000),
    ("4h", 4 * 3_600_000),
    ("12h", 12 * 3_600_000),
    ("24h", 24 * 3_600_000),
]
LATENCY_LOOKBACKS = [
    ("1s", 1_000),
    ("2s", 2_000),
    ("5s", 5_000),
    ("10s", 10_000),
    ("30s", 30_000),
    ("60s", 60_000),
]
HOLD_BUCKETS = [
    ("<1h", 0.0, 1.0),
    ("1-24h", 1.0, 24.0),
    ("1-7d", 24.0, 24.0 * 7.0),
    (">7d", 24.0 * 7.0, float("inf")),
]


class WalletError(Exception):
    """Raised when wallet data cannot be fetched or parsed."""


# --------------------------------------------------------------------------- utils
def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _ms_to_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _ms_to_iso(ms: int) -> str:
    return _ms_to_dt(ms).strftime("%Y-%m-%d %H:%M UTC")


def _date_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _fmt(value, nd: int = 2, dollar: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "n/a"
    if dollar:
        sign = "-" if value < 0 else ""
        return f"{sign}${abs(value):,.{nd}f}"
    return f"{value:,.{nd}f}"


def _fmt_hours(hours) -> str:
    if hours is None:
        return "n/a"
    if hours >= 48:
        return f"{hours / 24.0:.1f}d"
    return f"{hours:.1f}h"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _stdev(values: list[float]) -> float:
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xs, ys = xs[:n], ys[:n]
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 0 or dy <= 0:
        return None
    return num / (dx * dy)


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _betacf(a: float, b: float, x: float) -> float:
    max_it = 200
    eps = 3e-12
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_stat: float, df: int) -> float | None:
    if df <= 0:
        return None
    x = df / (df + t_stat * t_stat)
    return _betai(df / 2.0, 0.5, x)


# --------------------------------------------------------------------------- cache/http
def _cache_read(path: Path):
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        return None


def _cache_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))
    tmp.replace(path)


def _http_json(url: str, body: dict, timeout: float = 40.0, retries: int = 5):
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "kestrel-wallet/1.0"}
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 or exc.code >= 500:
                time.sleep(min(10.0, 0.7 * (2 ** attempt)))
                continue
            raise WalletError(f"HTTP {exc.code} from {url}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt == retries - 1:
                break
            time.sleep(min(4.0, 0.5 * (attempt + 1)))
    raise WalletError(f"request failed for {url}: {last_exc}")


def _hl_info(api_url: str, body: dict, timeout: float = 40.0, retries: int = 5):
    return _http_json(api_url.rstrip("/") + "/info", body, timeout=timeout, retries=retries)


# --------------------------------------------------------------------------- fetch fills
def _fetch_paged_fills(
    api_url: str,
    wallet: str,
    typ: str,
    start_ms: int,
    max_pages: int = 100,
    nested: bool = False,
    log=None,
) -> tuple[list[dict], bool]:
    rows: list[dict] = []
    seen: set = set()
    start = int(start_ms)
    end = _now_ms() + 86_400_000
    pages = 0
    truncated = False
    while True:
        try:
            js = _hl_info(api_url, {
                "type": typ,
                "user": wallet,
                "startTime": start,
                "endTime": end,
            })
        except WalletError as exc:
            if log:
                log(f"  {typ} fetch incomplete: {exc}")
            truncated = True
            break
        if not js or not isinstance(js, list):
            break
        pages += 1
        new = 0
        times = []
        for item in js:
            f = item.get("fill", item) if nested else item
            tid = f.get("tid")
            if tid in seen:
                continue
            seen.add(tid)
            rows.append(f)
            new += 1
            times.append(int(_safe_float(f.get("time"))))
        last = max(times) if times else start
        if len(js) < 2000 or new == 0:
            break
        if last <= start and new < 2000:
            break
        start = last  # inclusive paging avoids dropping same-ms boundary fills
        if pages >= max_pages:
            truncated = True
            break
        if log and pages % 5 == 0:
            log(f"  {typ}: {len(rows):,} fills fetched...")
    return rows, truncated


def _normalize_fill(f: dict, source: str = "fill") -> dict:
    px = _safe_float(f.get("px"))
    sz = _safe_float(f.get("sz"))
    coin = str(f.get("coin") or "?")
    direction = str(f.get("dir") or "")
    return {
        "coin": coin,
        "px": px,
        "sz": sz,
        "time": int(_safe_float(f.get("time"))),
        "side": str(f.get("side") or ""),
        "dir": direction,
        "closedPnl": _safe_float(f.get("closedPnl")),
        "fee": _safe_float(f.get("fee")),
        "crossed": bool(f.get("crossed", True)),
        "startPosition": _safe_float(f.get("startPosition")),
        "tid": f.get("tid"),
        "oid": f.get("oid"),
        "hash": f.get("hash"),
        "twapId": f.get("twapId"),
        "source": source,
        "notional": px * sz,
        "is_spot": direction in SPOT_DIRS or coin.startswith("@") or "/" in coin,
        "entry_direction": ENTRY_DIRECTION.get(direction, 0),
    }


def fetch_fills(
    api_url: str,
    wallet: str,
    start_ms: int,
    *,
    max_fills: int = 30_000,
    include_twap: bool = True,
    refresh: bool = False,
    cache_root: Path,
    log=None,
) -> tuple[list[dict], bool]:
    flag = "twap" if include_twap else "notwap"
    start_day = "all" if start_ms <= 0 else str(start_ms // 86_400_000)
    cache = cache_root / "fills" / f"{wallet.lower()}_{flag}_{start_day}.json.gz"
    cached = None if refresh else _cache_read(cache)
    if isinstance(cached, dict) and "fills" in cached:
        fills = cached["fills"]
        truncated = bool(cached.get("truncated"))
    else:
        if log:
            log(f"Fetching fills for {wallet}...")
        max_pages = 100 if not max_fills else max(2, min(100, max_fills // 2000 + 2))
        regular, trunc1 = _fetch_paged_fills(
            api_url, wallet, "userFillsByTime", start_ms, max_pages=max_pages, log=log
        )
        twap_rows: list[dict] = []
        trunc2 = False
        if include_twap:
            if log:
                log("Fetching TWAP slice fills...")
            twap_rows, trunc2 = _fetch_paged_fills(
                api_url, wallet, "userTwapSliceFillsByTime", start_ms,
                max_pages=max_pages, nested=True, log=log,
            )
        fills = []
        seen: set = set()
        for f in regular:
            tid = f.get("tid")
            if tid in seen:
                continue
            seen.add(tid)
            fills.append(_normalize_fill(f, "fill"))
        for item in twap_rows:
            f = item.get("fill", item)
            tid = f.get("tid")
            if tid in seen:
                continue
            seen.add(tid)
            fills.append(_normalize_fill(f, "twap"))
        fills.sort(key=lambda f: f["time"])
        truncated = bool(trunc1 or trunc2)
        _cache_write(cache, {"fills": fills, "truncated": truncated})
    if not fills:
        return [], truncated
    if max_fills and len(fills) > max_fills:
        fills = fills[-max_fills:]
        truncated = True
    return fills, truncated


# --------------------------------------------------------------------------- fetch funding/account
def fetch_funding(
    api_url: str,
    wallet: str,
    start_ms: int,
    *,
    refresh: bool = False,
    cache_root: Path,
    log=None,
) -> list[dict]:
    start_day = "all" if start_ms <= 0 else str(start_ms // 86_400_000)
    cache = cache_root / "funding" / f"{wallet.lower()}_{start_day}.json.gz"
    cached = None if refresh else _cache_read(cache)
    if isinstance(cached, list):
        return cached
    rows: list[dict] = []
    seen: set = set()
    start = int(max(0, start_ms))
    end = _now_ms() + 86_400_000
    pages = 0
    failed = False
    while True:
        try:
            js = _hl_info(api_url, {
                "type": "userFunding",
                "user": wallet,
                "startTime": start,
                "endTime": end,
            })
        except WalletError as exc:
            if log:
                log(f"  userFunding failed: {exc}")
            failed = True
            break
        if not js or not isinstance(js, list):
            break
        pages += 1
        new = 0
        for item in js:
            d = item.get("delta") or {}
            key = (item.get("time"), item.get("hash"), d.get("coin"), d.get("usdc"))
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "time": int(_safe_float(item.get("time"))),
                "coin": str(d.get("coin") or "?"),
                "usdc": _safe_float(d.get("usdc")),
                "szi": _safe_float(d.get("szi")),
                "fundingRate": _safe_float(d.get("fundingRate")),
            })
            new += 1
        times = [int(_safe_float(x.get("time"))) for x in js]
        last = max(times) if times else start
        if len(js) < 500 or new == 0 or last <= start:
            break
        start = last
        if pages >= 80:
            break
    rows.sort(key=lambda r: r["time"])
    if not failed:
        _cache_write(cache, rows)
    if log:
        log(f"Fetched {len(rows):,} funding rows")
    return rows


def fetch_account(
    api_url: str,
    wallet: str,
    *,
    refresh: bool = False,
    cache_root: Path,
    log=None,
) -> dict:
    cache = cache_root / "account" / f"{wallet.lower()}.json.gz"
    cached = None if refresh else _cache_read(cache)
    if isinstance(cached, dict) and "clearinghouse" in cached:
        return cached
    calls = {
        "clearinghouse": {"type": "clearinghouseState", "user": wallet},
        "spot": {"type": "spotClearinghouseState", "user": wallet},
        "open_orders": {"type": "openOrders", "user": wallet},
        "portfolio": {"type": "portfolio", "user": wallet},
    }
    out: dict = {}
    failed = False
    for key, body in calls.items():
        try:
            out[key] = _hl_info(api_url, body)
        except WalletError as exc:
            if log:
                log(f"  {key} failed: {exc}")
            failed = True
            out[key] = [] if key == "open_orders" else {}
    if not failed:
        _cache_write(cache, out)
    return out


# --------------------------------------------------------------------------- candles
def fetch_candles(
    api_url: str,
    coin: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    *,
    refresh: bool = False,
    cache_root: Path,
    log=None,
) -> list[tuple[int, float]]:
    ms = CANDLE_INTERVAL_MS.get(interval, 900_000)
    start_day = int(start_ms // 86_400_000)
    end_day = int(end_ms // 86_400_000)
    cache = cache_root / "candles" / f"{_safe_name(coin)}_{interval}_{start_day}_{end_day}.json.gz"
    cached = None if refresh else _cache_read(cache)
    if isinstance(cached, list):
        return [(int(t), float(c)) for t, c in cached]

    rows: dict[int, float] = {}
    cur_end = int(end_ms)
    pages = 0
    failed = False
    while cur_end > start_ms and pages < 25:
        try:
            js = _hl_info(api_url, {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": int(start_ms),
                    "endTime": int(cur_end),
                },
            })
        except WalletError as exc:
            if log:
                log(f"  candles {coin} {interval} failed: {exc}")
            failed = True
            break
        if not js or not isinstance(js, list):
            break
        pages += 1
        times = []
        for c in js:
            if not isinstance(c, dict):
                continue
            t = int(_safe_float(c.get("t")))
            close = _safe_float(c.get("c"), default=float("nan"))
            if t and math.isfinite(close) and close > 0:
                rows[t] = close
                times.append(t)
        if len(js) < 5000 or not times:
            break
        earliest = min(times)
        nxt = earliest - 1
        if nxt >= cur_end or nxt < start_ms:
            break
        cur_end = nxt
    out = sorted(rows.items())
    if out and not failed:
        _cache_write(cache, out)
    return out


def fetch_btc_daily_rv(
    api_url: str,
    start_date: str,
    end_date: str,
    *,
    refresh: bool = False,
    cache_root: Path,
    log=None,
) -> dict[str, dict]:
    """Daily BTC realized vol from hourly candles + 7d rolling mean."""
    cache = cache_root / "btc_rv" / f"{start_date}_{end_date}.json.gz"
    cached = None if refresh else _cache_read(cache)
    if isinstance(cached, dict):
        return cached
    start_ms = _date_ms(start_date) - 8 * 86_400_000
    end_ms = _date_ms(end_date) + 2 * 86_400_000
    candles = fetch_candles(
        api_url, "BTC", "1h", start_ms, end_ms,
        refresh=refresh, cache_root=cache_root, log=log,
    )
    by_date: dict[str, list[float]] = {}
    prev_close = None
    for t, close in candles:
        if prev_close and prev_close > 0:
            day = _ms_to_date(t)
            ret = close / prev_close - 1.0
            by_date.setdefault(day, []).append(ret)
        prev_close = close
    daily: dict[str, float] = {}
    for day, rets in by_date.items():
        daily[day] = math.sqrt(sum(r * r for r in rets)) * 100.0
    days = sorted(daily)
    out: dict[str, dict] = {}
    for i, day in enumerate(days):
        window = [daily[d] for d in days[max(0, i - 6):i + 1]]
        rv7 = _mean(window) if len(window) >= 3 else None
        out[day] = {"rv_daily": daily[day], "rv7": rv7}
    _cache_write(cache, out)
    return out


# --------------------------------------------------------------------------- episodes
def _new_episode(coin: str, kind: str, side: str, t: int, open_sz: float,
                 open_notional: float, fees: float, entry_known: bool) -> dict:
    return {
        "coin": coin,
        "kind": kind,
        "side": side,
        "start_ms": int(t),
        "end_ms": None,
        "open_sz": float(open_sz),
        "open_notional": float(open_notional),
        "volume": 0.0,
        "pnl": 0.0,
        "fees": float(fees),
        "n_fills": 0,
        "entry_known": bool(entry_known),
    }


def reconstruct_episodes(fills: list[dict]) -> tuple[list[dict], list[dict], int]:
    """Build per-coin round-trip position episodes from fills."""
    if not fills:
        return [], [], 0
    by_coin: dict[str, list[dict]] = {}
    for f in fills:
        by_coin.setdefault(f["coin"], []).append(f)

    closed: list[dict] = []
    opened: list[dict] = []
    mismatches = 0

    for coin, cdf in by_coin.items():
        is_spot_coin = any(f["is_spot"] for f in cdf)
        kind = "spot" if is_spot_coin else "perp"
        first = cdf[0]
        pos = _safe_float(first["startPosition"])
        ep = None
        if abs(pos) > 1e-9:
            ep = _new_episode(
                coin, kind, "long" if pos > 0 else "short", int(first["time"]),
                abs(pos), abs(pos) * first["px"], 0.0, False,
            )
        i = 0
        while i < len(cdf):
            t = int(cdf[i]["time"])
            j = i
            while j < len(cdf) and int(cdf[j]["time"]) == t:
                j += 1
            grp = cdf[i:j]
            i = j

            delta = sum(f["sz"] if f["side"] == "B" else -f["sz"] for f in grp)
            starts = [_safe_float(f["startPosition"]) for f in grp]
            tol_match = max(1e-4, 1e-6 * abs(pos))
            if pos == 0:
                matched = any(abs(s - pos) <= 1e-6 for s in starts)
            else:
                matched = any(abs(s - pos) <= tol_match for s in starts)
            if not matched:
                mismatches += 1
                newpos = min(starts) if delta >= 0 else max(starts)
                pos = newpos
                if abs(pos) > 1e-9 and ep is None:
                    ep = _new_episode(
                        coin, kind, "long" if pos > 0 else "short", t,
                        abs(pos), abs(pos) * grp[0]["px"], 0.0, False,
                    )

            before = pos
            after = before + delta
            tol_flat = 1e-8 * max(1.0, abs(before), abs(after))
            if is_spot_coin and after < 0 and abs(after) <= 1e-6 * max(1.0, abs(before)):
                after = 0.0
            if abs(after) <= tol_flat:
                after = 0.0

            tot_sz = sum(f["sz"] for f in grp)
            notional = sum(f["notional"] for f in grp)
            vwap = notional / tot_sz if tot_sz else 0.0
            closed_pnl = sum(f["closedPnl"] for f in grp)
            fees = sum(f["fee"] for f in grp)
            n_fills = len(grp)

            flip = before * after < -1e-16
            if abs(before) <= tol_flat:
                close_sz, open_sz = 0.0, abs(after)
            elif flip:
                close_sz, open_sz = abs(before), abs(after)
            elif abs(after) <= tol_flat:
                close_sz, open_sz = abs(before), 0.0
            elif abs(after) < abs(before):
                close_sz, open_sz = abs(before) - abs(after), 0.0
            else:
                close_sz, open_sz = 0.0, abs(after) - abs(before)

            denom = close_sz + open_sz
            if denom > 0:
                fee_close = fees * close_sz / denom
                fee_open = fees * open_sz / denom
            else:
                fee_close = fees
                fee_open = 0.0

            if ep is None and (abs(before) > tol_flat or close_sz > 0 or abs(closed_pnl) > 0):
                ep = _new_episode(
                    coin, kind, "long" if before > 0 else "short", t,
                    abs(before), abs(before) * grp[0]["px"], 0.0, False,
                )
            if ep is None and open_sz > 0:
                ep = _new_episode(
                    coin, kind, "long" if after > 0 else "short", t,
                    0.0, 0.0, 0.0, True,
                )

            if ep is not None:
                ep["n_fills"] += n_fills
                ep["volume"] += notional
                if close_sz > 0 or abs(closed_pnl) > 1e-12:
                    ep["pnl"] += closed_pnl
                    ep["fees"] += fee_close
                if open_sz > 0 and not flip:
                    ep["open_sz"] += open_sz
                    ep["open_notional"] += open_sz * vwap
                    ep["fees"] += fee_open
                if after == 0.0 or flip:
                    ep["end_ms"] = t
                    closed.append(ep)
                    ep = None
                    if flip and open_sz > 0:
                        ep = _new_episode(
                            coin, kind, "long" if after > 0 else "short", t,
                            open_sz, open_sz * vwap, fee_open, True,
                        )
                        ep["n_fills"] = n_fills
                        ep["volume"] = notional
            pos = after

        if ep is not None:
            opened.append(ep)

    for ep in closed + opened:
        ep["net"] = ep["pnl"] - ep["fees"]
        if ep["end_ms"] is not None:
            ep["hold_hours"] = (ep["end_ms"] - ep["start_ms"]) / 3_600_000.0
            ep["status"] = "closed"
        else:
            ep["hold_hours"] = None
            ep["status"] = "open"
        ep["roi_pct"] = (
            ep["net"] / ep["open_notional"] * 100.0
            if ep["open_notional"] > 0 else None
        )
    return closed, opened, mismatches


def analyze_skill(closed: list[dict], open_count: int, fee_bps: float = 0.0) -> dict:
    trades = [
        e for e in closed
        if abs(e.get("open_sz", 0.0)) > 1e-12
        or abs(e.get("pnl", 0.0)) > 1e-9
        or abs(e.get("fees", 0.0)) > 1e-9
    ]
    if not trades:
        return {"n_closed_trades": 0, "n_open_trades": open_count}
    n = len(trades)
    nets = [e["net"] for e in trades]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x < 0]
    flats = [x for x in nets if x == 0]
    n_wins, n_losses = len(wins), len(losses)
    win_rate = n_wins / n
    total_net = sum(nets)
    gross = sum(e["pnl"] for e in trades)
    fees = sum(e["fees"] for e in trades)
    volume = sum(e["volume"] for e in trades)
    avg_win = _mean(wins)
    avg_loss = _mean(losses)
    gross_profit = sum(wins)
    gross_loss = -sum(losses)
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = None
    payoff = (avg_win / abs(avg_loss)) if n_losses and avg_loss != 0 else None

    mean = _mean(nets)
    std = _stdev(nets)
    t_stat = (mean / (std / math.sqrt(n))) if std > 0 and n > 1 else None
    p_value = _student_t_two_sided_p(t_stat, n - 1) if t_stat is not None else None
    z_vs_50 = (win_rate - 0.5) / math.sqrt(0.25 / n)
    p_vs_50 = _normal_two_sided_p(z_vs_50)

    max_win_streak = max_loss_streak = cur_w = cur_l = 0
    for value in nets:
        if value > 0:
            cur_w += 1
            cur_l = 0
        elif value < 0:
            cur_l += 1
            cur_w = 0
        else:
            cur_w = cur_l = 0
        max_win_streak = max(max_win_streak, cur_w)
        max_loss_streak = max(max_loss_streak, cur_l)

    by_trade = sorted(trades, key=lambda e: e["net"], reverse=True)
    top1 = by_trade[0]["net"]
    top3 = sum(e["net"] for e in by_trade[:3])
    top1_share = top1 / total_net * 100.0 if total_net > 0 else None
    top3_share = top3 / total_net * 100.0 if total_net > 0 else None
    net_ex_top3 = total_net - top3

    top_trades = []
    for e in by_trade[:5]:
        top_trades.append({
            "coin": e["coin"],
            "side": e["side"],
            "kind": e["kind"],
            "start": _ms_to_date(e["start_ms"]),
            "end": _ms_to_date(e["end_ms"]) if e["end_ms"] else None,
            "hold_hours": e["hold_hours"],
            "net_usd": e["net"],
            "pnl_usd": e["pnl"],
            "fees_usd": e["fees"],
            "open_notional_usd": e["open_notional"],
        })

    by_side: dict[str, dict] = {}
    for side in ("long", "short"):
        sub = [e for e in trades if e["side"] == side and e["kind"] == "perp"]
        if not sub:
            continue
        holds = [e["hold_hours"] for e in sub if e["hold_hours"] is not None]
        by_side[side] = {
            "n": len(sub),
            "win_rate_pct": sum(1 for e in sub if e["net"] > 0) / len(sub) * 100.0,
            "net_pnl_usd": sum(e["net"] for e in sub),
            "gross_pnl_usd": sum(e["pnl"] for e in sub),
            "fees_usd": sum(e["fees"] for e in sub),
            "median_hold_hours": _median(holds) if holds else None,
        }

    by_coin_map: dict[str, list[dict]] = {}
    for e in trades:
        by_coin_map.setdefault(e["coin"], []).append(e)
    by_coin = []
    for coin, group in by_coin_map.items():
        by_coin.append({
            "coin": coin,
            "n": len(group),
            "net_pnl_usd": sum(e["net"] for e in group),
            "gross_pnl_usd": sum(e["pnl"] for e in group),
            "fees_usd": sum(e["fees"] for e in group),
            "win_rate_pct": sum(1 for e in group if e["net"] > 0) / len(group) * 100.0,
        })
    by_coin.sort(key=lambda x: abs(x["net_pnl_usd"]), reverse=True)

    hold_buckets = []
    for label, lo, hi in HOLD_BUCKETS:
        sub = [
            e for e in trades
            if e.get("hold_hours") is not None and lo <= e["hold_hours"] < hi
        ]
        if not sub:
            continue
        rois = [e["roi_pct"] for e in sub if e.get("roi_pct") is not None]
        hold_buckets.append({
            "bucket": label,
            "n": len(sub),
            "win_rate_pct": sum(1 for e in sub if e["net"] > 0) / len(sub) * 100.0,
            "net_pnl_usd": sum(e["net"] for e in sub),
            "avg_net_usd": _mean([e["net"] for e in sub]),
            "avg_roi_pct": _mean(rois) if rois else None,
        })

    roi_vals = [e["roi_pct"] for e in trades if e.get("roi_pct") is not None]
    hypo_fee = volume * fee_bps / 10_000.0
    return {
        "n_closed_trades": n,
        "n_perp_trades": sum(1 for e in trades if e["kind"] == "perp"),
        "n_spot_trades": sum(1 for e in trades if e["kind"] == "spot"),
        "n_open_trades": open_count,
        "n_entry_known": sum(1 for e in trades if e.get("entry_known")),
        "n_wins": n_wins,
        "n_losses": n_losses,
        "n_flat": len(flats),
        "win_rate_pct": win_rate * 100.0,
        "gross_pnl_usd": gross,
        "fees_usd": fees,
        "net_pnl_usd": total_net,
        "volume_usd": volume,
        "avg_trade_net_usd": mean,
        "median_trade_net_usd": _median(nets),
        "avg_roi_pct": _mean(roi_vals) if roi_vals else None,
        "median_roi_pct": _median(roi_vals) if roi_vals else None,
        "avg_win_usd": avg_win,
        "avg_loss_usd": avg_loss,
        "payoff_ratio": payoff,
        "profit_factor": profit_factor,
        "expectancy_usd": mean,
        "t_stat": t_stat,
        "p_value": p_value,
        "z_vs_coinflip_50": z_vs_50,
        "p_value_vs_coinflip_50": p_vs_50,
        "best_trade_usd": by_trade[0]["net"],
        "worst_trade_usd": by_trade[-1]["net"],
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "top1_share_pct": top1_share,
        "top3_share_pct": top3_share,
        "net_ex_top3_usd": net_ex_top3,
        "top_trades": top_trades,
        "by_side": by_side,
        "by_coin": by_coin[:12],
        "hold_buckets": hold_buckets,
        "hypo_fee_usd": hypo_fee,
        "hypo_net_pnl_usd": total_net - hypo_fee,
        "median_open_notional_usd": _median([e["open_notional"] for e in trades]),
        "mean_open_notional_usd": _mean([e["open_notional"] for e in trades]),
        "max_open_notional_usd": max(e["open_notional"] for e in trades),
    }


# --------------------------------------------------------------------------- entry timing / latency
def aggregate_entry_timing(
    entries: list[dict],
    candles_by_coin: dict[str, list[tuple[int, float]]],
    interval_ms: int = 900_000,
    lookbacks: list[tuple[str, int]] | None = None,
) -> dict:
    lookbacks = lookbacks or TIMING_LOOKBACKS
    acc = {label: {"valid": 0, "aligned": 0, "n_up": 0, "n_down": 0} for label, _ in lookbacks}
    prepared = {}
    for coin, candles in candles_by_coin.items():
        if not candles:
            continue
        closes = [c for _, c in candles]
        close_ts = [t + interval_ms for t, _ in candles]
        prepared[coin] = (close_ts, closes)
    for e in entries:
        prep = prepared.get(e["coin"])
        if not prep:
            continue
        close_ts, closes = prep
        et = e["time"]
        idx_now = bisect.bisect_right(close_ts, et) - 1
        if idx_now < 0:
            continue
        pt = closes[idx_now]
        if not math.isfinite(pt) or pt <= 0:
            continue
        direction = e["entry_direction"]
        if direction == 0:
            continue
        for label, lb_ms in lookbacks:
            idx_past = bisect.bisect_right(close_ts, et - lb_ms) - 1
            if idx_past < 0:
                continue
            pp = closes[idx_past]
            if not math.isfinite(pp) or pp <= 0 or pt == pp:
                continue
            aligned = (1 if pt > pp else -1) == direction
            acc[label]["valid"] += 1
            acc[label]["aligned"] += int(aligned)
            if direction > 0:
                acc[label]["n_up"] += 1
            else:
                acc[label]["n_down"] += 1
    by_lb = {}
    for label, _ in lookbacks:
        a = acc[label]
        n = a["valid"]
        if n == 0:
            continue
        frac = a["aligned"] / n
        z = (frac - 0.5) / math.sqrt(0.25 / n)
        total_dir = a["n_up"] + a["n_down"]
        by_lb[label] = {
            "n": n,
            "aligned_pct": frac * 100.0,
            "z_vs_50": z,
            "directional_entries_pct_long": (a["n_up"] / total_dir * 100.0) if total_dir else None,
        }
    return {"by_lookback": by_lb}


def _unique_entries(entries: list[dict]) -> list[dict]:
    """Collapse scaled fills at the same coin/timestamp/direction into one entry."""
    seen: set = set()
    out: list[dict] = []
    for e in entries:
        key = (e["coin"], e["time"], e["entry_direction"])
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def entry_timing(
    fills: list[dict],
    fetch_candles_fn,
    *,
    timing_days: int = 30,
    max_coins: int = 8,
    log=None,
) -> dict:
    entries = _unique_entries([f for f in fills if f["entry_direction"] != 0 and not f["is_spot"]])
    if not entries:
        return {"n_entries": 0, "by_lookback": {}}
    end_ms = max(f["time"] for f in entries)
    start_ms = end_ms - int(timing_days * 86_400_000)
    win = [f for f in entries if f["time"] >= start_ms]
    if not win:
        win = entries
    counts: dict[str, int] = {}
    for f in win:
        counts[f["coin"]] = counts.get(f["coin"], 0) + 1
    coins = [
        c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_coins]
    ]
    interval_ms = CANDLE_INTERVAL_MS["15m"]
    max_lb = max(ms for _, ms in TIMING_LOOKBACKS)
    candles_by_coin: dict[str, list[tuple[int, float]]] = {}
    used: list[str] = []
    skipped: list[str] = []
    for coin in coins:
        sub = [f for f in win if f["coin"] == coin]
        c_start = min(f["time"] for f in sub) - max_lb - 2 * interval_ms
        c_end = max(f["time"] for f in sub) + interval_ms
        try:
            candles = fetch_candles_fn(coin, "15m", c_start, c_end)
        except Exception as exc:  # noqa: BLE001 - best-effort timing
            if log:
                log(f"  candles {coin} failed: {exc}")
            candles = []
        if candles:
            candles_by_coin[coin] = candles
            used.append(coin)
        else:
            skipped.append(coin)
    entries_for_agg = [f for f in win if f["coin"] in candles_by_coin]
    agg = aggregate_entry_timing(entries_for_agg, candles_by_coin)
    return {
        "n_entries": len(entries),
        "n_entries_window": len(win),
        "n_entries_considered": len(entries_for_agg),
        "days_window": timing_days,
        "interval": "15m",
        "coins_used": used,
        "coins_skipped": skipped[:10],
        "by_lookback": agg["by_lookback"],
    }


def _binance_symbol_candidates(coin: str) -> list[str]:
    raw = str(coin or "").strip()
    if not raw or ":" in raw or raw.startswith("@") or not re.fullmatch(r"[A-Za-z0-9]+", raw):
        return []
    upper = raw.upper()
    candidates: list[str] = []
    if upper.startswith("K") and len(upper) > 1 and upper[1:].isalpha():
        candidates.append(f"1000{upper[1:]}USDT")
        candidates.append(f"{upper[1:]}USDT")
    candidates.append(f"{upper}USDT")
    out = []
    for c in candidates:
        if c not in out:
            out.append(c)
    return out


def _parse_binance_1s_zip(blob: bytes) -> tuple[list[int], list[float]]:
    times: list[int] = []
    closes: list[float] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile as exc:
        raise WalletError(f"bad Binance 1s zip: {exc}") from exc
    with zf:
        names = zf.namelist()
        if not names:
            return times, closes
        with zf.open(names[0]) as fh:
            for idx, raw_line in enumerate(fh):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 5:
                    continue
                try:
                    open_time = int(float(parts[0]))
                    close = float(parts[4])
                except ValueError:
                    # header row
                    continue
                if open_time > 10**14:  # microseconds -> milliseconds
                    open_time //= 1000
                elif open_time < 10**11:  # seconds -> milliseconds
                    open_time *= 1000
                if math.isfinite(close) and close > 0:
                    times.append(open_time)
                    closes.append(close)
    return times, closes


def fetch_binance_1s(
    symbol: str,
    date_str: str,
    *,
    refresh: bool = False,
    cache_root: Path,
    log=None,
) -> tuple[list[int], list[float]] | None:
    cache = cache_root / "latency" / f"{symbol}-1s-{date_str}.json.gz"
    cached = None if refresh else _cache_read(cache)
    if isinstance(cached, dict) and "times" in cached:
        times = cached.get("times") or []
        closes = cached.get("closes") or []
        if not times:
            return None
        return [int(t) for t in times], [float(c) for c in closes]
    url = f"{BINANCE_VISION_KLINES}/{symbol}/1s/{symbol}-1s-{date_str}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "kestrel-wallet/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            blob = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            _cache_write(cache, {"times": [], "closes": []})
            return None
        if log:
            log(f"  binance 1s {symbol} {date_str} HTTP {exc.code}")
        return None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if log:
            log(f"  binance 1s {symbol} {date_str} failed: {exc}")
        return None
    times, closes = _parse_binance_1s_zip(blob)
    _cache_write(cache, {"times": times, "closes": closes})
    if not times:
        return None
    return times, closes


def latency_alignment(
    fills: list[dict],
    fetch_1s_fn,
    *,
    latency_days: int = 3,
    max_coins: int = 5,
    log=None,
) -> dict:
    entries = _unique_entries([f for f in fills if f["entry_direction"] != 0 and not f["is_spot"]])
    if not entries:
        return {"n_entries": 0, "n_evaluated": 0, "by_lookback": {}}
    end_ms = max(f["time"] for f in entries)
    start_ms = end_ms - int(latency_days * 86_400_000)
    win = [f for f in entries if f["time"] >= start_ms]
    if not win:
        win = entries
    counts: dict[str, int] = {}
    for f in win:
        counts[f["coin"]] = counts.get(f["coin"], 0) + 1
    coins = [
        c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_coins]
    ]
    acc = {label: {"valid": 0, "aligned": 0} for label, _ in LATENCY_LOOKBACKS}
    coins_used: list[str] = []
    coins_skipped: list[str] = []
    dates_covered: set[str] = set()
    dates_missing: set[str] = set()
    n_evaluated = 0
    for coin in coins:
        candidates = _binance_symbol_candidates(coin)
        if not candidates:
            coins_skipped.append(coin)
            continue
        sub = [f for f in win if f["coin"] == coin]
        dates = sorted({_ms_to_date(f["time"]) for f in sub})
        # choose first symbol with any data on requested dates
        symbol_data: dict[str, tuple[list[int], list[float]]] = {}
        chosen_symbol = None
        for symbol in candidates:
            temp: dict[str, tuple[list[int], list[float]]] = {}
            for date_str in dates:
                data = fetch_1s_fn(symbol, date_str)
                if data:
                    temp[date_str] = data
                else:
                    dates_missing.add(date_str)
            if temp:
                chosen_symbol = symbol
                symbol_data = temp
                break
        if not chosen_symbol:
            coins_skipped.append(coin)
            continue
        coins_used.append(coin)
        for date_str in symbol_data:
            dates_covered.add(date_str)
        for f in sub:
            data = symbol_data.get(_ms_to_date(f["time"]))
            if not data:
                continue
            times, closes = data
            et = f["time"]
            idx_now = bisect.bisect_right(times, et) - 1
            if idx_now < 0:
                continue
            pt = closes[idx_now]
            direction = f["entry_direction"]
            matched = False
            for label, lb_ms in LATENCY_LOOKBACKS:
                idx_past = bisect.bisect_right(times, et - lb_ms) - 1
                if idx_past < 0:
                    continue
                pp = closes[idx_past]
                if pt == pp or pp <= 0:
                    continue
                aligned = (1 if pt > pp else -1) == direction
                acc[label]["valid"] += 1
                acc[label]["aligned"] += int(aligned)
                matched = True
            if matched:
                n_evaluated += 1
    by_lb = {}
    for label, _ in LATENCY_LOOKBACKS:
        a = acc[label]
        n = a["valid"]
        if n == 0:
            continue
        frac = a["aligned"] / n
        z = (frac - 0.5) / math.sqrt(0.25 / n)
        by_lb[label] = {
            "n": n,
            "aligned_pct": frac * 100.0,
            "z_vs_50": z,
        }
    return {
        "n_entries": len(win),
        "n_evaluated": n_evaluated,
        "days_window": latency_days,
        "coins_used": coins_used,
        "coins_skipped": coins_skipped[:10],
        "dates_covered": sorted(dates_covered),
        "dates_missing": sorted(dates_missing),
        "by_lookback": by_lb,
    }


# --------------------------------------------------------------------------- behavior / regime
def build_summary(fills: list[dict], truncated: bool, address: str, days: int) -> dict:
    if not fills:
        return {"n_fills": 0, "wallet": address, "truncated": truncated}
    perp = [f for f in fills if not f["is_spot"]]
    spot = [f for f in fills if f["is_spot"]]
    times = [f["time"] for f in fills]
    counts: dict[str, int] = {}
    for f in fills:
        counts[f["coin"]] = counts.get(f["coin"], 0) + 1
    top_coin = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else None
    total_notional = sum(f["notional"] for f in fills)
    maker = [f for f in fills if not f["crossed"]]
    maker_notional = sum(f["notional"] for f in maker)
    tickets = [f["notional"] for f in fills]
    return {
        "wallet": address,
        "n_fills": len(fills),
        "n_regular_fills": sum(1 for f in fills if f["source"] == "fill"),
        "n_twap_fills": sum(1 for f in fills if f["source"] == "twap"),
        "n_coins": len(counts),
        "n_perp_coins": len({f["coin"] for f in perp}),
        "n_spot_coins": len({f["coin"] for f in spot}),
        "start": _ms_to_date(min(times)),
        "end": _ms_to_date(max(times)),
        "volume_usd": total_notional,
        "perp_volume_usd": sum(f["notional"] for f in perp),
        "spot_volume_usd": sum(f["notional"] for f in spot),
        "avg_ticket": _mean(tickets),
        "median_ticket": _median(tickets),
        "maker_pct": len(maker) / len(fills) * 100.0,
        "maker_volume_pct": (maker_notional / total_notional * 100.0) if total_notional else None,
        "top_coin": top_coin,
        "top_coin_fill_pct": (counts[top_coin] / len(fills) * 100.0) if top_coin else None,
        "truncated": truncated,
        "lookback_days": days,
    }


def build_behavior(summary: dict, closed: list[dict], opened: list[dict], fills: list[dict]) -> dict:
    out: dict = {}
    if not fills:
        return out
    if closed:
        start = datetime.strptime(summary["start"], "%Y-%m-%d")
        end = datetime.strptime(summary["end"], "%Y-%m-%d")
        span_days = max(1.0, (end - start).days + 1.0)
        months = span_days / 30.44
        out["trades_per_month"] = len(closed) / max(months, 0.1)
        holds = [e["hold_hours"] for e in closed if e.get("hold_hours") is not None]
        out["median_hold_hours"] = _median(holds) if holds else None
        out["mean_hold_hours"] = _mean(holds) if holds else None
        notions = [e["open_notional"] for e in closed]
        out["median_open_notional_usd"] = _median(notions)
        out["mean_open_notional_usd"] = _mean(notions)
        out["max_open_notional_usd"] = max(notions) if notions else None
        med_h = out["median_hold_hours"] or 0.0
        if med_h >= 24 * 7:
            base = "position / macro swing"
        elif med_h >= 24:
            base = "swing"
        elif med_h >= 1:
            base = "intraday"
        else:
            base = "high-frequency scalper"
        n_coins = summary.get("n_coins", 0)
        if n_coins == 1:
            base = f"{summary.get('top_coin', 'single-coin')}-only {base}"
        elif n_coins >= 20:
            base = f"multi-coin ({n_coins} coins) {base}"
        else:
            base = f"{n_coins}-coin {base}"
        if out["trades_per_month"] >= 50:
            base = "high-turnover " + base
        elif out["trades_per_month"] <= 3:
            base = "low-frequency " + base
        out["style_label"] = base

        perp_closed = [e for e in closed if e["kind"] == "perp"]
        long_short = {}
        for side in ("long", "short"):
            sub = [e for e in perp_closed if e["side"] == side]
            if not sub:
                continue
            holds_s = [e["hold_hours"] for e in sub if e.get("hold_hours") is not None]
            long_short[side] = {
                "n": len(sub),
                "win_rate_pct": sum(1 for e in sub if e["net"] > 0) / len(sub) * 100.0,
                "net_pnl_usd": sum(e["net"] for e in sub),
                "gross_pnl_usd": sum(e["pnl"] for e in sub),
                "median_hold_hours": _median(holds_s) if holds_s else None,
            }
        out["long_short"] = long_short
    out["n_open_episodes"] = len(opened)

    fills_by_coin: dict[str, list[dict]] = {}
    for f in fills:
        fills_by_coin.setdefault(f["coin"], []).append(f)
    top_coins = []
    for coin, group in fills_by_coin.items():
        top_coins.append({
            "coin": coin,
            "fills": len(group),
            "fill_share_pct": len(group) / len(fills) * 100.0,
            "volume_usd": sum(f["notional"] for f in group),
        })
    top_coins.sort(key=lambda r: (-r["fills"], r["coin"]))
    out["top_coins"] = top_coins[:10]
    return out


def parse_portfolio(portfolio) -> dict:
    out: dict = {}
    if not isinstance(portfolio, list):
        return out
    by_name = {}
    for item in portfolio:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            by_name[item[0]] = item[1]
    for name in ("allTime", "month", "week", "day", "perpAllTime"):
        row = by_name.get(name)
        if not row:
            continue
        pnl_hist = row.get("pnlHistory") or []
        av_hist = row.get("accountValueHistory") or []
        out[name] = {
            "pnl_usd": _safe_float(pnl_hist[-1][1]) if pnl_hist else None,
            "account_value_usd": _safe_float(av_hist[-1][1]) if av_hist else None,
            "vlm_usd": _safe_float(row.get("vlm")) if row.get("vlm") is not None else None,
        }
    return out


def parse_live(account: dict) -> dict:
    ch = account.get("clearinghouse") or {}
    margin = ch.get("marginSummary") or {}
    cross = ch.get("crossMarginSummary") or {}
    positions = []
    for ap in (ch.get("assetPositions") or []):
        p = ap.get("position", ap) if isinstance(ap, dict) else {}
        if not isinstance(p, dict):
            continue
        szi = _safe_float(p.get("szi"))
        lev = p.get("leverage") or {}
        positions.append({
            "coin": p.get("coin"),
            "side": "long" if szi > 0 else ("short" if szi < 0 else "flat"),
            "size": abs(szi),
            "signed_size": szi,
            "entry_px": _safe_float(p.get("entryPx")),
            "position_value_usd": _safe_float(p.get("positionValue")),
            "unrealized_pnl_usd": _safe_float(p.get("unrealizedPnl")),
            "leverage": lev.get("value") if isinstance(lev, dict) else None,
            "leverage_type": lev.get("type") if isinstance(lev, dict) else None,
            "liquidation_px": _safe_float(p.get("liquidationPx")) if p.get("liquidationPx") is not None else None,
            "margin_used_usd": _safe_float(p.get("marginUsed")),
        })
    spot = account.get("spot") or {}
    spot_balances = []
    usdc = 0.0
    for b in (spot.get("balances") or []):
        coin = b.get("coin")
        total = _safe_float(b.get("total"))
        if str(coin).upper() == "USDC":
            usdc += total
        if total > 0:
            spot_balances.append({"coin": coin, "total": total})
    open_orders = account.get("open_orders") or []
    if not isinstance(open_orders, list):
        open_orders = []
    open_order_notional = 0.0
    for o in open_orders:
        if isinstance(o, dict):
            open_order_notional += abs(_safe_float(o.get("sz")) * _safe_float(o.get("limitPx")))
    return {
        "account_value_usd": _safe_float(margin.get("accountValue")),
        "cross_account_value_usd": _safe_float(cross.get("accountValue")),
        "withdrawable_usd": _safe_float(ch.get("withdrawable")),
        "total_notional_usd": _safe_float(margin.get("totalNtlPos")),
        "total_margin_used_usd": _safe_float(margin.get("totalMarginUsed")),
        "spot_usdc": usdc,
        "spot_tokens_non_usdc": len([b for b in spot_balances if str(b["coin"]).upper() != "USDC"]),
        "spot_other_balances": [b for b in spot_balances if str(b["coin"]).upper() != "USDC"][:8],
        "positions": positions,
        "n_positions": len(positions),
        "open_orders_count": len(open_orders),
        "open_orders_notional_usd": open_order_notional,
        "unrealized_pnl_usd": sum(p["unrealized_pnl_usd"] for p in positions),
    }


def build_daily(fills: list[dict], funding: list[dict]) -> list[dict]:
    if not fills and not funding:
        return []
    by_date: dict[str, dict] = {}
    for f in fills:
        d = _ms_to_date(f["time"])
        row = by_date.setdefault(d, {
            "d_closed": 0.0, "d_fees": 0.0, "d_funding": 0.0,
            "d_volume": 0.0, "fill_count": 0, "funding_count": 0,
        })
        row["d_closed"] += f["closedPnl"]
        row["d_fees"] += f["fee"]
        row["d_volume"] += f["notional"]
        row["fill_count"] += 1
    for fu in funding:
        d = _ms_to_date(fu["time"])
        row = by_date.setdefault(d, {
            "d_closed": 0.0, "d_fees": 0.0, "d_funding": 0.0,
            "d_volume": 0.0, "fill_count": 0, "funding_count": 0,
        })
        row["d_funding"] += fu["usdc"]
        row["funding_count"] += 1
    start = datetime.strptime(min(by_date), "%Y-%m-%d")
    end = datetime.strptime(max(by_date), "%Y-%m-%d")
    rows = []
    day = start
    cum_net = 0.0
    cum_gross = 0.0
    while day <= end:
        ds = day.strftime("%Y-%m-%d")
        r = by_date.get(ds, {
            "d_closed": 0.0, "d_fees": 0.0, "d_funding": 0.0,
            "d_volume": 0.0, "fill_count": 0, "funding_count": 0,
        })
        d_gross = r["d_closed"] - r["d_fees"]
        d_net = d_gross + r["d_funding"]
        cum_net += d_net
        cum_gross += d_gross
        rows.append({
            "date": ds,
            "d_closed": r["d_closed"],
            "d_fees": r["d_fees"],
            "d_funding": r["d_funding"],
            "d_volume": r["d_volume"],
            "fill_count": r["fill_count"],
            "d_gross": d_gross,
            "d_net": d_net,
            "cum_net": cum_net,
            "cum_gross": cum_gross,
        })
        day += timedelta(days=1)
    return rows


def analyze_regime(
    daily: list[dict],
    fills: list[dict],
    funding: list[dict],
    account: dict,
    *,
    fetch_rv_fn=None,
) -> dict:
    live = parse_live(account)
    portfolio = parse_portfolio(account.get("portfolio"))
    out: dict = {"daily_rows": len(daily), "live": live, "portfolio": portfolio}
    if not daily:
        return out
    start_date = daily[0]["date"]
    end_date = daily[-1]["date"]
    rv = fetch_rv_fn(start_date, end_date) if fetch_rv_fn else {}
    merged = []
    for row in daily:
        rv_row = rv.get(row["date"]) or {}
        merged.append({
            **row,
            "rv_daily": rv_row.get("rv_daily"),
            "rv7": rv_row.get("rv7"),
        })
    # forward-fill rv7 within merged
    last_rv7 = None
    for row in merged:
        if row["rv7"] is not None:
            last_rv7 = row["rv7"]
        elif last_rv7 is not None:
            row["rv7"] = last_rv7

    end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    cut30 = (end_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    cut60 = (end_dt - timedelta(days=60)).strftime("%Y-%m-%d")
    cut90 = (end_dt - timedelta(days=90)).strftime("%Y-%m-%d")
    tail30 = [r for r in daily if cut30 < r["date"] <= end_date]
    prev30 = [r for r in daily if cut60 < r["date"] <= cut30]
    tail90 = [r for r in daily if cut90 < r["date"] <= end_date]
    gross = sum(r["d_closed"] for r in daily)
    fees = sum(r["d_fees"] for r in daily)
    fund = sum(r["d_funding"] for r in daily)
    net = sum(r["d_net"] for r in daily)
    volume = sum(r["d_volume"] for r in daily)
    daily_nets = [r["d_net"] for r in daily]
    daily_std = _stdev(daily_nets)
    sharpe = (mean_nets / daily_std * math.sqrt(365)) if daily_std > 0 and (mean_nets := _mean(daily_nets)) else None
    peak = None
    max_dd = 0.0
    for r in daily:
        if peak is None or r["cum_net"] > peak:
            peak = r["cum_net"]
        dd = peak - r["cum_net"]
        if dd > max_dd:
            max_dd = dd
    out.update({
        "start": start_date,
        "end": end_date,
        "gross_closed_pnl_usd": gross,
        "fees_total_usd": fees,
        "funding_total_usd": fund,
        "net_realized_pnl_usd": net,
        "fee_share_of_gross_pct": (fees / gross * 100.0) if gross > 0 else None,
        "fee_bps_of_volume": (fees / volume * 10_000.0) if volume > 0 else None,
        "funding_share_of_gross_pct": (fund / gross * 100.0) if gross > 0 else None,
        "last30_net_pnl_usd": sum(r["d_net"] for r in tail30),
        "prev30_net_pnl_usd": sum(r["d_net"] for r in prev30) if prev30 else None,
        "last90_net_pnl_usd": sum(r["d_net"] for r in tail90),
        "last30_win_days_pct": (
            sum(1 for r in tail30 if r["d_net"] > 0) / len(tail30) * 100.0
            if tail30 else None
        ),
        "positive_days_pct": (
            sum(1 for r in daily if r["d_net"] > 0) / len(daily) * 100.0
            if daily else None
        ),
        "worst_day_usd": min(daily_nets),
        "best_day_usd": max(daily_nets),
        "max_drawdown_usd": max_dd,
        "sharpe_daily_ann": sharpe,
    })
    if fills:
        last_ms = max(f["time"] for f in fills)
        out["days_since_last_trade"] = (_now_ms() - last_ms) / 86_400_000.0
        out["last_fill_utc"] = _ms_to_iso(last_ms)
    else:
        out["days_since_last_trade"] = None
        out["last_fill_utc"] = None

    valid_rv = [r for r in merged if r["rv7"] is not None and r["rv_daily"] is not None]
    if len(valid_rv) >= 6:
        out["corr_daily_pnl_vs_rv7"] = _pearson(
            [r["d_net"] for r in valid_rv], [r["rv7"] for r in valid_rv]
        )
        out["corr_daily_pnl_vs_rv"] = _pearson(
            [r["d_net"] for r in valid_rv], [r["rv_daily"] for r in valid_rv]
        )
        ordered = sorted(valid_rv, key=lambda r: (r["rv7"], r["date"]))
        n = len(ordered)
        cuts = [0, max(1, n // 3), max(2, (2 * n) // 3), n]
        labels = ["low_vol", "mid_vol", "high_vol"]
        terciles = {}
        for label, lo, hi in zip(labels, cuts[:-1], cuts[1:]):
            group = ordered[lo:hi]
            if not group:
                continue
            terciles[label] = {
                "n": len(group),
                "mean_daily_pnl": _mean([r["d_net"] for r in group]),
                "win_days_pct": sum(1 for r in group if r["d_net"] > 0) / len(group) * 100.0,
            }
        out["by_vol_tercile"] = terciles
        out["rv_days_covered"] = len(valid_rv)
    else:
        out["by_vol_tercile"] = {}
        out["rv_days_covered"] = len(valid_rv)
    return out


# --------------------------------------------------------------------------- verdicts / report
def build_verdicts(m: dict) -> list[str]:
    summary = m.get("summary") or {}
    behavior = m.get("behavior") or {}
    skill = m.get("skill") or {}
    regime = m.get("regime") or {}
    timing = m.get("entry_timing") or {}
    latency = m.get("latency") or {}
    v: list[str] = []
    if not summary.get("n_fills"):
        return ["**No fills** in the lookback window."]

    maker = (
        f", {summary['maker_pct']:.0f}% maker fills"
        if summary.get("maker_pct") is not None else ""
    )
    v.append(
        f"**{behavior.get('style_label', 'Trader')}**: "
        f"{skill.get('n_closed_trades', 0):,} closed trades, "
        f"median hold {_fmt_hours(behavior.get('median_hold_hours'))}{maker}."
    )

    long_short = behavior.get("long_short") or {}
    if "long" in long_short and "short" in long_short:
        longs, shorts = long_short["long"], long_short["short"]
        if shorts["net_pnl_usd"] >= longs["net_pnl_usd"]:
            bias, hi, lo = "Short-biased", shorts, longs
            hi_name, lo_name = "shorts", "longs"
        else:
            bias, hi, lo = "Long-biased", longs, shorts
            hi_name, lo_name = "longs", "shorts"
        v.append(
            f"**{bias}**: {hi_name} net ${hi['net_pnl_usd']:,.0f} "
            f"({hi['win_rate_pct']:.0f}% win, n={hi['n']}) vs "
            f"{lo_name} net ${lo['net_pnl_usd']:,.0f} "
            f"({lo['win_rate_pct']:.0f}% win, n={lo['n']})."
        )

    n = skill.get("n_closed_trades", 0)
    if n >= 10 and skill.get("t_stat") is not None:
        t = skill["t_stat"]
        p = skill.get("p_value")
        pf = skill.get("profit_factor")
        pf_s = "∞" if pf == float("inf") else _fmt(pf, 2)
        if p is not None and p < 0.05 and skill.get("net_pnl_usd", 0) > 0:
            v.append(
                f"**Statistically positive edge**: net ${skill['net_pnl_usd']:,.0f} over "
                f"{n} trades, win {skill['win_rate_pct']:.1f}%, PF {pf_s}, "
                f"t={t:.2f} (p={p:.3f})."
            )
        elif p is not None and p < 0.05 and skill.get("net_pnl_usd", 0) < 0:
            v.append(
                f"**Statistically negative**: t={t:.2f} (p={p:.4f}); "
                f"net ${skill['net_pnl_usd']:,.0f} over {n} trades."
            )
        else:
            v.append(
                f"**Skill not statistically proven**: {n} trades, "
                f"win {skill['win_rate_pct']:.1f}%, PF {pf_s}, "
                f"t={t:.2f} (p={_fmt(p, 3)})."
            )
    elif n > 0:
        v.append(
            f"**Too few trades to judge skill**: {n} closed trades, "
            f"net ${skill.get('net_pnl_usd', 0):,.0f}."
        )

    top3 = skill.get("top3_share_pct")
    if n >= 5 and top3 is not None and (top3 >= 40 or (skill.get("top1_share_pct") or 0) >= 20):
        v.append(
            f"**Lumpy PnL**: top trade = {_fmt(skill.get('top1_share_pct'), 0)}% and "
            f"top 3 = {_fmt(top3, 0)}% of net; net ex-top-3 "
            f"{_fmt(skill.get('net_ex_top3_usd'), 0, True)}."
        )

    gross = regime.get("gross_closed_pnl_usd")
    fees = regime.get("fees_total_usd")
    if gross is not None and fees is not None:
        if gross > 0:
            v.append(
                f"**Fees eat {fees / gross * 100.0:.0f}% of gross trading profit** "
                f"(API: gross ${gross:,.0f}, fees ${fees:,.0f})."
            )
        elif fees > 0:
            v.append(
                f"**Fees exceed gross trading profit** "
                f"(API: gross ${gross:,.0f}, fees ${fees:,.0f})."
            )

    last30 = regime.get("last30_net_pnl_usd")
    if last30 is not None:
        end = regime.get("end", "")
        prev = regime.get("prev30_net_pnl_usd")
        if last30 >= 0:
            v.append(
                f"**Net positive recently**: last 30d of data (ending {end}) net "
                f"${last30:,.0f} vs prior 30d {_fmt(prev, 0, True)}."
            )
        else:
            v.append(
                f"**Net negative recently**: last 30d of data (ending {end}) net "
                f"${last30:,.0f} vs prior 30d {_fmt(prev, 0, True)}."
            )

    live = regime.get("live") or {}
    positions = live.get("positions") or []
    if live.get("account_value_usd") is not None:
        acct = live.get("account_value_usd") or 0.0
        notional = live.get("total_notional_usd") or 0.0
        lev = (notional / acct) if acct > 0 else 0.0
        parts = []
        for p in positions[:5]:
            parts.append(
                f"{p['side']} {p['coin']} (${p['position_value_usd']:,.0f}, "
                f"uPnL ${p['unrealized_pnl_usd']:,.0f})"
            )
        detail = "; ".join(parts) if parts else "flat"
        v.append(
            f"**Live exposure**: ${acct:,.0f} account value, ${notional:,.0f} "
            f"notional across {len(positions)} position(s) (~{lev:.1f}x gross); {detail}."
        )

    tc = regime.get("by_vol_tercile") or {}
    if "high_vol" in tc and "low_vol" in tc and regime.get("corr_daily_pnl_vs_rv7") is not None:
        v.append(
            f"**Vol regime dependence**: mean daily net PnL high-vol "
            f"{_fmt(tc['high_vol']['mean_daily_pnl'], 1, True)} vs low-vol "
            f"{_fmt(tc['low_vol']['mean_daily_pnl'], 1, True)} "
            f"(corr with BTC 7d RV: {_fmt(regime.get('corr_daily_pnl_vs_rv7'), 2)})."
        )

    lat = latency.get("by_lookback") or {}
    if "10s" in lat and lat["10s"]["n"] > 0:
        row = lat["10s"]
        label = "Latency-aligned speed bot" if row["aligned_pct"] >= 60 else "Latency timing"
        v.append(
            f"**{label}**: {row['aligned_pct']:.0f}% of entries matched the prior "
            f"10s Binance move (n={row['n']:,}, z={row['z_vs_50']:.1f})."
        )

    tlb = timing.get("by_lookback") or {}
    if "15m" in tlb:
        row = tlb["15m"]
        if row["aligned_pct"] >= 50:
            v.append(
                f"**Momentum entry timing**: {row['aligned_pct']:.0f}% of entries "
                f"followed the prior 15m move (n={row['n']:,}, z={row['z_vs_50']:.1f})."
            )
        else:
            v.append(
                f"**Fading entry timing**: {row['aligned_pct']:.0f}% of entries "
                f"followed the prior 15m move, i.e. faded it "
                f"(n={row['n']:,}, z={row['z_vs_50']:.1f})."
            )
    return v


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def render_report(m: dict) -> str:
    summary = m.get("summary") or {}
    behavior = m.get("behavior") or {}
    skill = m.get("skill") or {}
    regime = m.get("regime") or {}
    timing = m.get("entry_timing") or {}
    latency = m.get("latency") or {}
    window = m.get("window") or {}
    lines: list[str] = []
    addr = m.get("wallet", "")
    lines.append(f"# Hyperliquid wallet analysis — `{addr}`")
    lines.append("")
    meta = (
        f"Generated {m.get('generated_at', '')} · Hyperliquid public API"
    )
    if summary.get("n_fills"):
        meta += f" · window: {summary.get('start')} → {summary.get('end')}"
    if summary.get("truncated"):
        meta += " (truncated)"
    lines.append(meta)
    lines.append("")
    if m.get("network") and m.get("network") != "mainnet":
        lines.append(f"Network: **{m.get('network')}**")
        lines.append("")

    lines.append("## Verdict")
    for bullet in build_verdicts(m):
        lines.append(f"- {bullet}")
    lines.append("")

    if not summary.get("n_fills"):
        lines.append("## 1) What does it do?")
        lines.append(f"- No fills found in the lookback window ({window.get('days')} days).")
        lines.append("")
        live = regime.get("live") or {}
        if live:
            lines.append("## Live state")
            lines.append(
                f"- Account value {_fmt(live.get('account_value_usd'), 0, True)}, "
                f"notional {_fmt(live.get('total_notional_usd'), 0, True)}, "
                f"{live.get('n_positions', 0)} position(s)."
            )
        return "\n".join(lines) + "\n"

    # Section 1: behavior
    lines.append("## 1) What does it do?")
    lines.append("")
    twap_note = (
        f" ({summary['n_regular_fills']:,} regular + {summary['n_twap_fills']:,} TWAP)"
        if summary.get("n_twap_fills") else " (regular fills only)"
    )
    lines.append(
        f"- Fills: **{summary['n_fills']:,}** across **{summary['n_coins']}** instruments, "
        f"{summary['start']} → {summary['end']}{twap_note}."
    )
    lines.append(
        f"- Volume: **{_fmt(summary['volume_usd'], 0, True)}** "
        f"(perp {_fmt(summary['perp_volume_usd'], 0, True)} / spot "
        f"{_fmt(summary['spot_volume_usd'], 0, True)}) · maker "
        f"{_fmt(summary.get('maker_pct'), 0)}% of fills · median ticket "
        f"{_fmt(summary.get('median_ticket'), 2, True)} (mean "
        f"{_fmt(summary.get('avg_ticket'), 2, True)})."
    )
    lines.append(
        f"- Closed round-trip trades: **{skill.get('n_closed_trades', 0):,}** "
        f"({skill.get('n_perp_trades', 0):,} perp / {skill.get('n_spot_trades', 0):,} spot); "
        f"{skill.get('n_open_trades', 0):,} open in data; "
        f"{_fmt(behavior.get('trades_per_month'), 1)} trades/month; median hold "
        f"**{_fmt_hours(behavior.get('median_hold_hours'))}** "
        f"(median entry notional {_fmt(behavior.get('median_open_notional_usd'), 0, True)})."
    )
    top_coins = behavior.get("top_coins") or []
    if top_coins:
        parts = [
            f"`{c['coin']}` {c['fill_share_pct']:.0f}%" for c in top_coins[:8]
        ]
        lines.append(f"- Top instruments by fill count: {', '.join(parts)}.")
    long_short = behavior.get("long_short") or {}
    if long_short:
        parts = []
        for side in ("long", "short"):
            row = long_short.get(side)
            if not row:
                continue
            parts.append(
                f"{side}s: {row['n']} trades, {row['win_rate_pct']:.0f}% win, "
                f"net ${row['net_pnl_usd']:,.0f}"
            )
        lines.append(f"- Perp direction breakdown: {'; '.join(parts)}.")
    lines.append("")

    tlb = timing.get("by_lookback") or {}
    if tlb:
        lines.append(
            f"Entry timing vs prior price move (perp entries, {timing.get('interval', '15m')} "
            f"candles, {timing.get('n_entries_considered', 0):,} entries on "
            f"{len(timing.get('coins_used') or [])} coin(s)):"
        )
        lines.append("")
        lines.extend(_table(
            ["Lookback", "N", "Aligned %", "z vs 50%"],
            [
                [label, f"{row['n']:,}", f"{row['aligned_pct']:.1f}%", f"{row['z_vs_50']:.1f}"]
                for label, row in tlb.items()
            ],
        ))
        lines.append("")
        lines.append(
            "  *Aligned means the entry direction matched the prior price move (momentum); "
            "below 50% means fading.*"
        )
        lines.append("")

    lat = latency.get("by_lookback") or {}
    if lat:
        lines.append(
            f"Latency alignment vs Binance 1s moves "
            f"({latency.get('n_entries', 0):,} entries, {latency.get('n_evaluated', 0):,} "
            f"evaluated, {len(latency.get('coins_used') or [])} coin(s), "
            f"dates: {', '.join(latency.get('dates_covered') or []) or 'n/a'}):"
        )
        lines.append("")
        lines.extend(_table(
            ["Lookback", "N", "Aligned %", "z vs 50%"],
            [
                [label, f"{row['n']:,}", f"{row['aligned_pct']:.1f}%", f"{row['z_vs_50']:.1f}"]
                for label, row in lat.items()
            ],
        ))
        lines.append("")
        if latency.get("dates_missing"):
            lines.append(
                f"  *Missing 1s files (e.g. current day not yet published): "
                f"{', '.join(latency['dates_missing'][:5])}.*"
            )
            lines.append("")

    # Section 2: skill
    lines.append("## 2) Skill or luck?")
    lines.append("")
    if skill.get("n_closed_trades", 0) == 0:
        lines.append("- No closed round-trip trades reconstructed.")
    else:
        lines.append(
            f"- Closed trades: **{skill['n_closed_trades']:,}** "
            f"({skill.get('n_entry_known', 0):,} with entry data); win rate "
            f"**{skill['win_rate_pct']:.1f}%** ({skill['n_wins']}W/{skill['n_losses']}L/"
            f"{skill['n_flat']} flat)."
        )
        lines.append(
            f"- Net trade PnL (closedPnl − fees; funding excluded): "
            f"**{_fmt(skill['net_pnl_usd'], 0, True)}** (gross "
            f"{_fmt(skill['gross_pnl_usd'], 0, True)}, fees "
            f"{_fmt(skill['fees_usd'], 0, True)}); avg win "
            f"{_fmt(skill['avg_win_usd'], 0, True)} vs avg loss "
            f"{_fmt(skill['avg_loss_usd'], 0, True)}."
        )
        pf = skill.get("profit_factor")
        pf_s = "∞" if pf == float("inf") else _fmt(pf, 2)
        lines.append(
            f"- Profit factor **{pf_s}** · payoff {_fmt(skill.get('payoff_ratio'), 2)} · "
            f"expectancy {_fmt(skill.get('expectancy_usd'), 0, True)}/trade · "
            f"avg ROI {_fmt(skill.get('avg_roi_pct'), 2)}% · best "
            f"{_fmt(skill.get('best_trade_usd'), 0, True)} / worst "
            f"{_fmt(skill.get('worst_trade_usd'), 0, True)}."
        )
        lines.append(
            f"- t-test vs zero (net PnL): t = **{_fmt(skill.get('t_stat'), 2)}**, "
            f"p = **{_fmt(skill.get('p_value'), 4)}** (n={skill['n_closed_trades']:,}). "
            f"Win-rate vs coin flip 50%: z = {_fmt(skill.get('z_vs_coinflip_50'), 2)}, "
            f"p = {_fmt(skill.get('p_value_vs_coinflip_50'), 4)}."
        )
        lines.append(
            f"- Concentration: top trade = **{_fmt(skill.get('top1_share_pct'), 0)}%**, "
            f"top 3 = **{_fmt(skill.get('top3_share_pct'), 0)}%** of net; net ex-top-3 = "
            f"{_fmt(skill.get('net_ex_top3_usd'), 0, True)} · max streaks "
            f"{skill.get('max_win_streak')}W / {skill.get('max_loss_streak')}L."
        )
        lines.append(
            f"- Hypothetical extra fee {m.get('fee_bps', 0):g} bps on closed-trade volume "
            f"({_fmt(skill.get('volume_usd'), 0, True)}) → "
            f"{_fmt(skill.get('hypo_fee_usd'), 0, True)} "
            f"(net {_fmt(skill.get('hypo_net_pnl_usd'), 0, True)})."
        )
        lines.append("")
        if skill.get("top_trades"):
            lines.extend(_table(
                ["Top trades", "Side", "Entry → Exit", "Hold", "Net PnL"],
                [
                    [
                        f"`{t['coin']}`", t["side"],
                        f"{t['start']} → {t['end'] or 'open'}",
                        _fmt_hours(t["hold_hours"]),
                        _fmt(t["net_usd"], 0, True),
                    ]
                    for t in skill["top_trades"]
                ],
            ))
            lines.append("")
        tf = tlb  # noqa: F841 - keep report local structure readable
        if skill.get("by_side"):
            lines.append("Direction breakdown (perp closed trades):")
            for side, row in skill["by_side"].items():
                lines.append(
                    f"- {side}: n={row['n']}, win {row['win_rate_pct']:.1f}%, "
                    f"net {_fmt(row['net_pnl_usd'], 0, True)}, median hold "
                    f"{_fmt_hours(row.get('median_hold_hours'))}."
                )
            lines.append("")
        if skill.get("by_coin"):
            lines.append("Top instruments by |net PnL|:")
            for row in skill["by_coin"][:8]:
                lines.append(
                    f"- `{row['coin']}`: n={row['n']}, win {row['win_rate_pct']:.0f}%, "
                    f"net {_fmt(row['net_pnl_usd'], 0, True)}, fees "
                    f"{_fmt(row['fees_usd'], 0, True)}."
                )
            lines.append("")
        if skill.get("hold_buckets"):
            lines.extend(_table(
                ["Hold bucket", "N", "Win rate", "Net PnL", "Avg net", "Avg ROI"],
                [
                    [
                        b["bucket"], b["n"], f"{b['win_rate_pct']:.1f}%",
                        _fmt(b["net_pnl_usd"], 0, True),
                        _fmt(b["avg_net_usd"], 0, True),
                        f"{_fmt(b.get('avg_roi_pct'), 1)}%",
                    ]
                    for b in skill["hold_buckets"]
                ],
            ))
            lines.append("")

    # Section 3: regime
    lines.append("## 3) Does it still work?")
    lines.append("")
    portfolio = regime.get("portfolio") or {}
    if portfolio:
        parts = []
        for name in ("allTime", "month", "week", "day"):
            row = portfolio.get(name)
            if row and row.get("pnl_usd") is not None:
                parts.append(f"{name} PnL {_fmt(row['pnl_usd'], 0, True)}")
        if parts:
            lines.append(
                "- Hyperliquid portfolio endpoint (may include unrealized/account timing): "
                + "; ".join(parts) + "."
            )
    if regime.get("gross_closed_pnl_usd") is not None:
        lines.append(
            f"- Realized net (closedPnl − fees + funding): "
            f"**{_fmt(regime.get('net_realized_pnl_usd'), 0, True)}** "
            f"(gross trading {_fmt(regime.get('gross_closed_pnl_usd'), 0, True)}, "
            f"fees {_fmt(regime.get('fees_total_usd'), 0, True)}, funding "
            f"{_fmt(regime.get('funding_total_usd'), 0, True)})."
        )
        if regime.get("fee_share_of_gross_pct") is not None:
            lines.append(
                f"- Fee drag: **{regime['fee_share_of_gross_pct']:.0f}%** of gross trading "
                f"profit; fee rate {_fmt(regime.get('fee_bps_of_volume'), 1)} bps of volume."
            )
        lines.append(
            f"- Last 30d: **{_fmt(regime.get('last30_net_pnl_usd'), 0, True)}** "
            f"(win days {_fmt(regime.get('last30_win_days_pct'), 0)}%) vs prior 30d "
            f"{_fmt(regime.get('prev30_net_pnl_usd'), 0, True)}; last 90d "
            f"{_fmt(regime.get('last90_net_pnl_usd'), 0, True)}."
        )
        lines.append(
            f"- Worst day {_fmt(regime.get('worst_day_usd'), 0, True)} · max drawdown "
            f"{_fmt(regime.get('max_drawdown_usd'), 0, True)} · positive days "
            f"{_fmt(regime.get('positive_days_pct'), 0)}% · daily Sharpe (ann.) "
            f"{_fmt(regime.get('sharpe_daily_ann'), 2)}."
        )
        if regime.get("last_fill_utc"):
            lines.append(
                f"- Last fill: {regime['last_fill_utc']} "
                f"({_fmt(regime.get('days_since_last_trade'), 1)}d ago)."
            )
        if regime.get("rv_days_covered", 0) >= 6:
            tc = regime.get("by_vol_tercile") or {}
            lines.append("")
            lines.append(
                f"- BTC volatility regime: corr(daily net PnL, 7d RV) = "
                f"**{_fmt(regime.get('corr_daily_pnl_vs_rv7'), 2)}** "
                f"({regime.get('rv_days_covered')} days covered)."
            )
            if tc:
                lines.extend(_table(
                    ["Vol regime", "Days", "Mean daily PnL", "Win days"],
                    [
                        [
                            label, row["n"],
                            _fmt(row["mean_daily_pnl"], 1, True),
                            f"{row['win_days_pct']:.0f}%",
                        ]
                        for label, row in tc.items()
                    ],
                ))
                lines.append("")
        live = regime.get("live") or {}
        if live:
            lines.append(
                f"- Live account: {_fmt(live.get('account_value_usd'), 0, True)} value · "
                f"{_fmt(live.get('total_notional_usd'), 0, True)} notional · "
                f"{_fmt(live.get('total_margin_used_usd'), 0, True)} margin used · "
                f"{_fmt(live.get('withdrawable_usd'), 0, True)} withdrawable · "
                f"{live.get('open_orders_count', 0)} open order(s) "
                f"({_fmt(live.get('open_orders_notional_usd'), 0, True)})."
            )
            for p in live.get("positions") or []:
                lines.append(
                    f"  - {p['side']} `{p['coin']}` size {p['size']:g}, "
                    f"value {_fmt(p['position_value_usd'], 0, True)}, "
                    f"entry {_fmt(p['entry_px'], 4, True)}, "
                    f"uPnL {_fmt(p['unrealized_pnl_usd'], 0, True)}."
                )
            lines.append("")

    lines.append("## Assumptions & limits")
    lines.append("")
    lines.append(
        "- Hyperliquid public info API only (no key). Regular fills and TWAP slices "
        "are fetched together unless disabled; maker/taker comes from each fill's `crossed` flag."
    )
    lines.append(
        "- Round-trip trades are reconstructed from fills per coin using side + "
        "`startPosition` chains; scaling, flips, spot and pre-window positions are "
        "handled best-effort and brief API gaps can merge/split episodes."
    )
    lines.append(
        "- Skill test treats closed-trade net PnL (closedPnl − fees, funding excluded) "
        "as draws; t-test p-value uses a Student-t approximation and the win-rate test "
        "assumes independent trades (regime clustering ignored)."
    )
    lines.append(
        "- Entry timing uses Hyperliquid 15m candles, so it measures momentum vs fading, "
        "not seconds-level speed. Scaled fills at the same coin/timestamp/direction are "
        "collapsed into one entry event. Latency alignment uses Binance spot 1s klines over the "
        f"last {latency.get('days_window', m.get('latency_days', 3))} days of entries; "
        "coins without a matching Binance USDT pair are skipped."
    )
    if window.get("days"):
        lines.append(
            f"- Lookback window: last {window['days']} days; fills capped at "
            f"{m.get('max_fills', 0):,} most recent for this analysis."
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- charts
def _svg_line(panel_x: float, panel_y: float, w: float, h: float, points: list[tuple[float, float]], color: str) -> str:
    if len(points) < 2:
        return ""
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points)
    )
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )


def render_charts_svg(path: Path, metrics: dict) -> None:
    """Dependency-free SVG dashboard: equity, daily PnL, timing, coins."""
    daily = metrics.get("_daily") or []
    timing = metrics.get("entry_timing") or {}
    skill = metrics.get("skill") or {}
    width, height = 1000, 520
    panel_w, panel_h = 470, 220
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="#0f1115"/>',
    ]
    label_color = "#98a2b3"
    grid_color = "#232733"

    def panel_frame(x: float, y: float, title: str) -> None:
        parts.append(f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" rx="8" fill="#171a21" stroke="{grid_color}"/>')
        parts.append(f'<text x="{x + 12}" y="{y + 20}" fill="#e6e8ee" font-weight="600">{_xml_escape(title)}</text>')

    def axes(x: float, y: float, label: str) -> None:
        parts.append(f'<rect x="{x + 45}" y="{y + 32}" width="{panel_w - 65}" height="{panel_h - 58}" fill="none" stroke="{grid_color}"/>')
        parts.append(f'<text x="{x + 12}" y="{y + panel_h - 12}" fill="{label_color}">{_xml_escape(label)}</text>')

    # Panel 1: cumulative PnL
    px, py = 20, 20
    panel_frame(px, py, "Cumulative realized PnL (USD)")
    if daily:
        axes(px, py, "net = closedPnl - fees + funding; gray = trading only")
        x0, y0, w, h = px + 45, py + 32, panel_w - 65, panel_h - 58
        vals_net = [r["cum_net"] for r in daily]
        vals_gross = [r["cum_gross"] for r in daily]
        lo = min(vals_net + vals_gross + [0.0])
        hi = max(vals_net + vals_gross + [0.0])
        span = hi - lo or 1.0
        n = max(1, len(daily) - 1)

        def xy(i, v):
            return x0 + i / n * w, y0 + (hi - v) / span * h
        parts.append(_svg_line(px, py, w, h, [xy(i, v) for i, v in enumerate(vals_gross)], "#5b6475"))
        parts.append(_svg_line(px, py, w, h, [xy(i, v) for i, v in enumerate(vals_net)], "#38a67c"))
        zero_y = y0 + (hi - 0.0) / span * h
        parts.append(f'<line x1="{x0}" y1="{zero_y:.1f}" x2="{x0 + w}" y2="{zero_y:.1f}" stroke="{grid_color}" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{px + 8}" y="{py + 42}" fill="{label_color}">${hi:,.0f}</text>')
        parts.append(f'<text x="{px + 8}" y="{py + panel_h - 16}" fill="{label_color}">${lo:,.0f}</text>')
    else:
        parts.append(f'<text x="{px + 20}" y="{py + 110}" fill="{label_color}">no daily data</text>')

    # Panel 2: daily PnL bars
    px, py = 510, 20
    panel_frame(px, py, "Daily net realized PnL (USD)")
    if daily:
        axes(px, py, "green = positive day; red = negative day")
        x0, y0, w, h = px + 45, py + 32, panel_w - 65, panel_h - 58
        vals = [r["d_net"] for r in daily]
        lo = min(vals + [0.0])
        hi = max(vals + [0.0])
        span = hi - lo or 1.0
        n = len(vals)
        bar_w = max(1.0, w / n * 0.8)
        zero_y = y0 + (hi - 0.0) / span * h
        parts.append(f'<line x1="{x0}" y1="{zero_y:.1f}" x2="{x0 + w}" y2="{zero_y:.1f}" stroke="{label_color}" stroke-width="0.5"/>')
        for i, v in enumerate(vals):
            bx = x0 + (i + 0.5) / n * w - bar_w / 2
            by = y0 + (hi - v) / span * h
            bh = abs(v) / span * h
            color = "#38a67c" if v >= 0 else "#cf6676"
            parts.append(f'<rect x="{bx:.1f}" y="{min(by, zero_y):.1f}" width="{bar_w:.1f}" height="{max(0.5, bh):.1f}" fill="{color}" opacity="0.85"/>')
        parts.append(f'<text x="{px + 8}" y="{py + 42}" fill="{label_color}">${hi:,.0f}</text>')
        parts.append(f'<text x="{px + 8}" y="{py + panel_h - 16}" fill="{label_color}">${lo:,.0f}</text>')
    else:
        parts.append(f'<text x="{px + 20}" y="{py + 110}" fill="{label_color}">no daily data</text>')

    # Panel 3: entry timing
    px, py = 20, 280
    panel_frame(px, py, "Entry direction vs prior move (% aligned)")
    tlb = timing.get("by_lookback") or {}
    if tlb:
        labels = list(tlb.keys())
        x0, y0, w, h = px + 45, py + 32, panel_w - 65, panel_h - 58
        row_h = h / max(1, len(labels))
        base_x = x0 + w * 0.5
        parts.append(f'<line x1="{base_x:.1f}" y1="{y0}" x2="{base_x:.1f}" y2="{y0 + h}" stroke="#cf6676" stroke-dasharray="3 3"/>')
        for i, label in enumerate(labels):
            pct = tlb[label]["aligned_pct"]
            by = y0 + i * row_h + row_h * 0.2
            bw = (pct - 50.0) / 50.0 * (w * 0.45)
            bx = base_x if bw >= 0 else base_x + bw
            color = "#38a67c" if pct >= 50 else "#cf6676"
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{abs(bw):.1f}" height="{row_h * 0.6:.1f}" fill="{color}" opacity="0.85"/>')
            parts.append(f'<text x="{px + 12}" y="{by + row_h * 0.45:.1f}" fill="{label_color}">{_xml_escape(label)}</text>')
            tx = x0 + w + 2 if pct >= 50 else x0 - 30
            parts.append(f'<text x="{min(px + panel_w - 38, max(x0 + 4, tx)):.1f}" y="{by + row_h * 0.45:.1f}" fill="#e6e8ee">{pct:.1f}%</text>')
    else:
        parts.append(f'<text x="{px + 20}" y="{py + 110}" fill="{label_color}">no timing data</text>')

    # Panel 4: PnL by coin
    px, py = 510, 280
    panel_frame(px, py, "Net PnL by coin (top 10 by |PnL|)")
    coins = (skill.get("by_coin") or [])[:10]
    if coins:
        parts.append(f'<text x="{px + 12}" y="{py + panel_h - 12}" fill="{label_color}">closed round-trip trades</text>')
        x0, y0, w, h = px + 45, py + 32, panel_w - 65, panel_h - 58
        max_abs = max(abs(c["net_pnl_usd"]) for c in coins) or 1.0
        row_h = h / len(coins)
        base_x = x0 + w / 2
        parts.append(f'<line x1="{base_x:.1f}" y1="{y0}" x2="{base_x:.1f}" y2="{y0 + h}" stroke="{grid_color}"/>')
        for i, c in enumerate(coins):
            val = c["net_pnl_usd"]
            bw = val / max_abs * (w * 0.42)
            bx = base_x if bw >= 0 else base_x + bw
            by = y0 + i * row_h + row_h * 0.2
            color = "#38a67c" if val >= 0 else "#cf6676"
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(1.0, abs(bw)):.1f}" height="{row_h * 0.6:.1f}" fill="{color}" opacity="0.85"/>')
            parts.append(f'<text x="{px + 12}" y="{by + row_h * 0.45:.1f}" fill="{label_color}">{_xml_escape(str(c["coin"]))}</text>')
            tx = base_x + bw + 4 if bw >= 0 else base_x + bw - 52
            parts.append(f'<text x="{min(px + panel_w - 56, max(x0 + 2, tx)):.1f}" y="{by + row_h * 0.45:.1f}" fill="#e6e8ee">${abs(val):,.0f}</text>')
    else:
        parts.append(f'<text x="{px + 20}" y="{py + 110}" fill="{label_color}">no coin data</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


# --------------------------------------------------------------------------- orchestration
def analyze_wallet(
    address: str,
    *,
    days: int = 90,
    max_fills: int = 30_000,
    network: str = "mainnet",
    include_twap: bool = True,
    refresh: bool = False,
    cache_dir: str | Path = "data/wallet_cache",
    out_dir: str | Path | None = None,
    timing: bool = True,
    timing_days: int = 30,
    max_coins: int = 8,
    latency: bool = True,
    latency_days: int = 3,
    latency_max_coins: int = 5,
    fee_bps: float = 0.0,
    log=None,
) -> dict:
    address = str(address or "").strip()
    if not address:
        raise WalletError("wallet address is required")
    api_url = MAINNET_API_URL if network == "mainnet" else TESTNET_API_URL
    cache_root = Path(cache_dir) / network
    cache_root.mkdir(parents=True, exist_ok=True)
    now_ms = _now_ms()
    start_ms = now_ms - int(days * 86_400_000) if days and days > 0 else 0

    fills, truncated = fetch_fills(
        api_url, address, start_ms,
        max_fills=max_fills, include_twap=include_twap,
        refresh=refresh, cache_root=cache_root, log=log,
    )
    funding = fetch_funding(
        api_url, address, start_ms,
        refresh=refresh, cache_root=cache_root, log=log,
    )
    account = fetch_account(
        api_url, address,
        refresh=refresh, cache_root=cache_root, log=log,
    )

    summary = build_summary(fills, truncated, address, days)
    closed, opened, mismatches = reconstruct_episodes(fills)
    behavior = build_behavior(summary, closed, opened, fills)
    skill = analyze_skill(closed, len(opened), fee_bps=fee_bps)

    timing_result: dict = {"by_lookback": {}}
    if timing and fills:
        def _fetch_candles(coin, interval, c_start, c_end):
            return fetch_candles(
                api_url, coin, interval, c_start, c_end,
                refresh=refresh, cache_root=cache_root, log=log,
            )
        timing_result = entry_timing(
            fills, _fetch_candles,
            timing_days=timing_days, max_coins=max_coins, log=log,
        )

    latency_result: dict = {"by_lookback": {}}
    if latency and fills:
        def _fetch_1s(symbol, date_str):
            return fetch_binance_1s(
                symbol, date_str,
                refresh=refresh, cache_root=cache_root, log=log,
            )
        latency_result = latency_alignment(
            fills, _fetch_1s,
            latency_days=latency_days, max_coins=latency_max_coins, log=log,
        )

    daily = build_daily(fills, funding)

    def _fetch_rv(start_date, end_date):
        return fetch_btc_daily_rv(
            api_url, start_date, end_date,
            refresh=refresh, cache_root=cache_root, log=log,
        )

    regime = analyze_regime(
        daily, fills, funding, account,
        fetch_rv_fn=_fetch_rv if daily else None,
    )
    regime["mismatches"] = mismatches

    metrics = {
        "wallet": address,
        "network": network,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window": {
            "start": summary.get("start"),
            "end": summary.get("end"),
            "days": days,
            "truncated": truncated,
            "max_fills": max_fills,
        },
        "fee_bps": fee_bps,
        "max_fills": max_fills,
        "latency_days": latency_days,
        "summary": summary,
        "behavior": behavior,
        "skill": skill,
        "entry_timing": timing_result,
        "latency": latency_result,
        "regime": regime,
    }
    metrics["verdicts"] = build_verdicts(metrics)
    report_md = render_report(metrics)
    out_path = Path(out_dir) if out_dir else Path("reports") / address.lower()
    out_path.mkdir(parents=True, exist_ok=True)
    report_path = out_path / "report.md"
    metrics_path = out_path / "metrics.json"
    chart_path = out_path / "charts.svg"
    report_path.write_text(report_md, encoding="utf-8")
    metrics_out = dict(metrics)
    metrics_out["_daily"] = daily
    metrics_path.write_text(json.dumps(metrics_out, indent=2, default=str), encoding="utf-8")
    render_charts_svg(chart_path, metrics_out)
    return {
        "report": report_md,
        "metrics": metrics,
        "daily": daily,
        "paths": {
            "report": str(report_path),
            "metrics": str(metrics_path),
            "charts": str(chart_path),
        },
    }
