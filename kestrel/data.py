from __future__ import annotations

import csv
import json
import random
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode


@dataclass(frozen=True)
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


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
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for b in bars:
            w.writerow(
                [
                    b.ts.strftime("%Y-%m-%d %H:%M:%S"),
                    b.open,
                    b.high,
                    b.low,
                    b.close,
                    b.volume,
                ]
            )


def _parse_ts(raw: str) -> datetime:
    raw = raw.strip()
    try:
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d.%m.%Y %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognized timestamp format: {raw!r}")


def load_csv(path) -> list[Bar]:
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
    if len(bars) < 3:
        raise ValueError(f"{path} contains too few valid bars ({len(bars)})")
    return bars


def fetch_binance(symbol: str = "BTCUSDT", interval: str = "1d", limit: int = 1000) -> list[Bar]:
    url = (
        "https://api.binance.com/api/v3/klines"
        f"?symbol={symbol.upper()}&interval={interval}&limit={int(limit)}"
    )
    with urllib.request.urlopen(url, timeout=20) as resp:
        raw = json.loads(resp.read().decode())
    bars = []
    for k in raw:
        ts = datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc).replace(tzinfo=None)
        bars.append(
            Bar(
                ts=ts,
                open=float(k[1]),
                high=float(k[2]),
                low=float(k[3]),
                close=float(k[4]),
                volume=float(k[5]),
            )
        )
    return bars


def fetch_coinbase(product: str, granularity: int, limit: int) -> list[Bar]:
    """Public Coinbase Exchange candles (single page, ~350 bars max)."""
    url = (
        f"https://api.exchange.coinbase.com/products/{product}/candles?"
        + urlencode({"granularity": int(granularity)})
    )
    req = urllib.request.Request(url, headers={"User-Agent": "kestrel/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode())
    rows = sorted(raw, key=lambda r: int(r[0]))[-int(limit):]
    bars = []
    for row in rows:
        ts = datetime.fromtimestamp(row[0], tz=timezone.utc).replace(tzinfo=None)
        bars.append(
            Bar(
                ts=ts,
                open=float(row[3]),
                high=float(row[2]),
                low=float(row[1]),
                close=float(row[4]),
                volume=float(row[5]),
            )
        )
    return bars


_COINBASE_GRANULARITY = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}


def fetch_ohlcv(symbol: str = "BTCUSDT", interval: str = "1d", limit: int = 1000) -> list[Bar]:
    """Fetch public OHLCV data: Binance first, Coinbase Exchange fallback."""
    errors = []
    try:
        return fetch_binance(symbol, interval, min(int(limit), 1000))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"binance: {exc}")
    if interval not in _COINBASE_GRANULARITY:
        errors.append(f"coinbase: unsupported interval {interval!r}")
        raise RuntimeError("; ".join(errors))
    base = symbol.upper()
    product = base[:-4] + "-USD" if base.endswith("USDT") else base
    try:
        bars = fetch_coinbase(product, _COINBASE_GRANULARITY[interval], int(limit))
        if bars:
            return bars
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
