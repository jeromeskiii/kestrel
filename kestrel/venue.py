from __future__ import annotations

import math

from .config import ConfigError

MARKET_TYPES = ("spot", "futures", "margin")

# Published retail taker/maker examples (bps per side) and venue capabilities.
# Spot venues are long-only; futures/margin venues permit shorts and model
# perpetual/margin funding (funding_bps_per_day: positive = longs pay shorts).
VENUE_FEE_SCHEDULES = {
    "retail_conservative": {
        "market_type": "spot",
        "maker_bps": 25.0,
        "taker_bps": 25.0,
        "fee_bps": 25.0,
        "slippage_bps": 10.0,
        "funding_bps_per_day": 0.0,
    },
    "binance_spot": {
        "market_type": "spot",
        "maker_bps": 10.0,
        "taker_bps": 10.0,
        "fee_bps": 10.0,
        "slippage_bps": 5.0,
        "funding_bps_per_day": 0.0,
    },
    "coinbase_spot": {
        "market_type": "spot",
        "maker_bps": 40.0,
        "taker_bps": 60.0,
        "fee_bps": 60.0,
        "slippage_bps": 10.0,
        "funding_bps_per_day": 0.0,
    },
    "kraken_spot": {
        "market_type": "spot",
        "maker_bps": 16.0,
        "taker_bps": 26.0,
        "fee_bps": 26.0,
        "slippage_bps": 10.0,
        "funding_bps_per_day": 0.0,
    },
    "binance_usdm": {
        "market_type": "futures",
        "maker_bps": 2.0,
        "taker_bps": 5.0,
        "fee_bps": 5.0,
        "slippage_bps": 5.0,
        "funding_bps_per_day": 3.0,
    },
    "hyperliquid": {
        "market_type": "futures",
        "maker_bps": 1.5,
        "taker_bps": 4.5,
        "fee_bps": 4.5,
        "slippage_bps": 5.0,
        "funding_bps_per_day": 3.0,
    },
    "retail_futures": {
        "market_type": "futures",
        "maker_bps": 5.0,
        "taker_bps": 10.0,
        "fee_bps": 10.0,
        "slippage_bps": 10.0,
        "funding_bps_per_day": 3.0,
    },
}


def execution_cfg(cfg: dict) -> dict:
    value = (cfg or {}).get("execution")
    return value if isinstance(value, dict) else {}


def market_type(cfg: dict) -> str:
    mt = str(execution_cfg(cfg).get("market_type", "spot")).strip().lower()
    if mt not in MARKET_TYPES:
        raise ConfigError(
            f"execution.market_type must be one of {MARKET_TYPES}, got {mt!r}"
        )
    return mt


def short_allowed(cfg: dict) -> bool:
    """Spot is long-only; futures/margin permit shorts."""
    return market_type(cfg) != "spot"


def venue_fee_schedule(venue: str) -> dict | None:
    schedule = VENUE_FEE_SCHEDULES.get(str(venue))
    return dict(schedule) if schedule is not None else None


def apply_venue_config(cfg: dict, venue: str) -> dict:
    schedule = VENUE_FEE_SCHEDULES.get(str(venue))
    if schedule is None:
        raise ConfigError(
            f"unknown venue {venue!r}; choose from {sorted(VENUE_FEE_SCHEDULES)}"
        )
    exec_cfg = cfg.setdefault("execution", {})
    exec_cfg["venue"] = str(venue)
    exec_cfg["market_type"] = schedule["market_type"]
    exec_cfg["funding_bps_per_day"] = float(schedule["funding_bps_per_day"])
    exec_cfg["fee_bps"] = float(schedule["fee_bps"])
    exec_cfg["slippage_bps"] = float(schedule["slippage_bps"])
    if str(venue) == "hyperliquid":
        exec_cfg["broker"] = "hyperliquid"
        if not exec_cfg.get("quote_currency") or exec_cfg.get("quote_currency") == "USDT":
            exec_cfg["quote_currency"] = "USDC"
    costs = cfg.setdefault("costs", {})
    costs["fee_bps"] = float(schedule["fee_bps"])
    costs["slippage_bps"] = float(schedule["slippage_bps"])
    return cfg


def validate_market_config(cfg: dict) -> str:
    """Fail loud on instrument/strategy mismatches (e.g. shorting spot)."""
    mt = market_type(cfg)
    params = (cfg or {}).get("params") or {}
    if not isinstance(params, dict):
        raise ConfigError("config params must be an object")
    if mt == "spot" and bool(params.get("allow_short", False)):
        raise ConfigError(
            "instrument mismatch: spot market is long-only and cannot short; "
            "set params.allow_short=false or use execution.market_type="
            "'futures'/'margin' with a funding model"
        )
    if mt in ("futures", "margin"):
        raw = execution_cfg(cfg).get("funding_bps_per_day", 0.0)
        try:
            funding = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "execution.funding_bps_per_day must be numeric"
            ) from exc
        if not math.isfinite(funding):
            raise ConfigError("execution.funding_bps_per_day must be finite")
    return mt


def funding_bps_per_day(cfg: dict) -> float:
    """Signed daily funding rate in bps (positive means longs pay shorts)."""
    if market_type(cfg) == "spot":
        return 0.0
    raw = execution_cfg(cfg).get("funding_bps_per_day", 0.0)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError("execution.funding_bps_per_day must be numeric") from exc
    if not math.isfinite(value):
        raise ConfigError("execution.funding_bps_per_day must be finite")
    return value


def funding_cost(cfg: dict, notional: float, side, elapsed_days: float) -> float:
    """Funding cost to deduct from cash: positive = paid, negative = received.

    ``side`` may be "long"/"short" or +1/-1. Positive funding_bps_per_day means
    longs pay shorts; negative reverses the flow.
    """
    if isinstance(side, str):
        side_int = 1 if side.lower() == "long" else (-1 if side.lower() == "short" else 0)
    else:
        side_int = 1 if int(side) > 0 else (-1 if int(side) < 0 else 0)
    rate = funding_bps_per_day(cfg) / 10000.0
    if rate == 0.0 or elapsed_days <= 0 or side_int == 0:
        return 0.0
    return side_int * abs(float(notional)) * rate * float(elapsed_days)
