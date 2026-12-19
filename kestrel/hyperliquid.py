from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .broker import (
    BrokerAdapter,
    Fill,
    InstrumentSpec,
    Order,
    OrderNotFoundError,
    OrderRejectedError,
    OrderRequest,
    Position,
    TransientBrokerError,
    VALID_ORDER_TYPES,
    VALID_SIDES,
)
from .config import ConfigError, utc_now
from .security import load_hyperliquid_credentials, redact

MAINNET_API_URL = "https://api.hyperliquid.xyz"
TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
_EPS = 1e-9


def _d(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _ms_to_iso(ms) -> str:
    try:
        dt = datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OSError):
        return utc_now()


def client_order_id_to_cloid(client_order_id: str) -> str:
    """Map a Kestrel client id to a deterministic 16-byte Hyperliquid cloid."""
    cid = str(client_order_id)
    if (
        cid.startswith("kst-")
        and len(cid) == 20
        and all(ch in "0123456789abcdef" for ch in cid[4:])
    ):
        return "0x" + ("0" * 16) + cid[4:]
    return "0x" + hashlib.sha256(cid.encode("utf-8")).hexdigest()[:32]


def cloid_to_client_order_id(cloid: str) -> str | None:
    raw = str(cloid or "")
    if not raw.startswith("0x") or len(raw) != 34:
        return None
    body = raw[2:].lower()
    try:
        int(body, 16)
    except ValueError:
        return None
    if body.startswith("0" * 16):
        return "kst-" + body[16:]
    return None


def _round_price(price: float, sz_decimals: int, is_spot: bool = False) -> float:
    """Round to Hyperliquid's 5-significant-figure / max-decimal rule."""
    px = float(price)
    if px <= 0:
        return px
    if px > 100_000:
        return float(round(px))
    max_decimals = max(0, (8 if is_spot else 6) - int(sz_decimals))
    return float(round(float(f"{px:.5g}"), max_decimals))


def _side_from_hl(side: str) -> str:
    return "buy" if str(side).upper() == "B" else "sell"


def _status_from_hl(raw) -> str:
    text = str(raw or "open").strip().lower()
    if text == "filled":
        return "filled"
    if "reject" in text:
        return "rejected"
    if "cancel" in text:
        return "canceled"
    if text in ("open", "triggered", "partially_filled", "waitingfortrigger", "waitingforfill"):
        return "open"
    return "open"


class HyperliquidBroker(BrokerAdapter):
    """Live Hyperliquid perps broker adapter.

    Signs orders with an approved API/agent wallet (trade-only, no withdrawal)
    and reads account state from the public info endpoint. Client order ids map
    deterministically to Hyperliquid cloids, and a small persisted map keeps
    oid/cloid/purpose metadata for reconciles and fill attribution.
    """

    balances_mark_to_market = True

    def __init__(
        self,
        instruments,
        *,
        account_address: str,
        private_key: str,
        network: str = "testnet",
        base_url: str | None = None,
        slippage: float = 0.01,
        state_path=None,
        exchange=None,
        info_post=None,
        timeout: float = 20.0,
    ):
        if isinstance(instruments, dict):
            self.instruments = {
                symbol: (
                    spec
                    if isinstance(spec, InstrumentSpec)
                    else InstrumentSpec.from_dict(symbol, spec)
                )
                for symbol, spec in instruments.items()
            }
        else:
            self.instruments = {spec.symbol: spec for spec in instruments}
        if not self.instruments:
            raise ConfigError("HyperliquidBroker requires at least one instrument")
        self.account_address = str(account_address)
        self.private_key = str(private_key)
        net = str(network or "testnet").strip().lower()
        if net not in ("mainnet", "testnet"):
            raise ConfigError(
                f"execution.hyperliquid_network must be mainnet or testnet, got {network!r}"
            )
        self.network = net
        self.base_url = (
            str(base_url).rstrip("/")
            if base_url
            else (TESTNET_API_URL if net == "testnet" else MAINNET_API_URL)
        )
        self.slippage = max(0.0, float(slippage))
        self.timeout = float(timeout)
        self.state_path = Path(state_path) if state_path else None
        self._state = self._load_state()
        self._info_post = info_post
        if exchange is None:
            try:
                import eth_account
                from hyperliquid.exchange import Exchange
            except ImportError as exc:  # pragma: no cover - dependency gate
                raise ConfigError(
                    "hyperliquid-python-sdk is required for Hyperliquid trading "
                    "(pip install hyperliquid-python-sdk)"
                ) from exc
            try:
                wallet = eth_account.Account.from_key(self.private_key)
            except Exception as exc:  # noqa: BLE001
                safe = redact(str(exc), [self.private_key])
                raise ConfigError(f"invalid Hyperliquid API wallet private key: {safe}") from exc
            exchange = Exchange(
                wallet,
                self.base_url,
                account_address=self.account_address,
                timeout=self.timeout,
            )
        self.exchange = exchange
        self.info = getattr(exchange, "info", None)
        self._refresh_instruments_from_meta()

    # ---------------- persistence ----------------
    def _load_state(self) -> dict:
        state = {"orders": {}, "cloid_to_cid": {}, "oid_to_cid": {}}
        if self.state_path and self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text())
            except (json.JSONDecodeError, ValueError):
                loaded = {}
            if isinstance(loaded, dict):
                state.update(loaded)
                state.setdefault("orders", {})
                state.setdefault("cloid_to_cid", {})
                state.setdefault("oid_to_cid", {})
        return state

    def _save_state(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.state_path)

    def _remember_order(
        self,
        client_order_id: str,
        *,
        cloid: str | None = None,
        oid=None,
        request: OrderRequest | None = None,
        purpose: str | None = None,
        order_type: str | None = None,
        symbol: str | None = None,
        quantity: float | None = None,
        price: float | None = None,
        reduce_only: bool | None = None,
        status: str | None = None,
        filled_qty: float | None = None,
        avg_fill_price: float | None = None,
        cloid_only: bool = False,
        cloid_unsupported: bool | None = None,
    ) -> None:
        entry = self._state["orders"].setdefault(client_order_id, {})
        if cloid:
            entry["cloid"] = cloid
            self._state["cloid_to_cid"][cloid] = client_order_id
            entry.pop("cloid_unsupported", None)
        if cloid_unsupported is not None:
            entry["cloid_unsupported"] = bool(cloid_unsupported)
        if oid is not None:
            entry["oid"] = str(oid)
            self._state["oid_to_cid"][str(oid)] = client_order_id
        if request is not None:
            symbol = symbol or request.symbol
            order_type = order_type or request.order_type
            quantity = request.quantity if quantity is None else quantity
            price = request.price if price is None else price
            reduce_only = request.reduce_only if reduce_only is None else reduce_only
            purpose = purpose or request.purpose
            cloid_only = False
        if purpose is not None:
            entry["purpose"] = purpose
        if order_type is not None:
            entry["order_type"] = order_type
        if symbol is not None:
            entry["symbol"] = symbol
        if quantity is not None:
            entry["quantity"] = float(quantity)
        if price is not None:
            entry["price"] = float(price)
        if reduce_only is not None:
            entry["reduce_only"] = bool(reduce_only)
        if status is not None:
            entry["status"] = status
        if filled_qty is not None:
            entry["filled_qty"] = float(filled_qty)
        if avg_fill_price is not None:
            entry["avg_fill_price"] = float(avg_fill_price)
        if not cloid_only:
            self._save_state()
        else:
            self._save_state()

    # ---------------- transport ----------------
    def _post_info(self, payload: dict):
        if self._info_post is not None:
            try:
                return self._info_post(payload)
            except Exception as exc:  # noqa: BLE001
                raise TransientBrokerError(f"Hyperliquid info error: {exc}") from exc
        try:
            import requests

            resp = requests.post(
                self.base_url + "/info", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            return resp.json()
        except TransientBrokerError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TransientBrokerError(f"Hyperliquid info error: {exc}") from exc

    @staticmethod
    def _exchange_error(exc: Exception) -> Exception:
        status_code = getattr(exc, "status_code", None)
        code = getattr(exc, "error_code", getattr(exc, "code", None))
        message = getattr(
            exc, "error_message", getattr(exc, "message", str(exc))
        )
        if status_code is None:
            return TransientBrokerError(f"Hyperliquid exchange error: {exc}")
        if int(status_code) >= 500 or int(status_code) == 429 or code == 429:
            return TransientBrokerError(
                f"Hyperliquid exchange transient error ({status_code}): {message}"
            )
        return OrderRejectedError(str(message), code=str(code) if code is not None else None)

    # ---------------- metadata ----------------
    def _refresh_instruments_from_meta(self) -> None:
        """Align lot size with exchange meta when the SDK/info exposes it."""
        info = self.info
        if info is None:
            return
        name_to_coin = getattr(info, "name_to_coin", None)
        coin_to_asset = getattr(info, "coin_to_asset", None)
        sz_decimals = getattr(info, "asset_to_sz_decimals", None)
        if not isinstance(name_to_coin, dict) or not isinstance(coin_to_asset, dict):
            return
        if not isinstance(sz_decimals, dict):
            return
        for symbol, spec in list(self.instruments.items()):
            coin = name_to_coin.get(symbol, symbol)
            asset = coin_to_asset.get(coin)
            if asset is None or asset not in sz_decimals:
                continue
            decimals = int(sz_decimals[asset])
            lot = 10.0 ** (-decimals)
            max_px_decimals = max(0, 6 - decimals)
            min_tick = 10.0 ** (-max_px_decimals)
            tick = spec.tick_size if spec.tick_size <= min_tick + _EPS else min_tick
            if abs(lot - spec.lot_size) > _EPS or abs(tick - spec.tick_size) > _EPS:
                self.instruments[symbol] = InstrumentSpec(
                    symbol=spec.symbol,
                    tick_size=tick,
                    lot_size=lot,
                    min_notional=spec.min_notional,
                )

    def _sz_decimals(self, symbol: str) -> int:
        spec = self.get_instrument(symbol)
        lot = float(spec.lot_size)
        if lot > 0 and lot <= 1:
            decimals = round(-math.log10(lot))
            if decimals >= 0:
                return int(decimals)
        return 6

    def _coin(self, symbol: str) -> str:
        info = self.info
        name_to_coin = getattr(info, "name_to_coin", None)
        if isinstance(name_to_coin, dict) and symbol in name_to_coin:
            return str(name_to_coin[symbol])
        return str(symbol)

    def _managed_coins(self) -> set[str]:
        coins: set[str] = set()
        for symbol in self.instruments:
            try:
                coins.add(self._coin(symbol))
            except Exception:  # noqa: BLE001
                coins.add(str(symbol))
        return {c.upper() for c in coins}

    def _lookup_cid(self, *, cloid: str | None = None, oid=None) -> str | None:
        if oid is not None:
            cid = self._state.get("oid_to_cid", {}).get(str(oid))
            if cid:
                return str(cid)
        if cloid:
            cid = self._state.get("cloid_to_cid", {}).get(cloid)
            if cid:
                return str(cid)
            return cloid_to_client_order_id(cloid)
        return None

    def _lookup_oid(self, client_order_id: str) -> int | None:
        entry = self._state.get("orders", {}).get(client_order_id) or {}
        raw = entry.get("oid")
        if raw is None and str(client_order_id).startswith("hl-"):
            raw = str(client_order_id)[3:]
        if raw is None:
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    def _has_real_cloid(self, client_order_id: str) -> bool:
        entry = self._state.get("orders", {}).get(client_order_id) or {}
        if entry.get("cloid_unsupported"):
            return False
        if entry.get("cloid"):
            return True
        cid = str(client_order_id or "")
        if cid.startswith("kst-") and len(cid) == 20:
            return True
        if cid.startswith("0x") and len(cid) == 34:
            return True
        return False

    def _lookup_cloid(self, client_order_id: str) -> str:
        entry = self._state.get("orders", {}).get(client_order_id) or {}
        if entry.get("cloid"):
            return str(entry["cloid"])
        cid = str(client_order_id or "")
        if cid.startswith("0x") and len(cid) == 34:
            return cid
        return client_order_id_to_cloid(client_order_id)

    # ---------------- BrokerAdapter ----------------
    def get_instrument(self, symbol: str) -> InstrumentSpec:
        spec = self.instruments.get(symbol)
        if spec is None:
            raise OrderRejectedError(f"unknown symbol: {symbol}")
        return spec

    def get_market_price(self, symbol: str) -> float | None:
        try:
            mids = self._post_info({"type": "allMids"})
        except TransientBrokerError:
            return None
        if not isinstance(mids, dict):
            return None
        value = mids.get(self._coin(symbol), mids.get(symbol))
        if value is None:
            return None
        px = _d(value)
        return px if px > 0 else None

    def get_balances(self) -> dict[str, dict[str, float]]:
        # Unified accounts hold all collateral as spot USDC and draw perp margin
        # directly from it, so clearinghouseState.marginSummary is only a perp
        # sub-bucket (often zero when flat). Default accounts keep perp margin
        # in clearinghouseState, separate from any spot USDC.
        abstraction = self._post_info(
            {"type": "userAbstraction", "user": self.account_address}
        )
        if str(abstraction or "").strip() == "unifiedAccount":
            return self._unified_spot_balance()
        return self._perp_balance()

    def _unified_spot_balance(self) -> dict[str, dict[str, float]]:
        data = self._post_info(
            {"type": "spotClearinghouseState", "user": self.account_address}
        )
        rows = data.get("balances") if isinstance(data, dict) else None
        usdc = None
        for row in rows or []:
            if isinstance(row, dict) and str(row.get("coin") or "").upper() == "USDC":
                usdc = row
                break
        if not isinstance(usdc, dict) or "total" not in usdc:
            raise TransientBrokerError(
                "missing USDC spot balance for unified account"
            )
        try:
            total = float(usdc["total"])
            hold = float(usdc.get("hold", 0.0) or 0.0)
        except (ValueError, TypeError) as exc:
            raise TransientBrokerError("invalid unified spot balance") from exc
        if (
            not math.isfinite(total)
            or not math.isfinite(hold)
            or total < 0
            or hold < 0
            or hold > total + 1e-8
        ):
            raise TransientBrokerError("invalid unified spot balance")
        free = max(0.0, total - hold)
        locked = total - free
        return {
            "USDC": {
                "free": round(free, 8),
                "locked": round(locked, 8),
                "total": round(total, 8),
            }
        }

    def _perp_balance(self) -> dict[str, dict[str, float]]:
        data = self._post_info(
            {"type": "clearinghouseState", "user": self.account_address}
        )
        summary = data.get("marginSummary") if isinstance(data, dict) else None
        if not isinstance(summary, dict) or not {
            "accountValue", "totalMarginUsed"
        }.issubset(summary):
            raise TransientBrokerError("missing perp margin summary in clearinghouseState")
        try:
            total = float(summary["accountValue"])
            used = float(summary["totalMarginUsed"])
        except (ValueError, TypeError) as exc:
            raise TransientBrokerError("invalid perp account balance") from exc
        if not math.isfinite(total) or not math.isfinite(used) or total < 0 or used < 0:
            raise TransientBrokerError("invalid perp account balance")
        free = max(0.0, total - used)
        locked = total - free
        return {
            "USDC": {
                "free": round(free, 8),
                "locked": round(locked, 8),
                "total": round(total, 8),
            }
        }

    def get_positions(self) -> dict[str, Position]:
        data = self._post_info(
            {"type": "clearinghouseState", "user": self.account_address}
        )
        out: dict[str, Position] = {}
        if not isinstance(data, dict):
            return out
        for item in data.get("assetPositions") or []:
            pos = item.get("position", item) if isinstance(item, dict) else {}
            if not isinstance(pos, dict):
                continue
            coin = str(pos.get("coin") or "")
            if coin.upper() not in self._managed_coins():
                continue
            qty = _d(pos.get("szi"))
            if not coin or abs(qty) <= _EPS:
                continue
            out[coin] = Position(
                symbol=coin,
                quantity=round(qty, 12),
                avg_price=round(_d(pos.get("entryPx")), 8),
            )
        return out

    def _open_order_rows(self) -> list:
        rows = self._post_info(
            {"type": "frontendOpenOrders", "user": self.account_address}
        )
        if isinstance(rows, dict) and rows.get("error"):
            rows = self._post_info({"type": "openOrders", "user": self.account_address})
        if isinstance(rows, dict) and rows.get("error"):
            return []
        return rows if isinstance(rows, list) else []

    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        orders: list[Order] = []
        for row in self._open_order_rows():
            if not isinstance(row, dict):
                continue
            coin = str(row.get("coin") or "")
            if coin.upper() not in self._managed_coins():
                continue
            if symbol is not None and coin != symbol:
                continue
            oid = row.get("oid")
            cloid = row.get("cloid")
            cid = self._lookup_cid(cloid=cloid, oid=oid)
            if not cid:
                cid = cloid or f"hl-{oid}"
            meta = self._state.get("orders", {}).get(cid) or {}
            orig = _d(row.get("origSz") or row.get("sz"))
            remaining = _d(row.get("sz") if row.get("sz") is not None else orig)
            quantity = orig if orig > 0 else remaining
            filled = max(0.0, quantity - remaining) if row.get("origSz") is not None else 0.0
            status = "open" if remaining > _EPS else "filled"
            raw_order_type = str(row.get("orderType") or "").lower()
            is_trigger = bool(row.get("isTrigger")) or "trigger" in raw_order_type or "stop" in raw_order_type or "take profit" in raw_order_type
            purpose = meta.get("purpose")
            if is_trigger and not purpose:
                if "take profit" in raw_order_type or "tp" in raw_order_type:
                    purpose = "take_profit"
                else:
                    purpose = "stop_loss"
            if is_trigger:
                order_type = purpose if purpose in ("stop_loss", "take_profit") else "stop_loss"
            else:
                order_type = "limit"
            trigger_px = row.get("triggerPx")
            limit_px = row.get("limitPx")
            if is_trigger and trigger_px not in (None, "", "0.0", "0"):
                price = _d(trigger_px)
            else:
                price = _d(limit_px if limit_px is not None else trigger_px)
            created_at = _ms_to_iso(row.get("timestamp")) if row.get("timestamp") else None
            orders.append(
                Order(
                    client_order_id=cid,
                    symbol=coin,
                    side=_side_from_hl(row.get("side")),
                    order_type=order_type,
                    quantity=quantity,
                    price=price or None,
                    order_id=None if oid is None else str(oid),
                    filled_qty=filled,
                    status=status,
                    reduce_only=bool(row.get("reduceOnly", meta.get("reduce_only", False))),
                    purpose=purpose or meta.get("purpose"),
                    created_at=created_at,
                    updated_at=created_at,
                )
            )
        orders.sort(key=lambda o: (o.created_at or "", o.client_order_id))
        return orders

    def _order_status_payload(self, client_order_id: str) -> dict | None:
        payload = None
        if self._has_real_cloid(client_order_id):
            cloid = self._lookup_cloid(client_order_id)
            payload = self._post_info(
                {
                    "type": "orderStatus",
                    "user": self.account_address,
                    "oid": cloid,
                }
            )
        if payload is None or (
            isinstance(payload, dict) and payload.get("status") == "unknownOid"
        ):
            oid = self._lookup_oid(client_order_id)
            if oid is not None:
                payload = self._post_info(
                    {
                        "type": "orderStatus",
                        "user": self.account_address,
                        "oid": int(oid),
                    }
                )
        if payload is None:
            return None
        if isinstance(payload, dict) and payload.get("status") == "unknownOid":
            return None
        if isinstance(payload, dict) and payload.get("status") != "order":
            return None
        return payload

    def get_order(self, client_order_id: str) -> Order | None:
        payload = self._order_status_payload(client_order_id)
        if payload is None:
            return None
        outer = payload.get("order") or {}
        info = outer.get("order") if isinstance(outer.get("order"), dict) else outer
        if not isinstance(info, dict):
            info = {}
        meta = self._state.get("orders", {}).get(client_order_id) or {}
        raw_status = outer.get("status", info.get("status", "open"))
        status = _status_from_hl(raw_status)
        orig = _d(info.get("origSz") or info.get("sz") or meta.get("quantity"))
        raw_sz = info.get("sz")
        remaining = _d(raw_sz) if raw_sz is not None else orig
        if status == "filled":
            filled = orig if orig > 0 else _d(meta.get("filled_qty"))
        elif status == "canceled":
            filled = max(0.0, orig - remaining) if orig > 0 else _d(meta.get("filled_qty"))
        else:
            filled = max(0.0, orig - remaining) if orig > 0 else 0.0
        if filled <= _EPS and status == "filled":
            filled = _d(meta.get("filled_qty"))
        quantity = orig if orig > 0 else max(filled, _d(meta.get("quantity")))
        avg = meta.get("avg_fill_price")
        if avg is None:
            avg = info.get("avgPx") or info.get("avgPxStr")
            avg = _d(avg) if avg is not None else None
            if avg == 0.0:
                avg = None
        oid = info.get("oid")
        if oid is None:
            oid = meta.get("oid")
        cloid = (
            info.get("cloid")
            or meta.get("cloid")
            or (
                self._lookup_cloid(client_order_id)
                if self._has_real_cloid(client_order_id)
                else None
            )
        )
        order_type = meta.get("order_type")
        if not order_type:
            if bool(info.get("isTrigger")):
                order_type = "stop_loss"
            else:
                order_type = "limit"
        price = info.get("limitPx")
        price = _d(price) if price is not None else meta.get("price")
        if order_type in ("stop_loss", "take_profit"):
            trig = info.get("triggerPx") or meta.get("price")
            if trig not in (None, "", 0):
                price = _d(trig)
        created = _ms_to_iso(info.get("timestamp")) if info.get("timestamp") else None
        updated = (
            _ms_to_iso(outer.get("statusTimestamp"))
            if outer.get("statusTimestamp")
            else created
        )
        reject_reason = outer.get("error") if isinstance(outer, dict) else None
        if not reject_reason and status == "rejected" and raw_status:
            reject_reason = str(raw_status)
        order = Order(
            client_order_id=client_order_id,
            symbol=str(info.get("coin") or meta.get("symbol") or ""),
            side=_side_from_hl(info.get("side", "B")),
            order_type=order_type,
            quantity=quantity,
            price=price if price not in (None, 0) else None,
            order_id=None if oid is None else str(oid),
            filled_qty=round(filled, 12),
            avg_fill_price=avg,
            status=status,
            reject_reason=reject_reason,
            reduce_only=bool(info.get("reduceOnly", meta.get("reduce_only", False))),
            purpose=meta.get("purpose"),
            created_at=created,
            updated_at=updated,
        )
        if oid is not None:
            self._remember_order(
                client_order_id,
                cloid=str(cloid) if cloid else None,
                oid=oid,
                status=status,
                filled_qty=filled,
                avg_fill_price=avg,
            )
        return order

    def get_fills(self) -> list[Fill]:
        payload = self._post_info({"type": "userFills", "user": self.account_address})
        if not isinstance(payload, list):
            return []
        rows = sorted(
            (r for r in payload if isinstance(r, dict)),
            key=lambda r: (_d(r.get("time")), _d(r.get("tid"))),
        )
        managed = self._managed_coins()
        fills: list[Fill] = []
        for row in rows:
            if str(row.get("coin") or "").upper() not in managed:
                continue
            oid = row.get("oid")
            meta_cid = self._lookup_cid(oid=oid)
            cloid = row.get("cloid")
            if not meta_cid and cloid:
                meta_cid = self._lookup_cid(cloid=cloid) or cloid_to_client_order_id(
                    cloid
                )
                if meta_cid is None:
                    meta_cid = str(cloid)
            meta = self._state.get("orders", {}).get(meta_cid or "") or {}
            rx = str(row.get("dir") or "")
            reduce_only = bool(
                meta.get("reduce_only")
                or rx.lower().startswith("close")
                or rx.lower() in ("buy", "sell") and meta.get("reduce_only")
            )
            purpose = meta.get("purpose") or (
                "exit" if rx.lower().startswith("close") else "entry"
            )
            tid = row.get("tid")
            fill_id = (
                f"hl-{tid}"
                if tid is not None
                else "hl-"
                + hashlib.sha256(
                    f"{oid}:{row.get('time')}:{row.get('hash')}:{row.get('sz')}".encode()
                ).hexdigest()[:20]
            )
            fills.append(
                Fill(
                    fill_id=fill_id,
                    ts=_ms_to_iso(row.get("time")),
                    order_id=None if oid is None else str(oid),
                    client_order_id=meta_cid or f"hl-{oid}",
                    symbol=str(row.get("coin") or ""),
                    side=_side_from_hl(row.get("side")),
                    quantity=_d(row.get("sz")),
                    price=_d(row.get("px")),
                    fee=_d(row.get("fee")),
                    purpose=purpose,
                    reduce_only=reduce_only,
                    source="broker",
                )
            )
        return fills

    def _order_type_wire(
        self, request: OrderRequest, mid: float | None, sz_decimals: int
    ):
        is_buy = request.side == "buy"
        slip = self.slippage
        if request.order_type == "market":
            if mid is None or mid <= 0:
                raise OrderRejectedError(
                    f"no market price available for {request.symbol}"
                )
            aggressive = mid * (1.0 + slip) if is_buy else mid * (1.0 - slip)
            limit_px = _round_price(aggressive, sz_decimals)
            return limit_px, {"limit": {"tif": "Ioc"}}
        if request.order_type == "limit":
            if request.price is None:
                raise OrderRejectedError("limit order requires a price")
            limit_px = _round_price(float(request.price), sz_decimals)
            return limit_px, {"limit": {"tif": "Gtc"}}
        if request.order_type in ("stop_loss", "take_profit"):
            if request.price is None:
                raise OrderRejectedError(f"{request.order_type} order requires a price")
            trigger_px = _round_price(float(request.price), sz_decimals)
            # Aggressive border price so the triggered market order fills.
            border = trigger_px * (1.0 - slip) if not is_buy else trigger_px * (1.0 + slip)
            limit_px = _round_price(border, sz_decimals)
            tpsl = "sl" if request.order_type == "stop_loss" else "tp"
            return limit_px, {
                "trigger": {
                    "triggerPx": trigger_px,
                    "isMarket": True,
                    "tpsl": tpsl,
                }
            }
        raise OrderRejectedError(f"invalid order_type: {request.order_type}")

    def place_order(self, request: OrderRequest) -> Order:
        if request.side not in VALID_SIDES:
            raise OrderRejectedError(f"invalid side: {request.side}")
        if request.order_type not in VALID_ORDER_TYPES:
            raise OrderRejectedError(f"invalid order_type: {request.order_type}")
        spec = self.get_instrument(request.symbol)
        spec.validate_quantity(request.quantity)
        # Idempotency: return an existing order if this client id was accepted.
        try:
            existing = self.get_order(request.client_order_id)
        except TransientBrokerError:
            existing = None
        if existing is not None:
            return existing
        qty = spec.round_quantity(request.quantity)
        if qty <= 0:
            raise OrderRejectedError(f"quantity {request.quantity} is below lot size")
        sz_decimals = self._sz_decimals(request.symbol)
        mid = (
            self.get_market_price(request.symbol)
            if request.order_type == "market"
            else None
        )
        limit_px, order_type_wire = self._order_type_wire(request, mid, sz_decimals)
        ref = request.price if request.price is not None else mid
        if ref is not None:
            spec.validate_notional(qty, float(ref))
        cloid = client_order_id_to_cloid(request.client_order_id)
        try:
            from hyperliquid.utils.signing import Cloid

            hl_cloid = Cloid.from_str(cloid)
        except Exception:  # noqa: BLE001 - tests may inject a fake exchange
            hl_cloid = cloid
        coin = self._coin(request.symbol)

        def _send(cloid_arg):
            try:
                return self.exchange.order(
                    coin,
                    request.side == "buy",
                    qty,
                    limit_px,
                    order_type_wire,
                    reduce_only=bool(request.reduce_only),
                    cloid=cloid_arg,
                )
            except Exception as exc:  # noqa: BLE001
                raise self._exchange_error(exc) from exc

        response = _send(hl_cloid)
        used_cloid = cloid
        cloid_unsupported = False
        if not isinstance(response, dict):
            raise TransientBrokerError(f"unexpected Hyperliquid response: {response!r}")
        if response.get("status") != "ok":
            message = str(response.get("response") or response.get("error") or response)
            # Some accounts (e.g. unified accounts on testnet) reject cloid
            # signatures with a phantom signer error; retry without a cloid
            # and track the returned oid instead.
            if (
                "does not exist" in message.lower()
                and ("wallet" in message.lower() or "user" in message.lower())
            ):
                response = _send(None)
                used_cloid = None
                cloid_unsupported = True
                if not isinstance(response, dict):
                    raise TransientBrokerError(
                        f"unexpected Hyperliquid response: {response!r}"
                    )
            if response.get("status") != "ok":
                message = response.get("response") or response.get("error") or response
                raise OrderRejectedError(f"Hyperliquid rejected order: {message}")
        data = (response.get("response") or {}).get("data") or {}
        statuses = data.get("statuses") or []
        if not statuses:
            raise OrderRejectedError(
                f"Hyperliquid returned no order status: {response}"
            )
        item = statuses[0]
        now = utc_now()
        if isinstance(item, dict) and item.get("error"):
            raise OrderRejectedError(str(item["error"]))
        if isinstance(item, dict) and isinstance(item.get("filled"), dict):
            filled = item["filled"]
            oid = filled.get("oid")
            total_sz = _d(filled.get("totalSz"))
            avg_px = _d(filled.get("avgPx")) or None
            filled_qty = total_sz if total_sz > 0 else qty
            status = "filled" if filled_qty >= qty - _EPS else "canceled"
            self._remember_order(
                request.client_order_id,
                cloid=used_cloid,
                oid=oid,
                request=request,
                status=status,
                filled_qty=filled_qty,
                avg_fill_price=avg_px,
                cloid_unsupported=cloid_unsupported,
            )
            return Order(
                client_order_id=request.client_order_id,
                symbol=request.symbol,
                side=request.side,
                order_type=request.order_type,
                quantity=qty,
                price=limit_px if request.order_type in ("limit", "market") else request.price,
                order_id=None if oid is None else str(oid),
                filled_qty=round(filled_qty, 12),
                avg_fill_price=avg_px,
                status=status,
                reduce_only=bool(request.reduce_only),
                purpose=request.purpose,
                created_at=now,
                updated_at=now,
            )
        if isinstance(item, dict) and isinstance(item.get("resting"), dict):
            resting = item["resting"]
            oid = resting.get("oid")
            self._remember_order(
                request.client_order_id,
                cloid=used_cloid,
                oid=oid,
                request=request,
                status="open",
                filled_qty=0.0,
                cloid_unsupported=cloid_unsupported,
            )
            return Order(
                client_order_id=request.client_order_id,
                symbol=request.symbol,
                side=request.side,
                order_type=request.order_type,
                quantity=qty,
                price=request.price if request.price is not None else limit_px,
                order_id=None if oid is None else str(oid),
                filled_qty=0.0,
                avg_fill_price=None,
                status="open",
                reduce_only=bool(request.reduce_only),
                purpose=request.purpose,
                created_at=now,
                updated_at=now,
            )
        if item == "waitingForTrigger" or (
            isinstance(item, dict) and "waitingForTrigger" in item
        ):
            wt = item.get("waitingForTrigger") if isinstance(item, dict) else None
            oid = wt.get("oid") if isinstance(wt, dict) else None
            self._remember_order(
                request.client_order_id,
                cloid=used_cloid,
                oid=oid,
                request=request,
                status="open",
                filled_qty=0.0,
                cloid_unsupported=cloid_unsupported,
            )
            return Order(
                client_order_id=request.client_order_id,
                symbol=request.symbol,
                side=request.side,
                order_type=request.order_type,
                quantity=qty,
                price=request.price if request.price is not None else limit_px,
                order_id=None if oid is None else str(oid),
                filled_qty=0.0,
                avg_fill_price=None,
                status="open",
                reduce_only=bool(request.reduce_only),
                purpose=request.purpose,
                created_at=now,
                updated_at=now,
            )
        raise OrderRejectedError(f"unrecognized Hyperliquid order status: {item}")

    @staticmethod
    def _cancel_error(response) -> str | None:
        if not isinstance(response, dict):
            return f"unexpected Hyperliquid cancel response: {response!r}"
        if response.get("status") != "ok":
            return str(response.get("response") or response.get("error") or response)
        data = (response.get("response") or {}).get("data") or {}
        statuses = data.get("statuses") or []
        for item in statuses:
            if isinstance(item, dict) and item.get("error"):
                return str(item["error"])
        return None

    @staticmethod
    def _is_already_terminal_cancel_error(message: str) -> bool:
        lowered = str(message or "").lower()
        return (
            "never placed" in lowered
            or "already canceled" in lowered
            or "filled" in lowered
        )

    def cancel_order(self, client_order_id: str) -> Order:
        order = self.get_order(client_order_id)
        if order is None:
            raise OrderNotFoundError(f"order not found: {client_order_id}")
        if order.is_terminal:
            return order
        coin = self._coin(order.symbol)
        oid = None
        if order.order_id is not None:
            try:
                oid = int(order.order_id)
            except (TypeError, ValueError):
                oid = None
        if oid is None:
            oid = self._lookup_oid(client_order_id)
        use_cloid = self._has_real_cloid(client_order_id)
        cloid = self._lookup_cloid(client_order_id) if use_cloid else None
        response = None
        cancel_err = None
        if use_cloid and cloid:
            try:
                from hyperliquid.utils.signing import Cloid

                hl_cloid = Cloid.from_str(cloid)
            except Exception:  # noqa: BLE001
                hl_cloid = cloid
            try:
                response = self.exchange.cancel_by_cloid(coin, hl_cloid)
            except Exception as exc:  # noqa: BLE001
                raise self._exchange_error(exc) from exc
            cancel_err = self._cancel_error(response)
        if (not use_cloid or cancel_err) and oid is not None and hasattr(self.exchange, "cancel"):
            if not (cancel_err and self._is_already_terminal_cancel_error(cancel_err)):
                try:
                    response = self.exchange.cancel(coin, int(oid))
                except Exception as exc:  # noqa: BLE001
                    raise self._exchange_error(exc) from exc
                cancel_err = self._cancel_error(response)
        if cancel_err and not self._is_already_terminal_cancel_error(cancel_err):
            raise OrderRejectedError(f"Hyperliquid cancel rejected: {cancel_err}")
        refreshed = self.get_order(client_order_id)
        if refreshed is not None:
            if refreshed.is_terminal:
                return refreshed
            if cancel_err:
                raise OrderRejectedError(f"Hyperliquid cancel did not cancel order: {cancel_err}")
        canceled = Order.from_dict(order.to_dict())
        canceled.status = "canceled"
        canceled.updated_at = utc_now()
        if cloid:
            self._remember_order(
                client_order_id,
                cloid=cloid,
                oid=order.order_id,
                status="canceled",
                filled_qty=order.filled_qty,
                avg_fill_price=order.avg_fill_price,
            )
        return canceled


def build_hyperliquid_broker(cfg: dict, *, instruments=None, state_path=None) -> HyperliquidBroker:
    exec_cfg = (cfg or {}).get("execution", {}) or {}
    creds = load_hyperliquid_credentials(cfg)
    account = creds.get("account_address") or ""
    private_key = creds.get("private_key") or ""
    if not account or not private_key:
        from .security import hyperliquid_account_env, _secret_env_var, security_cfg

        sec = security_cfg(cfg)
        account_env = hyperliquid_account_env(cfg)
        key_env = _secret_env_var(sec, "hyperliquid_private_key", cfg)
        raise ConfigError(
            "missing Hyperliquid credentials: set "
            f"{account_env} and {key_env} (or use keychain)"
        )
    account = str(account).strip()
    if not (account.startswith("0x") and len(account) == 42):
        raise ConfigError(
            f"Hyperliquid account address must be a 42-char 0x address, got {account!r}"
        )
    from .execution import build_instruments

    return HyperliquidBroker(
        instruments or build_instruments(cfg),
        account_address=account,
        private_key=private_key,
        network=str(exec_cfg.get("hyperliquid_network", "mainnet")),
        slippage=float(exec_cfg.get("hyperliquid_slippage", 0.01)),
        state_path=state_path,
    )
