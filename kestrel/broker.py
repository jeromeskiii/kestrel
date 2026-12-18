from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, ROUND_UP
from pathlib import Path

VALID_SIDES = ("buy", "sell")
VALID_ORDER_TYPES = ("market", "limit", "stop_loss", "take_profit")
OPEN_STATUSES = ("open", "partially_filled")
TERMINAL_STATUSES = ("filled", "canceled", "rejected")
_EPS = 1e-9


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _d(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


class BrokerError(Exception):
    """Base class for broker adapter failures."""


class TransientBrokerError(BrokerError):
    """Retryable broker/network failure.

    For place_order the request may or may not have reached the broker, so
    callers should re-query by client_order_id before retrying.
    """


class OrderRejectedError(BrokerError):
    """Non-retryable order rejection (validation, balance, venue reject)."""

    def __init__(self, reason: str, code: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.code = code


class OrderNotFoundError(BrokerError):
    """The broker has no record of the requested client_order_id."""


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    tick_size: float
    lot_size: float
    min_notional: float

    def __post_init__(self):
        if not self.symbol:
            raise ValueError("instrument symbol is required")
        if _d(self.tick_size) <= 0:
            raise ValueError("tick_size must be positive")
        if _d(self.lot_size) <= 0:
            raise ValueError("lot_size must be positive")
        if _d(self.min_notional) < 0:
            raise ValueError("min_notional must be non-negative")

    @classmethod
    def from_dict(cls, symbol: str, data: dict) -> "InstrumentSpec":
        return cls(
            symbol=str(symbol),
            tick_size=float(data["tick_size"]),
            lot_size=float(data["lot_size"]),
            min_notional=float(data["min_notional"]),
        )

    def round_quantity(self, quantity: float) -> float:
        """Floor quantity to the lot step (never exceeds the requested amount)."""
        q = _d(quantity)
        if q <= 0:
            return 0.0
        lot = _d(self.lot_size)
        return float((q / lot).to_integral_value(rounding=ROUND_DOWN) * lot)

    def round_price(self, price: float, direction: str = "nearest") -> float:
        """Quantize a price onto the tick grid."""
        rounding = {"down": ROUND_DOWN, "up": ROUND_UP, "nearest": ROUND_HALF_UP}.get(direction)
        if rounding is None:
            raise ValueError(f"unknown rounding direction: {direction}")
        p = _d(price)
        tick = _d(self.tick_size)
        return float((p / tick).to_integral_value(rounding=rounding) * tick)

    def validate_price(self, price: float) -> None:
        p = _d(price)
        tick = _d(self.tick_size)
        if p <= 0:
            raise OrderRejectedError(f"price must be positive: {price}")
        if p % tick != 0:
            raise OrderRejectedError(
                f"price {price} is not on tick size {self.tick_size}"
            )

    def validate_quantity(self, quantity: float) -> None:
        q = _d(quantity)
        lot = _d(self.lot_size)
        if q <= 0 or q < lot:
            raise OrderRejectedError(
                f"quantity {quantity} is below lot size {self.lot_size}"
            )
        if q % lot != 0:
            raise OrderRejectedError(
                f"quantity {quantity} is not on lot size {self.lot_size}"
            )

    def validate_notional(self, quantity: float, price: float) -> None:
        notional = _d(quantity) * _d(price)
        if notional < _d(self.min_notional):
            raise OrderRejectedError(
                f"notional {float(notional):.8f} is below minimum {self.min_notional}"
            )


@dataclass(frozen=True)
class OrderRequest:
    client_order_id: str
    symbol: str
    side: str
    order_type: str = "market"
    quantity: float = 0.0
    price: float | None = None
    reduce_only: bool = False
    purpose: str | None = None


@dataclass
class Fill:
    fill_id: str
    ts: str
    order_id: str | None
    client_order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    fee: float = 0.0
    purpose: str | None = None
    reduce_only: bool = False
    source: str = "broker"

    def to_dict(self) -> dict:
        return {
            "fill_id": self.fill_id,
            "ts": self.ts,
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "price": self.price,
            "fee": self.fee,
            "purpose": self.purpose,
            "reduce_only": self.reduce_only,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Fill":
        return cls(
            fill_id=str(data["fill_id"]),
            ts=str(data.get("ts") or ""),
            order_id=data.get("order_id") or None,
            client_order_id=str(data.get("client_order_id") or ""),
            symbol=str(data.get("symbol") or ""),
            side=str(data.get("side") or ""),
            quantity=float(data.get("quantity") or 0.0),
            price=float(data.get("price") or 0.0),
            fee=float(data.get("fee") or 0.0),
            purpose=data.get("purpose") or None,
            reduce_only=bool(data.get("reduce_only", False)),
            source=str(data.get("source") or "broker"),
        )


@dataclass
class Order:
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    price: float | None = None
    order_id: str | None = None
    filled_qty: float = 0.0
    avg_fill_price: float | None = None
    status: str = "open"
    reject_reason: str | None = None
    reduce_only: bool = False
    purpose: str | None = None
    created_at: str | None = None
    updated_at: str | None = None

    @property
    def remaining_qty(self) -> float:
        return round(max(0.0, self.quantity - self.filled_qty), 12)

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict:
        return {
            "client_order_id": self.client_order_id,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side,
            "order_type": self.order_type,
            "quantity": self.quantity,
            "price": self.price,
            "filled_qty": self.filled_qty,
            "avg_fill_price": self.avg_fill_price,
            "status": self.status,
            "reject_reason": self.reject_reason,
            "reduce_only": self.reduce_only,
            "purpose": self.purpose,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Order":
        return cls(
            client_order_id=str(data["client_order_id"]),
            symbol=str(data["symbol"]),
            side=str(data["side"]),
            order_type=str(data["order_type"]),
            quantity=float(data.get("quantity", 0.0)),
            price=None if data.get("price") is None else float(data["price"]),
            order_id=data.get("order_id"),
            filled_qty=float(data.get("filled_qty", 0.0)),
            avg_fill_price=(
                None
                if data.get("avg_fill_price") is None
                else float(data["avg_fill_price"])
            ),
            status=str(data.get("status", "open")),
            reject_reason=data.get("reject_reason"),
            reduce_only=bool(data.get("reduce_only", False)),
            purpose=data.get("purpose"),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
        )


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0
    avg_price: float = 0.0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "quantity": self.quantity,
            "avg_price": self.avg_price,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Position":
        symbol = str(data.get("symbol") or "")
        return cls(
            symbol=symbol,
            quantity=float(data.get("quantity", 0.0)),
            avg_price=float(data.get("avg_price", 0.0)),
        )


class BrokerAdapter(ABC):
    """Minimal broker/exchange interface used by the execution layer."""

    @abstractmethod
    def get_instrument(self, symbol: str) -> InstrumentSpec:
        raise NotImplementedError

    @abstractmethod
    def get_balances(self) -> dict[str, dict[str, float]]:
        raise NotImplementedError

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        raise NotImplementedError

    @abstractmethod
    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        raise NotImplementedError

    @abstractmethod
    def get_order(self, client_order_id: str) -> Order | None:
        raise NotImplementedError

    @abstractmethod
    def place_order(self, request: OrderRequest) -> Order:
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, client_order_id: str) -> Order:
        raise NotImplementedError

    def get_market_price(self, symbol: str) -> float | None:
        return None

    def get_fills(self) -> list[Fill]:
        return []


class PaperBroker(BrokerAdapter):
    """Persistent simulated broker with realistic order-state semantics.

    - Idempotent place_order by client_order_id (matching duplicate returns the
      existing order; conflicting reuse is rejected).
    - Market/limit/stop-loss/take-profit orders matched against a mark price.
    - Partial fills via partial_fill_ratio (the order fills up to the ratio and
      leaves the remainder open for the caller to cancel).
    - Rejections for invalid tick/lot/min-notional, balances, and positions.
    """

    def __init__(
        self,
        instruments,
        *,
        initial_balances: dict[str, float] | None = None,
        state_path=None,
        quote_currency: str = "USDT",
        partial_fill_ratio: float = 1.0,
        fee_bps: float = 0.0,
        slippage_bps: float = 0.0,
        market_type: str = "any",
    ):
        mt = str(market_type).strip().lower()
        if mt not in ("any", "spot", "futures", "margin"):
            raise ValueError(f"invalid market_type: {market_type!r}")
        self.market_type = mt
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
            raise ValueError("PaperBroker requires at least one instrument")

        ratio = float(partial_fill_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError("partial_fill_ratio must be in (0, 1]")
        self.partial_fill_ratio = ratio
        self.quote_currency = quote_currency.upper()
        self.fee_rate = float(fee_bps) / 10000.0
        self.slip_rate = float(slippage_bps) / 10000.0
        self.state_path = Path(state_path) if state_path else None

        if self.state_path and self.state_path.exists():
            self._state = json.loads(self.state_path.read_text())
            self._state.setdefault("seq", 0)
            self._state.setdefault("balances", {})
            self._state.setdefault("positions", {})
            self._state.setdefault("orders", {})
            self._state.setdefault("fills", [])
            self._state.setdefault("fill_seq", 0)
            self._state.setdefault("market_prices", {})
        else:
            balances = {}
            source = initial_balances or {self.quote_currency: 10000.0}
            for asset, amount in source.items():
                balances[str(asset).upper()] = {"free": float(amount), "locked": 0.0}
            self._state = {
                "seq": 0,
                "balances": balances,
                "positions": {},
                "orders": {},
                "fills": [],
                "fill_seq": 0,
                "market_prices": {},
            }

    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.state_path)

    def get_instrument(self, symbol: str) -> InstrumentSpec:
        spec = self.instruments.get(symbol)
        if spec is None:
            raise OrderRejectedError(f"unknown symbol: {symbol}")
        return spec

    def get_market_price(self, symbol: str) -> float | None:
        value = self._state["market_prices"].get(symbol)
        return None if value is None else float(value)

    def set_market_price(self, symbol: str, price: float) -> None:
        self.get_instrument(symbol)
        px = float(price)
        if px <= 0:
            raise ValueError("market price must be positive")
        self._state["market_prices"][symbol] = px
        self._match_open_orders(symbol)
        self._save()

    def get_balances(self) -> dict[str, dict[str, float]]:
        out = {}
        for asset, balance in self._state["balances"].items():
            free = float(balance.get("free", 0.0))
            locked = float(balance.get("locked", 0.0))
            out[asset] = {
                "free": round(free, 8),
                "locked": round(locked, 8),
                "total": round(free + locked, 8),
            }
        return out

    def get_positions(self) -> dict[str, Position]:
        out = {}
        for symbol, data in self._state["positions"].items():
            qty = float(data.get("quantity", 0.0))
            if abs(qty) > _EPS:
                out[symbol] = Position(
                    symbol=symbol,
                    quantity=round(qty, 12),
                    avg_price=round(float(data.get("avg_price", 0.0)), 8),
                )
        return out

    def _find_order(self, client_order_id: str) -> Order | None:
        data = self._state["orders"].get(client_order_id)
        return Order.from_dict(data) if data else None

    def _save_order(self, order: Order) -> None:
        self._state["orders"][order.client_order_id] = order.to_dict()

    def get_fills(self) -> list[Fill]:
        return [
            Fill.from_dict(data)
            for data in (self._state.get("fills") or [])
            if isinstance(data, dict)
        ]

    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        orders = []
        for data in self._state["orders"].values():
            order = Order.from_dict(data)
            if not order.is_open:
                continue
            if symbol is not None and order.symbol != symbol:
                continue
            orders.append(order)
        orders.sort(key=lambda o: (o.created_at or "", o.client_order_id))
        return orders

    def get_order(self, client_order_id: str) -> Order | None:
        order = self._find_order(client_order_id)
        if order is None:
            return None
        if order.is_open:
            changed = False
            try:
                changed = self._try_fill_order(order)
            except OrderRejectedError as exc:
                order.status = "rejected"
                order.reject_reason = str(exc)
                order.updated_at = utc_now()
                changed = True
            if changed:
                self._save_order(order)
                self._save()
        return order

    def _match_open_orders(self, symbol: str) -> bool:
        changed = False
        for client_order_id in list(self._state["orders"].keys()):
            order = Order.from_dict(self._state["orders"][client_order_id])
            if order.symbol != symbol or not order.is_open:
                continue
            try:
                filled = self._try_fill_order(order)
            except OrderRejectedError as exc:
                order.status = "rejected"
                order.reject_reason = str(exc)
                order.updated_at = utc_now()
                self._save_order(order)
                changed = True
                continue
            if filled:
                self._save_order(order)
                changed = True
        return changed

    def place_order(self, request: OrderRequest) -> Order:
        existing = self._find_order(request.client_order_id)
        if existing is not None:
            same = (
                existing.symbol == request.symbol
                and existing.side == request.side
                and existing.order_type == request.order_type
                and abs(existing.quantity - request.quantity) <= _EPS
                and existing.reduce_only == request.reduce_only
                and (
                    (existing.price is None and request.price is None)
                    or (
                        existing.price is not None
                        and request.price is not None
                        and abs(existing.price - request.price) <= _EPS
                    )
                )
            )
            if same:
                return existing
            raise OrderRejectedError(
                f"client_order_id {request.client_order_id} already exists with different parameters"
            )

        spec = self.get_instrument(request.symbol)
        if request.side not in VALID_SIDES:
            raise OrderRejectedError(f"invalid side: {request.side}")
        if request.order_type not in VALID_ORDER_TYPES:
            raise OrderRejectedError(f"invalid order_type: {request.order_type}")
        spec.validate_quantity(request.quantity)

        if request.order_type == "market":
            price = None
            mark = self.get_market_price(request.symbol)
            if mark is None:
                raise OrderRejectedError(
                    f"no market price available for {request.symbol}"
                )
            ref_price = mark
        else:
            if request.price is None:
                raise OrderRejectedError(
                    f"{request.order_type} order requires a price"
                )
            spec.validate_price(request.price)
            price = float(request.price)
            ref_price = price
        spec.validate_notional(request.quantity, ref_price)

        pos_state = self._state["positions"].get(request.symbol) or {}
        pos_qty = float(pos_state.get("quantity", 0.0))
        if self.market_type == "spot" and request.side == "sell":
            if pos_qty + _EPS < request.quantity:
                raise OrderRejectedError(
                    f"spot market cannot short {request.symbol}: sell "
                    f"{request.quantity} exceeds long position {pos_qty}"
                )
        if request.reduce_only:
            if request.side == "sell" and pos_qty + _EPS < request.quantity:
                raise OrderRejectedError(
                    f"reduce_only sell exceeds long position ({pos_qty})"
                )
            if request.side == "buy" and -pos_qty + _EPS < request.quantity:
                raise OrderRejectedError(
                    f"reduce_only buy exceeds short position ({-pos_qty})"
                )

        seq = int(self._state.get("seq", 0)) + 1
        now = utc_now()
        order = Order(
            client_order_id=request.client_order_id,
            order_id=f"paper-{seq:06d}",
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=float(request.quantity),
            price=price,
            reduce_only=bool(request.reduce_only),
            purpose=request.purpose,
            status="open",
            created_at=now,
            updated_at=now,
        )
        try:
            self._try_fill_order(order)
        except OrderRejectedError:
            raise
        else:
            self._state["seq"] = seq
            self._save_order(order)
            self._save()
            return order

    def _fill_price(self, order: Order, mark: float) -> float | None:
        slip = self.slip_rate
        if order.order_type == "market":
            return mark * (1.0 + slip) if order.side == "buy" else mark * (1.0 - slip)
        px = float(order.price) if order.price is not None else None
        if px is None:
            return None
        if order.order_type == "limit":
            if order.side == "buy" and mark <= px:
                return min(mark, px)
            if order.side == "sell" and mark >= px:
                return max(mark, px)
            return None
        if order.order_type == "stop_loss":
            if order.side == "sell" and mark <= px:
                return mark * (1.0 - slip)
            if order.side == "buy" and mark >= px:
                return mark * (1.0 + slip)
            return None
        if order.order_type == "take_profit":
            if order.side == "sell" and mark >= px:
                return max(mark, px)
            if order.side == "buy" and mark <= px:
                return min(mark, px)
            return None
        return None

    def _fillable_qty(self, order: Order, spec: InstrumentSpec) -> float:
        if self.partial_fill_ratio >= 1.0:
            return order.remaining_qty
        cap = spec.round_quantity(order.quantity * self.partial_fill_ratio)
        remaining_cap = max(0.0, cap - order.filled_qty)
        qty = spec.round_quantity(min(order.remaining_qty, remaining_cap))
        if qty >= order.remaining_qty - _EPS:
            return order.remaining_qty
        return qty

    def _try_fill_order(self, order: Order) -> bool:
        if not order.is_open:
            return False
        mark = self.get_market_price(order.symbol)
        if mark is None:
            return False
        fill_px = self._fill_price(order, mark)
        if fill_px is None:
            return False
        spec = self.get_instrument(order.symbol)
        fill_qty = self._fillable_qty(order, spec)
        if fill_qty <= _EPS:
            return False
        fill_px = round(fill_px, 8)
        self._apply_fill(order, fill_qty, fill_px)
        return True

    def _apply_fill(self, order: Order, fill_qty: float, fill_px: float) -> None:
        notional = fill_qty * fill_px
        fee = notional * self.fee_rate
        quote = self.quote_currency
        pos_data = self._state["positions"].get(order.symbol) or {
            "quantity": 0.0,
            "avg_price": 0.0,
        }
        pos_qty = float(pos_data.get("quantity", 0.0))
        available = float(
            (self._state["balances"].get(quote) or {}).get("free", 0.0)
        )

        if order.side == "buy":
            cost = notional + fee
            if available + _EPS < cost:
                raise OrderRejectedError(
                    f"insufficient {quote} balance: need {cost:.8f}, have {available:.8f}"
                )
        if order.reduce_only:
            if order.side == "sell" and pos_qty + _EPS < fill_qty:
                raise OrderRejectedError(
                    f"reduce_only sell exceeds long position {pos_qty}"
                )
            if order.side == "buy" and -pos_qty + _EPS < fill_qty:
                raise OrderRejectedError(
                    f"reduce_only buy exceeds short position {-pos_qty}"
                )

        balance = self._state["balances"].setdefault(
            quote, {"free": 0.0, "locked": 0.0}
        )
        if order.side == "buy":
            balance["free"] = round(float(balance.get("free", 0.0)) - (notional + fee), 8)
        else:
            balance["free"] = round(float(balance.get("free", 0.0)) + (notional - fee), 8)

        signed_delta = fill_qty if order.side == "buy" else -fill_qty
        old_qty = pos_qty
        new_qty = round(old_qty + signed_delta, 10)
        old_avg = float(pos_data.get("avg_price", 0.0))
        if abs(new_qty) <= _EPS:
            new_qty = 0.0
            new_avg = 0.0
        elif old_qty == 0.0 or (old_qty > 0) == (new_qty > 0):
            new_avg = (abs(old_qty) * old_avg + fill_qty * fill_px) / abs(new_qty)
        elif abs(new_qty) < abs(old_qty):
            new_avg = old_avg
        else:
            new_avg = fill_px
        if new_qty == 0.0:
            self._state["positions"].pop(order.symbol, None)
        else:
            self._state["positions"][order.symbol] = {
                "quantity": new_qty,
                "avg_price": round(new_avg, 8),
            }

        old_filled_value = order.filled_qty * (order.avg_fill_price or 0.0)
        order.filled_qty = round(order.filled_qty + fill_qty, 10)
        order.avg_fill_price = round(
            (old_filled_value + fill_qty * fill_px) / order.filled_qty, 8
        )
        if order.filled_qty >= order.quantity - _EPS:
            order.filled_qty = order.quantity
            order.status = "filled"
        else:
            order.status = "partially_filled"
        fill_ts = utc_now()
        order.updated_at = fill_ts
        fill_seq = int(self._state.get("fill_seq", 0)) + 1
        self._state["fill_seq"] = fill_seq
        self._state.setdefault("fills", []).append(
            Fill(
                fill_id=f"paper-fill-{fill_seq:08d}",
                ts=fill_ts,
                order_id=order.order_id,
                client_order_id=order.client_order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=round(fill_qty, 10),
                price=round(fill_px, 8),
                fee=round(fee, 8),
                purpose=order.purpose,
                reduce_only=bool(order.reduce_only),
                source="broker",
            ).to_dict()
        )

    def cancel_order(self, client_order_id: str) -> Order:
        order = self._find_order(client_order_id)
        if order is None:
            raise OrderNotFoundError(f"order not found: {client_order_id}")
        if order.is_terminal:
            return order
        order.status = "canceled"
        order.updated_at = utc_now()
        self._save_order(order)
        self._save()
        return order
