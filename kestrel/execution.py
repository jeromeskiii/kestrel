from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Callable

from .broker import (
    BrokerAdapter,
    BrokerError,
    InstrumentSpec,
    Order,
    OrderNotFoundError,
    OrderRejectedError,
    OrderRequest,
    PaperBroker,
    Position,
    TransientBrokerError,
)
from .config import ConfigError, state_paths, utc_now
from .monitor import emit_alert
from .security import validate_key_safety
from .risk import (
    RiskError,
    check_order_allowed,
    record_auto_halt,
)
from .venue import market_type, validate_market_config

_EPS = 1e-9


class ExecutionError(Exception):
    """Raised when an execution operation cannot be completed safely."""


def make_client_order_id(intent_key: str, leg: str = "entry") -> str:
    """Deterministic client order id for one leg of an intent.

    Retries and process restarts reuse the same id, so the broker can reject
    duplicates and the execution layer can look up an ambiguous submission.
    """
    digest = hashlib.sha256(f"{intent_key}:{leg}".encode("utf-8")).hexdigest()[:16]
    return f"kst-{digest}"


def load_execution_state(state_dir) -> dict:
    p = state_paths(state_dir)["execution"]
    if not p.exists():
        return {
            "orders": {},
            "positions": {},
            "balances": {},
            "last_reconcile": None,
        }
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError) as exc:
        raise ExecutionError(f"invalid execution state {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ExecutionError(f"invalid execution state {p}: expected object")
    data.setdefault("orders", {})
    data.setdefault("positions", {})
    data.setdefault("balances", {})
    data.setdefault("last_reconcile", None)
    return data


def save_execution_state(state_dir, state: dict) -> None:
    p = state_paths(state_dir)["execution"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def build_instruments(cfg: dict) -> dict[str, InstrumentSpec]:
    exec_cfg = cfg.get("execution", {}) or {}
    instruments: dict[str, InstrumentSpec] = {}
    for symbol, data in (exec_cfg.get("instruments") or {}).items():
        instruments[str(symbol)] = InstrumentSpec.from_dict(str(symbol), data)
    symbol = exec_cfg.get("symbol")
    if symbol and str(symbol) not in instruments:
        instruments[str(symbol)] = InstrumentSpec(
            symbol=str(symbol),
            tick_size=float(exec_cfg.get("tick_size", 0.01)),
            lot_size=float(exec_cfg.get("lot_size", 0.0001)),
            min_notional=float(exec_cfg.get("min_notional", 0.0)),
        )
    if not instruments:
        raise ConfigError("execution must define at least one instrument")
    return instruments


def build_engine(
    state_dir,
    cfg: dict,
    *,
    bars=None,
    adapter: BrokerAdapter | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> "ExecutionEngine":
    """Construct an ExecutionEngine from config, using PaperBroker by default."""
    exec_cfg = cfg.get("execution", {}) or {}
    validate_market_config(cfg)
    validate_key_safety(cfg)
    if adapter is None:
        broker_kind = str(exec_cfg.get("broker", "paper")).strip().lower()
        if broker_kind == "hyperliquid":
            from .hyperliquid import build_hyperliquid_broker

            instruments = build_instruments(cfg)
            adapter = build_hyperliquid_broker(
                cfg,
                instruments=instruments,
                state_path=state_paths(state_dir)["hyperliquid"],
            )
        elif broker_kind != "paper":
            raise ConfigError(
                f"unsupported execution broker {broker_kind!r}; use 'paper' or 'hyperliquid'"
            )
        else:
            instruments = build_instruments(cfg)
            quote = str(exec_cfg.get("quote_currency", "USDT")).upper()
            balances = exec_cfg.get("paper_initial_balances") or {
                quote: float(cfg.get("initial_capital", 10000.0))
            }
            costs = cfg.get("costs", {}) or {}
            adapter = PaperBroker(
                instruments,
                initial_balances={str(k).upper(): float(v) for k, v in balances.items()},
                state_path=state_paths(state_dir)["broker"],
                quote_currency=quote,
                partial_fill_ratio=float(exec_cfg.get("paper_partial_fill_ratio", 1.0)),
                fee_bps=float(exec_cfg.get("fee_bps", costs.get("fee_bps", 0.0))),
                slippage_bps=float(
                    exec_cfg.get("slippage_bps", costs.get("slippage_bps", 0.0))
                ),
                market_type=market_type(cfg),
            )
            if bars:
                symbol = str(exec_cfg.get("symbol") or next(iter(instruments)))
                if symbol in instruments:
                    adapter.set_market_price(symbol, float(bars[-1].close))
    engine_config = dict(exec_cfg)
    engine_config["risk"] = dict(cfg.get("risk") or {})
    engine_config["goals"] = dict(cfg.get("goals") or {})
    engine_config["ops"] = dict(cfg.get("ops") or {})
    engine_config["initial_capital"] = float(cfg.get("initial_capital", 10000.0))
    return ExecutionEngine(adapter, state_dir, config=engine_config, sleep=sleep)


class ExecutionEngine:
    """Broker-facing execution layer: place/cancel, retries, and reconciliation."""

    def __init__(
        self,
        adapter: BrokerAdapter,
        state_dir,
        *,
        config: dict | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.adapter = adapter
        self.state_dir = state_dir
        self.config = dict(config or {})
        self.max_retries = max(0, int(self.config.get("max_retries", 3)))
        self.retry_backoff_seconds = max(
            0.0, float(self.config.get("retry_backoff_seconds", 0.1))
        )
        self.order_timeout_seconds = max(
            0.0, float(self.config.get("order_timeout_seconds", 1.0))
        )
        self.poll_interval_seconds = max(
            0.0, float(self.config.get("poll_interval_seconds", 0.05))
        )
        self._sleep = sleep
        self.state = load_execution_state(state_dir)
        self.risk_config = dict(self.config.get("risk") or {})
        self.goals = dict(self.config.get("goals") or {})
        self.ops_config = dict(self.config.get("ops") or {})
        self.initial_capital = float(self.config.get("initial_capital", 10000.0))

    def _emit_order_alert(
        self, message: str, *, severity: str = "warning", details: dict | None = None
    ) -> None:
        emit_alert(
            self.state_dir,
            {"ops": self.ops_config},
            "order_error",
            message,
            severity=severity,
            details=details,
        )

    def _risk_cfg(self) -> dict:
        return {
            "risk": self.risk_config,
            "goals": self.goals,
            "initial_capital": self.initial_capital,
        }

    def _save(self) -> None:
        save_execution_state(self.state_dir, self.state)

    def _local_order(self, client_order_id: str) -> Order | None:
        data = self.state.get("orders", {}).get(client_order_id)
        return Order.from_dict(data) if data else None

    def _record_order(self, order: Order) -> None:
        self.state.setdefault("orders", {})[order.client_order_id] = order.to_dict()
        self._save()

    def _lookup_order_optional(self, client_order_id: str) -> Order | None:
        try:
            return self.adapter.get_order(client_order_id)
        except (OrderNotFoundError, TransientBrokerError):
            return None

    def _call_with_retries(self, fn, description: str):
        attempts = 0
        while True:
            try:
                return fn()
            except TransientBrokerError as exc:
                attempts += 1
                if attempts > self.max_retries:
                    raise ExecutionError(
                        f"{description} failed after {attempts} attempts: {exc}"
                    ) from exc
                self._sleep(self.retry_backoff_seconds * (2 ** (attempts - 1)))

    def _get_order_with_retries(self, client_order_id: str) -> Order:
        attempts = 0
        while True:
            try:
                order = self.adapter.get_order(client_order_id)
            except OrderNotFoundError as exc:
                raise ExecutionError(
                    f"order not found at broker: {client_order_id}"
                ) from exc
            except TransientBrokerError as exc:
                attempts += 1
                if attempts > self.max_retries:
                    raise ExecutionError(
                        f"get_order({client_order_id}) failed after {attempts} attempts: {exc}"
                    ) from exc
                self._sleep(self.retry_backoff_seconds * (2 ** (attempts - 1)))
                continue
            if order is None:
                raise ExecutionError(f"order not found at broker: {client_order_id}")
            self._record_order(order)
            return order

    def _sync_account(self) -> None:
        try:
            positions = self.adapter.get_positions()
            balances = self.adapter.get_balances()
        except BrokerError:
            return
        self.state["positions"] = {
            sym: pos.to_dict()
            for sym, pos in sorted(positions.items())
            if isinstance(pos, Position) and abs(pos.quantity) > _EPS
        }
        self.state["balances"] = balances
        self._save()

    @staticmethod
    def _rejected_order(
        *,
        client_order_id: str,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: float | None,
        purpose: str | None,
        reason: str,
        reduce_only: bool = False,
    ) -> Order:
        now = utc_now()
        return Order(
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=float(quantity),
            price=None if price is None else float(price),
            status="rejected",
            reject_reason=reason,
            reduce_only=reduce_only,
            purpose=purpose,
            created_at=now,
            updated_at=now,
        )

    def _make_request(
        self,
        *,
        client_order_id: str,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str,
        price: float | None,
        reduce_only: bool,
        purpose: str | None,
    ) -> OrderRequest:
        side = str(side).lower()
        if side not in ("buy", "sell"):
            raise OrderRejectedError(f"invalid side: {side}")
        if order_type not in ("market", "limit", "stop_loss", "take_profit"):
            raise OrderRejectedError(f"invalid order_type: {order_type}")
        spec = self.adapter.get_instrument(symbol)
        try:
            qty = spec.round_quantity(float(quantity))
        except (TypeError, ValueError) as exc:
            raise OrderRejectedError(f"invalid quantity: {quantity}") from exc
        if qty <= 0 or qty < spec.lot_size:
            raise OrderRejectedError(
                f"quantity {quantity} is below lot size {spec.lot_size}"
            )
        if order_type == "market":
            normalized_price = None
            ref_price = self.adapter.get_market_price(symbol)
        else:
            if price is None:
                raise OrderRejectedError(f"{order_type} order requires a price")
            direction = (
                ("down" if side == "buy" else "up")
                if order_type == "limit"
                else "nearest"
            )
            normalized_price = spec.round_price(float(price), direction)
            spec.validate_price(normalized_price)
            ref_price = normalized_price
        if ref_price is not None:
            spec.validate_notional(qty, ref_price)
        return OrderRequest(
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=qty,
            price=normalized_price,
            reduce_only=reduce_only,
            purpose=purpose,
        )

    def _place_with_retries(self, request: OrderRequest) -> Order:
        existing = self._lookup_order_optional(request.client_order_id)
        if existing is not None:
            self._record_order(existing)
            return existing
        if not request.reduce_only:
            price_ref = (
                request.price
                if request.price is not None
                else self.adapter.get_market_price(request.symbol)
            )
            current_qty = None
            try:
                pos = (self.adapter.get_positions() or {}).get(request.symbol)
                current_qty = float(pos.quantity) if pos is not None else 0.0
            except Exception:  # noqa: BLE001
                current_qty = None
            try:
                check_order_allowed(
                    self.state_dir,
                    self._risk_cfg(),
                    symbol=request.symbol,
                    side=request.side,
                    quantity=request.quantity,
                    price=price_ref,
                    reduce_only=False,
                    current_position_qty=current_qty,
                    count_order=True,
                )
            except RiskError as exc:
                self._emit_order_alert(
                    f"risk blocked order: {exc}",
                    details={
                        "client_order_id": request.client_order_id,
                        "symbol": request.symbol,
                        "side": request.side,
                        "quantity": request.quantity,
                        "reason": str(exc),
                    },
                )
                raise

        attempts = 0
        while True:
            try:
                order = self.adapter.place_order(request)
            except TransientBrokerError as exc:
                # The request may have been accepted before the transport failed.
                # Look it up by client_order_id before resubmitting.
                existing = self._lookup_order_optional(request.client_order_id)
                if existing is not None:
                    self._record_order(existing)
                    return existing
                attempts += 1
                if attempts > self.max_retries:
                    message = (
                        f"place_order({request.client_order_id}) failed after "
                        f"{attempts} attempts: {exc}"
                    )
                    self._emit_order_alert(
                        message,
                        severity="error",
                        details={
                            "client_order_id": request.client_order_id,
                            "symbol": request.symbol,
                            "side": request.side,
                            "quantity": request.quantity,
                            "reason": str(exc),
                        },
                    )
                    raise ExecutionError(message) from exc
                self._sleep(self.retry_backoff_seconds * (2 ** (attempts - 1)))
                continue
            except OrderRejectedError as exc:
                self._emit_order_alert(
                    f"order rejected: {exc}",
                    details={
                        "client_order_id": request.client_order_id,
                        "symbol": request.symbol,
                        "side": request.side,
                        "quantity": request.quantity,
                        "reason": str(exc),
                    },
                )
                rejected = self._rejected_order(
                    client_order_id=request.client_order_id,
                    symbol=request.symbol,
                    side=request.side,
                    order_type=request.order_type,
                    quantity=request.quantity,
                    price=request.price,
                    purpose=request.purpose,
                    reason=str(exc),
                    reduce_only=request.reduce_only,
                )
                self._record_order(rejected)
                return rejected
            if order.status == "rejected":
                self._emit_order_alert(
                    f"order rejected: {order.reject_reason or 'rejected'}",
                    details={
                        "client_order_id": order.client_order_id,
                        "symbol": order.symbol,
                        "side": order.side,
                        "quantity": order.quantity,
                        "reason": order.reject_reason,
                    },
                )
                self._record_order(order)
                return order
            self._record_order(order)
            return order

    def _wait_for_terminal(self, client_order_id: str, timeout: float | None = None) -> Order:
        timeout = self.order_timeout_seconds if timeout is None else max(0.0, timeout)
        deadline = time.monotonic() + timeout
        order = self._get_order_with_retries(client_order_id)
        while order.is_open:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._sleep(min(self.poll_interval_seconds, remaining))
            order = self._get_order_with_retries(client_order_id)
            if time.monotonic() >= deadline and order.is_open:
                break
        return order

    def submit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        order_type: str = "market",
        price: float | None = None,
        client_order_id: str | None = None,
        intent_key: str | None = None,
        purpose: str = "entry",
        reduce_only: bool = False,
    ) -> Order:
        """Place one order with normalization, idempotency and retries.

        Validation and broker rejects are returned as an Order with
        status="rejected" and recorded in execution state. Transport failures
        are retried with the same client_order_id; exhausting retries raises
        ExecutionError.
        """
        if not client_order_id:
            if intent_key:
                client_order_id = make_client_order_id(intent_key, purpose or "order")
            else:
                client_order_id = make_client_order_id(
                    f"auto:{uuid.uuid4().hex}", purpose or "order"
                )
        local = self._local_order(client_order_id)
        if local is not None and local.status == "rejected":
            return local
        try:
            request = self._make_request(
                client_order_id=client_order_id,
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=order_type,
                price=price,
                reduce_only=reduce_only,
                purpose=purpose,
            )
        except OrderRejectedError as exc:
            self._emit_order_alert(
                f"order rejected: {exc}",
                details={
                    "client_order_id": client_order_id,
                    "symbol": symbol,
                    "side": str(side).lower(),
                    "quantity": quantity,
                    "reason": str(exc),
                },
            )
            rejected = self._rejected_order(
                client_order_id=client_order_id,
                symbol=symbol,
                side=str(side).lower(),
                order_type=order_type,
                quantity=quantity,
                price=price,
                purpose=purpose,
                reason=str(exc),
                reduce_only=reduce_only,
            )
            self._record_order(rejected)
            return rejected
        return self._place_with_retries(request)

    def cancel_order(self, client_order_id: str) -> Order:
        """Cancel an order idempotently; terminal orders return their state."""
        local = self._local_order(client_order_id)
        if local is not None and local.is_terminal:
            return local
        attempts = 0
        while True:
            try:
                order = self.adapter.cancel_order(client_order_id)
                self._record_order(order)
                self._sync_account()
                return order
            except OrderNotFoundError as exc:
                raise ExecutionError(
                    f"cannot cancel unknown order: {client_order_id}"
                ) from exc
            except TransientBrokerError as exc:
                attempts += 1
                if attempts > self.max_retries:
                    raise ExecutionError(
                        f"cancel_order({client_order_id}) failed after {attempts} attempts: {exc}"
                    ) from exc
                self._sleep(self.retry_backoff_seconds * (2 ** (attempts - 1)))
            except OrderRejectedError as exc:
                current = self._lookup_order_optional(client_order_id)
                if current is not None:
                    self._record_order(current)
                    self._sync_account()
                    return current
                raise ExecutionError(
                    f"cancel rejected for {client_order_id}: {exc}"
                ) from exc

    def _bracket_result(
        self,
        intent_key: str,
        symbol: str,
        side: str,
        entry: Order,
        stop: Order | None,
        take: Order | None,
        *,
        errors: list[str] | None = None,
        protection_failed: bool = False,
    ) -> dict:
        errors = list(errors or [])
        filled = float(entry.filled_qty or 0.0)
        if entry.status == "rejected":
            status = "rejected"
        elif entry.status == "filled":
            status = "filled"
        elif filled > _EPS:
            status = "partially_filled"
        elif entry.status == "canceled":
            status = "canceled"
        else:
            status = entry.status

        protection_orders = [o for o in (stop, take) if o is not None]
        if protection_failed or any(o.status == "rejected" for o in protection_orders):
            protection_status = "failed"
        elif not protection_orders:
            protection_status = "none"
        elif any(o.status == "filled" for o in protection_orders):
            protection_status = "triggered"
        elif all(o.is_open for o in protection_orders):
            protection_status = "complete"
        else:
            protection_status = "partial"

        protected_qty = max(
            (
                float(o.quantity)
                for o in protection_orders
                if o.status != "rejected"
            ),
            default=0.0,
        )
        ok = (
            status in ("filled", "partially_filled")
            and filled > _EPS
            and protection_status != "failed"
        )
        return {
            "ok": ok,
            "status": status,
            "protected_qty": protected_qty,
            "protection_status": protection_status,
            "intent_key": intent_key,
            "symbol": symbol,
            "side": side,
            "entry": entry.to_dict(),
            "stop_loss": stop.to_dict() if stop is not None else None,
            "take_profit": take.to_dict() if take is not None else None,
            "errors": errors,
        }

    def place_bracket(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        entry_type: str = "market",
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        intent_key: str | None = None,
        reference_price: float | None = None,
    ) -> dict:
        """Place entry + stop-loss + take-profit for one intent.

        Idempotent on intent_key: repeating the same intent returns the
        existing orders instead of creating duplicates. If the entry only
        partially fills, the unfilled remainder is canceled and protective
        orders are sized to the filled quantity.
        """
        side = str(side).lower()
        if side not in ("buy", "sell"):
            raise OrderRejectedError(f"invalid side: {side}")
        if intent_key is None:
            intent_key = f"auto:{uuid.uuid4().hex}"
        intent_key = str(intent_key)
        entry_cid = make_client_order_id(intent_key, "entry")
        sl_cid = make_client_order_id(intent_key, "stop_loss")
        tp_cid = make_client_order_id(intent_key, "take_profit")

        existing_entry = self._local_order(entry_cid)
        if existing_entry is not None and existing_entry.is_terminal:
            broker_order = self._lookup_order_optional(entry_cid)
            if broker_order is not None:
                self._record_order(broker_order)
                existing_entry = broker_order
            stop_existing = self._local_order(sl_cid)
            take_existing = self._local_order(tp_cid)
            missing_protection = float(existing_entry.filled_qty or 0.0) > _EPS and (
                (stop_loss is not None and stop_existing is None)
                or (take_profit is not None and take_existing is None)
            )
            if existing_entry.status == "rejected" or not missing_protection:
                return self._bracket_result(
                    intent_key,
                    symbol,
                    side,
                    existing_entry,
                    stop_existing,
                    take_existing,
                )

        try:
            spec = self.adapter.get_instrument(symbol)
            entry_request = self._make_request(
                client_order_id=entry_cid,
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=entry_type,
                price=price,
                reduce_only=False,
                purpose="entry",
            )
        except OrderRejectedError as exc:
            self._emit_order_alert(
                f"entry order rejected: {exc}",
                details={
                    "client_order_id": entry_cid,
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "reason": str(exc),
                },
            )
            rejected = self._rejected_order(
                client_order_id=entry_cid,
                symbol=symbol,
                side=side,
                order_type=entry_type,
                quantity=quantity,
                price=price,
                purpose="entry",
                reason=str(exc),
            )
            self._record_order(rejected)
            return self._bracket_result(
                intent_key, symbol, side, rejected, None, None
            )

        ref = entry_request.price
        if ref is None:
            ref = (
                float(reference_price)
                if reference_price is not None
                else self.adapter.get_market_price(symbol)
            )
        normalized_sl = None
        normalized_tp = None
        try:
            if stop_loss is not None:
                normalized_sl = spec.round_price(float(stop_loss), "nearest")
                spec.validate_price(normalized_sl)
                if ref is not None:
                    if side == "buy" and normalized_sl >= ref:
                        raise OrderRejectedError(
                            f"stop_loss {normalized_sl} must be below entry {ref} for a long"
                        )
                    if side == "sell" and normalized_sl <= ref:
                        raise OrderRejectedError(
                            f"stop_loss {normalized_sl} must be above entry {ref} for a short"
                        )
            if take_profit is not None:
                normalized_tp = spec.round_price(float(take_profit), "nearest")
                spec.validate_price(normalized_tp)
                if ref is not None:
                    if side == "buy" and normalized_tp <= ref:
                        raise OrderRejectedError(
                            f"take_profit {normalized_tp} must be above entry {ref} for a long"
                        )
                    if side == "sell" and normalized_tp >= ref:
                        raise OrderRejectedError(
                            f"take_profit {normalized_tp} must be below entry {ref} for a short"
                        )
        except OrderRejectedError as exc:
            self._emit_order_alert(
                f"entry order rejected: {exc}",
                details={
                    "client_order_id": entry_cid,
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "reason": str(exc),
                },
            )
            rejected = self._rejected_order(
                client_order_id=entry_cid,
                symbol=symbol,
                side=side,
                order_type=entry_type,
                quantity=quantity,
                price=price,
                purpose="entry",
                reason=str(exc),
            )
            self._record_order(rejected)
            return self._bracket_result(
                intent_key, symbol, side, rejected, None, None
            )

        errors: list[str] = []
        entry_order = self._place_with_retries(entry_request)
        if entry_order.status == "rejected":
            return self._bracket_result(
                intent_key, symbol, side, entry_order, None, None
            )

        if not entry_order.is_terminal:
            entry_order = self._wait_for_terminal(entry_cid)
        if entry_order.is_open:
            try:
                entry_order = self.cancel_order(entry_cid)
            except ExecutionError as exc:
                errors.append(str(exc))
                current = self._lookup_order_optional(entry_cid)
                if current is not None:
                    self._record_order(current)
                    entry_order = current
        self._sync_account()
        filled = float(entry_order.filled_qty or 0.0)
        if filled <= _EPS:
            return self._bracket_result(
                intent_key, symbol, side, entry_order, None, None, errors=errors
            )

        protect_qty = spec.round_quantity(filled)
        opposite = "sell" if side == "buy" else "buy"
        stop_order = None
        take_order = None
        protection_failed = False

        if stop_loss is not None and protect_qty > 0:
            try:
                stop_request = self._make_request(
                    client_order_id=sl_cid,
                    symbol=symbol,
                    side=opposite,
                    quantity=protect_qty,
                    order_type="stop_loss",
                    price=normalized_sl,
                    reduce_only=True,
                    purpose="stop_loss",
                )
            except OrderRejectedError as exc:
                stop_order = self._rejected_order(
                    client_order_id=sl_cid,
                    symbol=symbol,
                    side=opposite,
                    order_type="stop_loss",
                    quantity=protect_qty,
                    price=normalized_sl,
                    purpose="stop_loss",
                    reason=str(exc),
                    reduce_only=True,
                )
                self._record_order(stop_order)
                errors.append(f"stop_loss rejected: {exc}")
                protection_failed = True
            else:
                stop_order = self._place_with_retries(stop_request)
                if stop_order.status == "rejected":
                    errors.append(
                        f"stop_loss rejected: {stop_order.reject_reason}"
                    )
                    protection_failed = True

        if take_profit is not None and protect_qty > 0:
            try:
                take_request = self._make_request(
                    client_order_id=tp_cid,
                    symbol=symbol,
                    side=opposite,
                    quantity=protect_qty,
                    order_type="take_profit",
                    price=normalized_tp,
                    reduce_only=True,
                    purpose="take_profit",
                )
            except OrderRejectedError as exc:
                take_order = self._rejected_order(
                    client_order_id=tp_cid,
                    symbol=symbol,
                    side=opposite,
                    order_type="take_profit",
                    quantity=protect_qty,
                    price=normalized_tp,
                    purpose="take_profit",
                    reason=str(exc),
                    reduce_only=True,
                )
                self._record_order(take_order)
                errors.append(f"take_profit rejected: {exc}")
                protection_failed = True
            else:
                take_order = self._place_with_retries(take_request)
                if take_order.status == "rejected":
                    errors.append(
                        f"take_profit rejected: {take_order.reject_reason}"
                    )
                    protection_failed = True

        if protection_failed:
            # Do not leave a position with only one side of the bracket when
            # protection failed; cancel whatever protective order did rest.
            for order, cid in ((stop_order, sl_cid), (take_order, tp_cid)):
                if order is not None and order.is_open:
                    try:
                        refreshed = self.cancel_order(cid)
                        if order is stop_order:
                            stop_order = refreshed
                        else:
                            take_order = refreshed
                    except ExecutionError as exc:
                        errors.append(str(exc))
        else:
            # If one protective order triggered immediately, cancel the sibling.
            if (
                stop_order is not None
                and stop_order.status == "filled"
                and take_order is not None
                and take_order.is_open
            ):
                try:
                    take_order = self.cancel_order(tp_cid)
                except ExecutionError as exc:
                    errors.append(str(exc))
            elif (
                take_order is not None
                and take_order.status == "filled"
                and stop_order is not None
                and stop_order.is_open
            ):
                try:
                    stop_order = self.cancel_order(sl_cid)
                except ExecutionError as exc:
                    errors.append(str(exc))

        self._sync_account()
        return self._bracket_result(
            intent_key,
            symbol,
            side,
            entry_order,
            stop_order,
            take_order,
            errors=errors,
            protection_failed=protection_failed,
        )

    def start(self) -> dict:
        """Startup reconciliation hook."""
        return self.reconcile()

    def reconcile(self) -> dict:
        """Reconcile broker balances, positions and open orders with local state."""
        balances = self._call_with_retries(
            self.adapter.get_balances, "get_balances"
        )
        raw_positions = self._call_with_retries(
            self.adapter.get_positions, "get_positions"
        )
        open_orders = self._call_with_retries(
            lambda: self.adapter.get_open_orders(), "get_open_orders"
        )

        broker_positions: dict[str, Position] = {}
        for symbol, pos in raw_positions.items():
            if isinstance(pos, Position):
                p = pos
            elif isinstance(pos, dict):
                p = Position.from_dict({**pos, "symbol": pos.get("symbol") or symbol})
            else:
                continue
            if abs(p.quantity) > _EPS:
                broker_positions[symbol] = p
        open_by_cid = {o.client_order_id: o for o in open_orders}

        local_balances = self.state.get("balances") or {}
        local_positions = self.state.get("positions") or {}
        had_snapshot = (
            bool(local_balances)
            or bool(local_positions)
            or self.state.get("last_reconcile") is not None
        )
        mark_to_market = bool(getattr(self.adapter, "balances_mark_to_market", False))
        discrepancies: list[dict] = []

        local_orders = self.state.setdefault("orders", {})
        adopted: list[str] = []
        updated: list[str] = []

        # Inspect known open local orders that are no longer open at the broker
        # first so mark-to-market venues can distinguish expected protective
        # fills (SL/TP triggering intraday) from unexplained position drift.
        closed_local_checks: list[tuple[str, Order, Order | None]] = []
        expected_protective_deltas: dict[str, float] = {}
        protective_filled_symbols: set[str] = set()
        for cid, data in list(local_orders.items()):
            local_order = Order.from_dict(data)
            if not local_order.is_open or cid in open_by_cid:
                continue
            broker_order = self._lookup_order_optional(cid)
            closed_local_checks.append((cid, local_order, broker_order))
            if mark_to_market and broker_order is not None:
                is_protective = (
                    local_order.purpose in ("stop_loss", "take_profit")
                    or local_order.order_type in ("stop_loss", "take_profit")
                )
                if is_protective and broker_order.status == "filled":
                    delta_qty = max(
                        0.0,
                        float(broker_order.filled_qty) - float(local_order.filled_qty),
                    )
                    if delta_qty > 1e-9:
                        signed = delta_qty if local_order.side == "buy" else -delta_qty
                        expected_protective_deltas[local_order.symbol] = (
                            expected_protective_deltas.get(local_order.symbol, 0.0)
                            + signed
                        )
                        protective_filled_symbols.add(local_order.symbol)

        unexplained_position_symbols: set[str] = set()
        if had_snapshot:
            for symbol in sorted(set(local_positions) | set(broker_positions)):
                local = local_positions.get(symbol) or {}
                local_qty = float(local.get("quantity", 0.0))
                local_avg = float(local.get("avg_price", 0.0))
                broker_pos = broker_positions.get(symbol)
                broker_qty = float(broker_pos.quantity) if broker_pos else 0.0
                broker_avg = float(broker_pos.avg_price) if broker_pos else 0.0
                expected_qty = (
                    local_qty + expected_protective_deltas.get(symbol, 0.0)
                    if mark_to_market
                    else local_qty
                )
                if abs(expected_qty - broker_qty) > 1e-9 or (
                    abs(broker_qty) > 1e-9 and abs(local_avg - broker_avg) > 1e-6
                ):
                    unexplained_position_symbols.add(symbol)
                    discrepancies.append(
                        {
                            "type": "position_mismatch",
                            "symbol": symbol,
                            "local_qty": local_qty,
                            "broker_qty": broker_qty,
                            "local_avg_price": local_avg,
                            "broker_avg_price": broker_avg,
                        }
                    )
            if not mark_to_market:
                for asset in sorted(set(local_balances) | set(balances)):
                    local_bal = local_balances.get(asset) or {}
                    broker_bal = balances.get(asset) or {}
                    for field in ("free", "locked", "total"):
                        lv = float(local_bal.get(field, 0.0))
                        bv = float(broker_bal.get(field, 0.0))
                        if abs(lv - bv) > 1e-6:
                            discrepancies.append(
                                {
                                    "type": "balance_mismatch",
                                    "asset": asset,
                                    "field": field,
                                    "local": lv,
                                    "broker": bv,
                                }
                            )

        try:
            broker_fills = list(self.adapter.get_fills() or [])
        except Exception:  # noqa: BLE001
            broker_fills = []
        recovered_cids: list[str] = []
        for fill in broker_fills:
            cid = (
                fill.get("client_order_id")
                if isinstance(fill, dict)
                else getattr(fill, "client_order_id", None)
            )
            if (
                cid
                and not str(cid).startswith("hl-")
                and cid not in open_by_cid
                and cid not in local_orders
                and cid not in recovered_cids
            ):
                recovered_cids.append(cid)
        for cid in recovered_cids:
            broker_order = self._lookup_order_optional(cid)
            if broker_order is not None:
                local_orders[cid] = broker_order.to_dict()
                adopted.append(cid)
                discrepancies.append(
                    {
                        "type": "recovered_order",
                        "client_order_id": cid,
                        "status": broker_order.status,
                        "filled_qty": broker_order.filled_qty,
                    }
                )
        for cid, order in open_by_cid.items():
            if cid not in local_orders:
                local_orders[cid] = order.to_dict()
                adopted.append(cid)
                discrepancies.append(
                    {
                        "type": "adopted_order",
                        "client_order_id": cid,
                        "status": order.status,
                    }
                )
            else:
                local_order = Order.from_dict(local_orders[cid])
                if (
                    local_order.status != order.status
                    or abs(local_order.filled_qty - order.filled_qty) > 1e-9
                ):
                    local_orders[cid] = order.to_dict()
                    updated.append(cid)
                    discrepancies.append(
                        {
                            "type": "order_mismatch",
                            "client_order_id": cid,
                            "local_status": local_order.status,
                            "broker_status": order.status,
                            "local_filled_qty": local_order.filled_qty,
                            "broker_filled_qty": order.filled_qty,
                        }
                    )

        for cid, local_order, broker_order in closed_local_checks:
            if broker_order is None:
                discrepancies.append(
                    {"type": "missing_order", "client_order_id": cid}
                )
                continue
            if (
                broker_order.status != local_order.status
                or abs(broker_order.filled_qty - local_order.filled_qty) > 1e-9
            ):
                local_orders[cid] = broker_order.to_dict()
                updated.append(cid)
                is_protective = (
                    local_order.purpose in ("stop_loss", "take_profit")
                    or local_order.order_type in ("stop_loss", "take_profit")
                )
                sym = local_order.symbol
                broker_flat = sym not in broker_positions
                expected_mtm_transition = (
                    mark_to_market
                    and is_protective
                    and sym not in unexplained_position_symbols
                    and (
                        broker_order.status == "filled"
                        or (
                            broker_order.status == "canceled"
                            and sym in protective_filled_symbols
                            and broker_flat
                        )
                    )
                )
                if not expected_mtm_transition:
                    discrepancies.append(
                        {
                            "type": "order_state_updated",
                            "client_order_id": cid,
                            "local_status": local_order.status,
                            "broker_status": broker_order.status,
                            "local_filled_qty": local_order.filled_qty,
                            "broker_filled_qty": broker_order.filled_qty,
                        }
                    )
            else:
                local_orders[cid] = broker_order.to_dict()

        coverage: dict[str, dict[str, float]] = {}
        for order in open_orders:
            entry = coverage.setdefault(
                order.symbol, {"stop_loss": 0.0, "take_profit": 0.0}
            )
            leg = (
                order.purpose
                if order.purpose in ("stop_loss", "take_profit")
                else order.order_type
            )
            if leg in entry:
                entry[leg] += float(order.remaining_qty)

        unprotected = []
        for symbol, pos in sorted(broker_positions.items()):
            qty = abs(float(pos.quantity))
            covered = float(coverage.get(symbol, {}).get("stop_loss", 0.0))
            if covered + 1e-9 < qty:
                unprotected.append(
                    {
                        "symbol": symbol,
                        "quantity": float(pos.quantity),
                        "stop_loss_qty": round(covered, 10),
                        "missing": "stop_loss",
                    }
                )

        report = {
            "ok": not discrepancies and not unprotected,
            "reconciled_at": utc_now(),
            "positions": {
                sym: pos.to_dict() for sym, pos in sorted(broker_positions.items())
            },
            "balances": balances,
            "open_orders": [o.to_dict() for o in open_orders],
            "adopted_orders": adopted,
            "updated_orders": updated,
            "discrepancies": discrepancies,
            "unprotected_positions": unprotected,
        }
        self.state["positions"] = report["positions"]
        self.state["balances"] = balances
        self.state["last_reconcile"] = report
        self._save()
        if not report["ok"]:
            parts = []
            if discrepancies:
                types = sorted(
                    {
                        str(d.get("type"))
                        for d in discrepancies
                        if isinstance(d, dict)
                    }
                )
                parts.append(
                    f"{len(discrepancies)} discrepancies ({', '.join(types)})"
                )
            if unprotected:
                parts.append(
                    f"{len(unprotected)} unprotected positions ("
                    + ", ".join(str(u.get("symbol")) for u in unprotected)
                    + ")"
                )
            detail = "; ".join(parts) or "reconciliation failed"
            record_auto_halt(
                self.state_dir,
                "reconciliation_mismatch",
                detail,
            )
            emit_alert(
                self.state_dir,
                {"ops": self.ops_config},
                "reconciliation_mismatch",
                f"reconciliation mismatch: {detail}",
                severity="critical",
                details={
                    "discrepancies": discrepancies[:10],
                    "unprotected_positions": unprotected[:10],
                },
            )
        return report
