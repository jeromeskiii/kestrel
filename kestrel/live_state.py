from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timedelta

from .account import record_account_events
from .backtest import (
    Trade,
    VOL_LOOKBACK_BARS,
    _annualized_vols,
    periods_per_year,
    sma,
)
from .config import (
    DEFAULT_COSTS,
    DEFAULT_PARAMS,
    state_paths,
    utc_now,
)
from .cost_engine import edge_for_gap, entry_passes_cost_gate
from .data import (
    _parse_ts as parse_timestamp,
    filter_closed_bars,
    interval_seconds,
    normalize_utc,
    utc_now_dt,
)
from .execution import build_instruments, make_client_order_id
from .ledger import append_trades
from .monitor import emit_alert
from .risk import (
    RiskError,
    advance_protection_bars,
    check_order_allowed,
    evaluate_risk,
    record_auto_halt,
    record_exit,
    risk_status,
    resolve_risk_config,
)
from .security import validate_key_safety
from .venue import (
    funding_bps_per_day,
    validate_market_config,
)

LIVE_STATE_VERSION = 1


class LiveStateError(Exception):
    """Raised when persisted live state is corrupt or unusable."""


def _fmt_ts(ts: datetime) -> str:
    return normalize_utc(ts).strftime("%Y-%m-%d %H:%M:%S")


def _default_live_state(cfg: dict) -> dict:
    capital = float(cfg.get("initial_capital", 10000.0))
    return {
        "version": LIVE_STATE_VERSION,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "initial_capital": capital,
        "strategy_version": int(cfg.get("version", 1)),
        "params": dict(cfg.get("params") or {}),
        "last_processed_bar_ts": None,
        "last_processed_bar_close_ts": None,
        "bars_processed": 0,
        "closed_trades": 0,
        "position": None,
        "entry_price": None,
        "open_orders": [],
        "closed_orders": [],
        "cash": capital,
        "equity": capital,
        "mark_price": None,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "fees_paid": 0.0,
        "funding_paid": 0.0,
        "last_action": None,
        "last_decision": None,
        "last_risk_error": None,
        "last_step_at": None,
    }


def load_live_state(state_dir) -> dict | None:
    p = state_paths(state_dir)["live_state"]
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError) as exc:
        raise LiveStateError(f"invalid live state {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise LiveStateError(f"invalid live state {p}: expected object")
    data.setdefault("position", None)
    data.setdefault(
        "entry_price",
        (
            data["position"].get("entry_price")
            if isinstance(data.get("position"), dict)
            else None
        ),
    )
    data.setdefault("open_orders", [])
    data.setdefault("closed_orders", [])
    data.setdefault("cash", float(data.get("initial_capital", 0.0)))
    data.setdefault("equity", float(data.get("cash", 0.0)))
    data.setdefault("realized_pnl", 0.0)
    data.setdefault("unrealized_pnl", 0.0)
    data.setdefault("fees_paid", 0.0)
    data.setdefault("funding_paid", 0.0)
    data.setdefault("bars_processed", 0)
    data.setdefault("closed_trades", 0)
    data.setdefault("last_action", None)
    data.setdefault("last_decision", None)
    data.setdefault("last_risk_error", None)
    data.setdefault("last_processed_bar_ts", None)
    data.setdefault("last_processed_bar_close_ts", None)
    data.setdefault("mark_price", None)
    return data


def save_live_state(state_dir, state: dict) -> None:
    p = state_paths(state_dir)["live_state"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def live_state_summary(state_dir) -> dict | None:
    state = load_live_state(state_dir)
    if state is None:
        return None
    position = state.get("position")
    return {
        "last_processed_bar_ts": state.get("last_processed_bar_ts"),
        "last_processed_bar_close_ts": state.get("last_processed_bar_close_ts"),
        "bars_processed": state.get("bars_processed", 0),
        "closed_trades": state.get("closed_trades", 0),
        "position": position,
        "entry_price": (
            float(position["entry_price"]) if position is not None else None
        ),
        "open_orders": state.get("open_orders", []),
        "cash": state.get("cash"),
        "equity": state.get("equity"),
        "mark_price": state.get("mark_price"),
        "realized_pnl": state.get("realized_pnl"),
        "unrealized_pnl": state.get("unrealized_pnl"),
        "fees_paid": state.get("fees_paid"),
        "last_action": state.get("last_action"),
        "last_decision": state.get("last_decision"),
    }


class LivePositionStateMachine:
    """Persistent one-decision-per-closed-bar paper position state machine.

    State is stored in state/live_state.json and survives restarts: current
    position, entry price, resting stop-loss/take-profit orders, cash, equity.
    Each closed bar is processed at most once (keyed by bar open timestamp), so
    repeated serve cycles before the next daily close are no-ops.
    """

    def __init__(self, state_dir, cfg: dict, engine=None):
        self.state_dir = state_dir
        self.cfg = cfg
        self.data_cfg = cfg.get("data", {}) or {}
        exec_cfg = cfg.get("execution", {}) or {}
        validate_market_config(cfg)
        validate_key_safety(cfg)
        self.interval = str(self.data_cfg.get("interval", "1d"))
        self.symbol = str(
            self.data_cfg.get("symbol")
            or exec_cfg.get("symbol")
            or "BTCUSDT"
        )
        self.broker_kind = str(exec_cfg.get("broker", "paper")).strip().lower()
        self.live_engine = engine if self.broker_kind != "paper" else None
        if self.broker_kind != "paper" and self.live_engine is None:
            from .execution import build_engine

            self.live_engine = build_engine(state_dir, cfg)
        self.state = load_live_state(state_dir) or _default_live_state(cfg)
        try:
            self.spec = build_instruments(cfg).get(self.symbol)
        except Exception:  # noqa: BLE001 - constraints optional for direct callers
            self.spec = None

    def _save(self) -> None:
        save_live_state(self.state_dir, self.state)

    def _round_units(self, units: float) -> float:
        if self.spec is not None:
            return float(self.spec.round_quantity(float(units)))
        return round(float(units), 8)

    def _round_price(self, price: float) -> float:
        if self.spec is not None:
            return float(self.spec.round_price(float(price), "nearest"))
        return round(float(price), 6)

    @property
    def _is_broker_mode(self) -> bool:
        return self.live_engine is not None

    def _order_to_state_dict(self, order) -> dict:
        data = order.to_dict()
        data.setdefault("bar_ts", self.state.get("position", {}).get("bar_ts") if isinstance(self.state.get("position"), dict) else None)
        return data

    def _sync_open_orders_from_broker(self, open_orders) -> None:
        mapped = [self._order_to_state_dict(o) for o in open_orders or []]
        # keep only open protective/working orders
        self.state["open_orders"] = [o for o in mapped if o.get("status") in ("open", "partially_filled")]

    def _cancel_broker_orders(self, open_orders=None) -> None:
        if not self._is_broker_mode:
            return
        if open_orders is None:
            try:
                open_orders = self.live_engine.adapter.get_open_orders(self.symbol)
            except Exception:  # noqa: BLE001
                open_orders = []
        for order in list(open_orders or []):
            if order.symbol != self.symbol or not order.is_open:
                continue
            try:
                self.live_engine.cancel_order(order.client_order_id)
            except Exception:  # noqa: BLE001
                pass
        self.state["open_orders"] = []

    def _record_risk_exit(self, trade) -> None:
        """Persist post-exit cooldown/loss-streak state for the traded symbol."""
        if trade is None:
            return
        risk_cfg = resolve_risk_config(self.cfg)
        if risk_cfg["cooldown_bars"] <= 0 and risk_cfg["max_consecutive_losses"] <= 0:
            return
        record_exit(
            self.state_dir,
            self.symbol,
            reason=str(trade.exit_reason),
            pnl=float(trade.pnl),
            cfg=self.cfg,
        )

    def _record_broker_close(
        self,
        *,
        entry_price: float,
        units: float,
        side: str,
        entry_time: str,
        exit_price: float,
        exit_time: str,
        reason: str,
        exit_fee: float = 0.0,
    ):
        side_int = 1 if side == "long" else -1
        gross = (float(exit_price) - float(entry_price)) * float(units) * side_int
        pos = self.state.get("position") or {}
        entry_fee = float(pos.get("entry_fee", 0.0) or 0.0)
        funding_cost = float(pos.get("funding_cost", 0.0) or 0.0)
        total_fees = entry_fee + float(exit_fee)
        net = gross - total_fees - funding_cost
        trade = Trade(
            entry_idx=int(pos.get("entry_idx", 0) or 0),
            exit_idx=int(pos.get("exit_idx", 0) or 0),
            entry_time=str(entry_time),
            exit_time=str(exit_time),
            side=str(side),
            entry_price=round(float(entry_price), 6),
            exit_price=round(float(exit_price), 6),
            units=round(float(units), 6),
            gross_pnl=round(gross, 4),
            fees=round(total_fees, 4),
            pnl=round(net, 4),
            exit_reason=reason,
            funding=round(funding_cost, 4),
        )
        append_trades(self.state_dir, [trade])
        self.state["closed_trades"] = int(self.state.get("closed_trades", 0)) + 1
        self.state["realized_pnl"] = round(
            float(self.state.get("realized_pnl", 0.0)) + net, 8
        )
        self.state["fees_paid"] = round(
            float(self.state.get("fees_paid", 0.0)) + float(exit_fee), 8
        )
        self.state["position"] = None
        self.state["entry_price"] = None
        self._record_risk_exit(trade)
        return trade

    def _finalize_broker_close_if_flat(self, bar=None) -> tuple[list[str], Trade | None]:
        """Detect a protective/external close from broker fills and journal it."""
        actions: list[str] = []
        pos = self.state.get("position")
        if not isinstance(pos, dict):
            return actions, None
        exit_px = None
        exit_time = None
        reason = "broker_close"
        exit_fee = 0.0
        try:
            fills = list(self.live_engine.adapter.get_fills() or [])
        except Exception:  # noqa: BLE001
            fills = []
        tracked_cids = {
            str(o.get("client_order_id"))
            for o in (self.state.get("open_orders") or [])
            if isinstance(o, dict) and o.get("client_order_id")
        }
        entry_ref = pos.get("entry_filled_at") or pos.get("entry_time") or ""
        try:
            entry_dt = normalize_utc(parse_timestamp(str(entry_ref)))
        except Exception:  # noqa: BLE001
            entry_dt = None
        tracked_candidates = []
        fallback_candidates = []
        for fill in fills:
            fdict = fill.to_dict() if hasattr(fill, "to_dict") else dict(fill)
            if str(fdict.get("symbol") or "") != self.symbol:
                continue
            try:
                fdt = normalize_utc(parse_timestamp(str(fdict.get("ts", ""))))
            except Exception:  # noqa: BLE001
                fdt = None
            cid = str(fdict.get("client_order_id") or "")
            if cid and cid in tracked_cids:
                tracked_candidates.append((fdt or entry_dt, fdict))
                continue
            if entry_dt is not None and fdt is not None and fdt < entry_dt:
                continue
            if bool(fdict.get("reduce_only")) or str(fdict.get("purpose")) in (
                "stop_loss",
                "take_profit",
                "exit",
            ):
                fallback_candidates.append((fdt or entry_dt, fdict))
        candidates = tracked_candidates or fallback_candidates
        if candidates:
            candidates.sort(key=lambda item: item[0] or datetime.min)
            _, last = candidates[-1]
            group_cid = str(last.get("client_order_id") or "")
            group_oid = str(last.get("order_id") or "")
            group = [
                f
                for _, f in candidates
                if (group_cid and str(f.get("client_order_id") or "") == group_cid)
                or (group_oid and str(f.get("order_id") or "") == group_oid)
            ] or [last]
            total_qty = sum(float(f.get("quantity") or 0.0) for f in group)
            if total_qty > 0:
                exit_px = (
                    sum(
                        float(f.get("quantity") or 0.0) * float(f.get("price") or 0.0)
                        for f in group
                    )
                    / total_qty
                )
            else:
                exit_px = float(last.get("price") or 0.0) or None
            exit_time = str(last.get("ts"))
            purpose = str(last.get("purpose") or "")
            if purpose in ("stop_loss", "take_profit"):
                reason = purpose
            else:
                reason = "broker_close"
            exit_fee = sum(float(f.get("fee") or 0.0) for f in group)
        if exit_px is None:
            if bar is not None:
                exit_px = float(bar.close)
                exit_time = _fmt_ts(bar.ts)
            else:
                exit_px = float(self.state.get("mark_price") or pos.get("entry_price") or 0.0)
                exit_time = utc_now()
        trade = self._record_broker_close(
            entry_price=float(pos.get("entry_price", 0.0)),
            units=float(pos.get("units", 0.0)),
            side=str(pos.get("side")),
            entry_time=str(pos.get("entry_time", "")),
            exit_price=exit_px,
            exit_time=exit_time or utc_now(),
            reason=reason,
            exit_fee=exit_fee,
        )
        self.state["entry_price"] = None
        actions.append(reason)
        return actions, trade

    def _broker_sync(self, bar=None) -> tuple[list[str], list[Trade]]:
        """Align live state with broker truth (position, balances, open orders)."""
        actions: list[str] = []
        closed_trades: list[Trade] = []
        if not self._is_broker_mode:
            return actions, closed_trades
        adapter = self.live_engine.adapter
        quote = str(
            (self.cfg.get("execution", {}) or {}).get("quote_currency", "USDC")
        ).upper()
        try:
            balances = adapter.get_balances() or {}
        except Exception:  # noqa: BLE001
            balances = {}
        bal = balances.get(quote) or balances.get("USDT") or {}
        if bal:
            free = float(bal.get("free", 0.0) or 0.0)
            total = float(bal.get("total", free) or free)
            self.state["cash"] = round(free, 8)
            self.state["equity"] = round(total, 8)
        try:
            positions = adapter.get_positions() or {}
        except Exception:  # noqa: BLE001
            positions = {}
        pos = positions.get(self.symbol)
        try:
            open_orders = adapter.get_open_orders(self.symbol) or []
        except Exception:  # noqa: BLE001
            open_orders = []
        if pos is not None and abs(float(pos.quantity)) > 1e-12:
            side = "long" if float(pos.quantity) > 0 else "short"
            units = abs(float(pos.quantity))
            entry_px = float(pos.avg_price or 0.0)
            existing = self.state.get("position")
            if not isinstance(existing, dict) or existing.get("side") != side:
                # rebuild local position metadata from broker truth
                entry_time = (
                    _fmt_ts(bar.ts) if bar is not None else utc_now()
                )
                existing = {
                    "side": side,
                    "units": units,
                    "entry_price": entry_px,
                    "entry_time": entry_time,
                    "entry_filled_at": utc_now(),
                    "entry_idx": 0,
                    "entry_fee": 0.0,
                    "stop_loss": None,
                    "take_profit": None,
                    "funding_cost": 0.0,
                    "bar_ts": entry_time,
                }
                self.state["position"] = existing
            else:
                existing["units"] = units
                if entry_px > 0:
                    existing["entry_price"] = entry_px
            stops = [
                o for o in open_orders
                if o.symbol == self.symbol and o.is_open and (
                    o.purpose == "stop_loss" or o.order_type == "stop_loss"
                )
            ]
            takes = [
                o for o in open_orders
                if o.symbol == self.symbol and o.is_open and (
                    o.purpose == "take_profit" or o.order_type == "take_profit"
                )
            ]
            existing["stop_loss"] = float(stops[0].price) if stops and stops[0].price else existing.get("stop_loss")
            existing["take_profit"] = float(takes[0].price) if takes and takes[0].price else existing.get("take_profit")
            self.state["entry_price"] = float(existing.get("entry_price") or 0.0)
            self._sync_open_orders_from_broker([
                o for o in open_orders if o.symbol == self.symbol and o.is_open
            ])
        else:
            if isinstance(self.state.get("position"), dict):
                close_actions, closed_trade = self._finalize_broker_close_if_flat(bar=bar)
                actions.extend(close_actions)
                if closed_trade is not None:
                    closed_trades.append(closed_trade)
            if open_orders:
                self._cancel_broker_orders(open_orders)
            self.state["position"] = None
            self.state["entry_price"] = None
            self.state["open_orders"] = []
        if bar is not None:
            mark = float(bar.close)
            self.state["mark_price"] = mark
            pos_now = self.state.get("position")
            if isinstance(pos_now, dict):
                side_int = 1 if pos_now.get("side") == "long" else -1
                unreal = (
                    (mark - float(pos_now.get("entry_price", mark)))
                    * float(pos_now.get("units", 0.0))
                    * side_int
                )
                self.state["unrealized_pnl"] = round(unreal, 8)
            else:
                self.state["unrealized_pnl"] = 0.0
        return actions, closed_trades

    def _broker_open_position(self, desired, bar, bar_idx, vols, params, costs):
        side = "long" if desired == 1 else "short"
        live_price = None
        try:
            live_price = self.live_engine.adapter.get_market_price(self.symbol)
        except Exception:  # noqa: BLE001
            live_price = None
        raw_price = (
            float(live_price)
            if live_price is not None and float(live_price) > 0
            else float(bar.close)
        )
        fee_rate = float(costs.get("fee_bps", 0.0)) / 10000.0
        slip_rate = float(costs.get("slippage_bps", 0.0)) / 10000.0
        entry_est = raw_price * (1.0 + slip_rate) if desired == 1 else raw_price * (1.0 - slip_rate)
        entry_est = round(entry_est, 8)
        if entry_est <= 0:
            return "skip_size"
        size_pct = float(params.get("position_size_pct", 0.0))
        vol_target = float(params.get("vol_target_pct", 0.0))
        if (
            vol_target > 0.0
            and vols is not None
            and bar_idx < len(vols)
            and vols[bar_idx] is not None
            and float(vols[bar_idx]) > 0.0
        ):
            size_pct = min(size_pct, vol_target / float(vols[bar_idx]))
        equity = float(self.state.get("equity") or self.state.get("cash") or 0.0)
        if equity <= 0:
            return "skip_size"
        notional = (equity * size_pct) / (1.0 + fee_rate)
        risk_cfg = resolve_risk_config(self.cfg)
        max_notional = float(risk_cfg.get("max_position_notional", 0.0) or 0.0)
        if max_notional > 0:
            notional = min(notional, max_notional)
        if notional <= 0:
            return "skip_size"
        units = self._round_units(notional / entry_est)
        if units <= 0:
            return "skip_size"
        if self.spec is not None and units * entry_est < float(self.spec.min_notional):
            return "skip_min_notional"
        # Pre-flight risk check without incrementing daily order count;
        # ExecutionEngine performs the authoritative check with count_order=True.
        try:
            check_order_allowed(
                self.state_dir,
                self.cfg,
                symbol=self.symbol,
                side="buy" if desired == 1 else "sell",
                quantity=units,
                price=entry_est,
                reduce_only=False,
                current_position_qty=0.0,
                count_order=False,
            )
        except RiskError as exc:
            self.state["last_risk_error"] = str(exc)
            return "risk_blocked"
        stop_pct = float(params.get("stop_loss_pct", 0.0))
        take_pct = float(params.get("take_profit_pct", 0.0))
        stop_price = None
        take_price = None
        if stop_pct > 0:
            raw_stop = (
                entry_est * (1.0 - stop_pct)
                if desired == 1
                else entry_est * (1.0 + stop_pct)
            )
            if raw_stop > 0:
                stop_price = self._round_price(raw_stop)
        if take_pct > 0:
            raw_take = (
                entry_est * (1.0 + take_pct)
                if desired == 1
                else entry_est * (1.0 - take_pct)
            )
            if raw_take > 0:
                take_price = self._round_price(raw_take)
        entry_time = _fmt_ts(bar.ts)
        intent_key = f"live:{self.symbol}:{entry_time}:{side}"
        try:
            result = self.live_engine.place_bracket(
                symbol=self.symbol,
                side="buy" if desired == 1 else "sell",
                quantity=units,
                entry_type="market",
                stop_loss=stop_price,
                take_profit=take_price,
                intent_key=intent_key,
                reference_price=raw_price,
            )
        except RiskError as exc:
            self.state["last_risk_error"] = str(exc)
            return "risk_blocked"
        entry = result.get("entry") or {}
        filled = float(entry.get("filled_qty") or 0.0)
        if str(result.get("status")) == "rejected" or filled <= 1e-12:
            return (
                "open_rejected"
                if str(result.get("status")) == "rejected"
                else "skip_no_fill"
            )
        entry_px = float(entry.get("avg_fill_price") or entry_est)
        actual_units = self._round_units(filled)
        if actual_units <= 0:
            actual_units = filled
        entry_fee = actual_units * entry_px * fee_rate
        self.state["position"] = {
            "side": side,
            "units": actual_units,
            "entry_price": entry_px,
            "entry_time": entry_time,
            "entry_filled_at": utc_now(),
            "entry_idx": int(bar_idx),
            "entry_fee": round(entry_fee, 8),
            "stop_loss": stop_price,
            "take_profit": take_price,
            "funding_cost": 0.0,
            "bar_ts": entry_time,
        }
        self.state["entry_price"] = entry_px
        self.state["fees_paid"] = round(
            float(self.state.get("fees_paid", 0.0)) + entry_fee, 8
        )
        open_orders = []
        for key in ("stop_loss", "take_profit"):
            leg = result.get(key)
            if isinstance(leg, dict) and leg.get("status") in ("open", "partially_filled"):
                open_orders.append(dict(leg))
        self.state["open_orders"] = open_orders
        if str(result.get("protection_status")) == "failed":
            detail = "; ".join(result.get("errors") or []) or "protective orders failed"
            self.state["last_risk_error"] = detail
            record_auto_halt(self.state_dir, "unprotected_position", detail)
            emit_alert(
                self.state_dir,
                self.cfg,
                "unprotected_position",
                f"opened {self.symbol} {side} without full bracket protection: {detail}",
                severity="critical",
                details={"symbol": self.symbol, "side": side, "errors": result.get("errors") or []},
            )
            return f"open_{side}_unprotected"
        self.state["last_risk_error"] = None
        return f"open_{side}"

    def _broker_close_position(self, bar, reason: str):
        pos = self.state.get("position")
        if not isinstance(pos, dict):
            return None, "flat"
        side = str(pos.get("side"))
        units = float(pos.get("units", 0.0))
        if units <= 0:
            self.state["position"] = None
            return None, "flat"
        # Cancel resting protective orders first so both cannot fire on close.
        self._cancel_broker_orders()
        exit_bar_ts = _fmt_ts(bar.ts)
        intent_key = f"live:{self.symbol}:{pos.get('entry_time')}:{side}:exit:{exit_bar_ts}"
        order = self.live_engine.submit_order(
            self.symbol,
            "sell" if side == "long" else "buy",
            units,
            order_type="market",
            intent_key=intent_key,
            purpose="exit",
            reduce_only=True,
        )
        if str(order.status) == "rejected":
            self.state["open_orders"] = []
            return None, "close_rejected"
        filled = float(order.filled_qty or 0.0)
        if filled <= 1e-12:
            return None, "close_no_fill"
        exit_px = float(order.avg_fill_price or bar.close)
        exit_time = exit_bar_ts
        exit_fee = filled * exit_px * float((self.cfg.get("costs", {}) or {}).get("fee_bps", 0.0)) / 10000.0
        trade = self._record_broker_close(
            entry_price=float(pos.get("entry_price", 0.0)),
            units=filled,
            side=side,
            entry_time=str(pos.get("entry_time", "")),
            exit_price=exit_px,
            exit_time=exit_time,
            reason=reason,
            exit_fee=exit_fee,
        )
        return trade, "close"

    def _blocks_entry_on_cost(self, trend: int, gap: float, costs: dict) -> bool:
        """Cost gate for opening or flipping; a held same-side trend is never gated."""
        pos = self.state.get("position")
        current_side = 0 if pos is None else (1 if pos["side"] == "long" else -1)
        if trend == current_side:
            return False
        return not entry_passes_cost_gate(
            edge_for_gap(costs, gap), costs, funding_bps_per_day(self.cfg)
        )

    def _process_bar_broker(
        self, bar, i: int, fast, slow, vols, params: dict, costs: dict
    ):
        actions: list[str] = []
        trade = None
        f = fast[i] if i < len(fast) else None
        s = slow[i] if i < len(slow) else None
        desired = None
        if f is not None and s is not None:
            gap = abs(f - s) / s if s else 0.0
            trend = 1 if f > s else -1
            if trend == -1 and not bool(params.get("allow_short", True)):
                desired = 0
            elif gap < float(params.get("min_momentum_pct", 0.0)):
                desired = 0
            elif self._blocks_entry_on_cost(trend, gap, costs):
                desired = 0
            else:
                desired = trend
        if desired is not None:
            pos = self.state.get("position")
            current_side = (
                0
                if pos is None
                else (1 if pos.get("side") == "long" else -1)
            )
            if desired != current_side:
                if current_side != 0:
                    closed_trade, close_action = self._broker_close_position(
                        bar, "signal"
                    )
                    if closed_trade is not None:
                        trade = closed_trade
                    actions.append(close_action)
                if desired != 0 and self.state.get("position") is None:
                    open_action = self._broker_open_position(
                        desired, bar, i, vols, params, costs
                    )
                    actions.append(open_action)
        mark = float(bar.close)
        self.state["mark_price"] = mark
        pos = self.state.get("position")
        if isinstance(pos, dict):
            side_int = 1 if pos.get("side") == "long" else -1
            unrealized = (
                (mark - float(pos.get("entry_price", mark)))
                * float(pos.get("units", 0.0))
                * side_int
            )
        else:
            unrealized = 0.0
        self.state["unrealized_pnl"] = round(unrealized, 6)
        # Prefer broker-reported account value when available.
        try:
            adapter = self.live_engine.adapter
            quote = str(
                (self.cfg.get("execution", {}) or {}).get("quote_currency", "USDC")
            ).upper()
            balances = adapter.get_balances() or {}
            bal = balances.get(quote) or balances.get("USDT") or {}
            total = float(bal.get("total", 0.0) or 0.0)
            free = float(bal.get("free", total) or total)
            if bal:
                self.state["cash"] = round(free, 8)
                self.state["equity"] = round(total, 8)
            else:
                self.state["equity"] = round(
                    float(self.state.get("equity", 0.0)) + unrealized, 6
                )
        except Exception:  # noqa: BLE001
            self.state["equity"] = round(
                float(self.state.get("equity", 100.0)) + unrealized, 6
            )
        self.state["last_processed_bar_ts"] = _fmt_ts(bar.ts)
        self.state["last_processed_bar_close_ts"] = _fmt_ts(
            bar.ts + timedelta(seconds=interval_seconds(self.interval))
        )
        self.state["bars_processed"] = int(self.state.get("bars_processed", 0)) + 1
        self.state["last_action"] = actions[-1] if actions else "hold"
        self.state["last_decision"] = {
            "bar_ts": _fmt_ts(bar.ts),
            "fast": None if f is None else round(float(f), 6),
            "slow": None if s is None else round(float(s), 6),
            "desired": desired,
            "action": self.state["last_action"],
        }
        return trade, actions, [], 0.0

    def _close_open_orders(self, *, filled_order=None, fill_price=None, reason=None) -> None:
        open_orders = self.state.get("open_orders") or []
        if not open_orders:
            self.state["open_orders"] = []
            return
        closed = self.state.setdefault("closed_orders", [])
        filled_cid = (
            filled_order.get("client_order_id") if filled_order is not None else None
        )
        now = utc_now()
        for order in open_orders:
            if order.get("status") != "open":
                continue
            updated = dict(order)
            if filled_cid is not None and updated.get("client_order_id") == filled_cid:
                updated["status"] = "filled"
                updated["filled_qty"] = updated.get("quantity", 0.0)
                updated["avg_fill_price"] = (
                    round(float(fill_price), 8) if fill_price is not None else None
                )
                updated["close_reason"] = reason
            else:
                updated["status"] = "canceled"
                updated["reject_reason"] = reason or "position closed"
            updated["updated_at"] = now
            closed.append(updated)
        self.state["open_orders"] = []
        if len(closed) > 100:
            self.state["closed_orders"] = closed[-100:]

    def _close_position(
        self,
        raw_price: float,
        bar,
        exit_idx: int,
        reason: str,
        filled_order,
        fee_rate: float,
        slip_rate: float,
    ) -> Trade:
        pos = self.state["position"]
        side_int = 1 if pos["side"] == "long" else -1
        units = float(pos["units"])
        entry_price = float(pos["entry_price"])
        if side_int == 1:
            exit_px = float(raw_price) * (1.0 - slip_rate)
        else:
            exit_px = float(raw_price) * (1.0 + slip_rate)
        gross = (exit_px - entry_price) * units * side_int
        exit_fee = units * exit_px * fee_rate
        total_fees = float(pos.get("entry_fee", 0.0)) + exit_fee
        funding_cost = float(pos.get("funding_cost", 0.0))
        self.state["cash"] = round(float(self.state["cash"]) + gross - exit_fee, 8)
        self.state["fees_paid"] = round(
            float(self.state.get("fees_paid", 0.0)) + exit_fee, 8
        )
        net = gross - total_fees - funding_cost
        self.state["realized_pnl"] = round(
            float(self.state.get("realized_pnl", 0.0)) + net, 8
        )
        entry_time_str = str(pos["entry_time"])
        exit_time = _fmt_ts(bar.ts)
        trade = Trade(
            entry_idx=int(pos.get("entry_idx", 0)),
            exit_idx=int(exit_idx),
            entry_time=entry_time_str,
            exit_time=exit_time,
            side=str(pos["side"]),
            entry_price=round(entry_price, 6),
            exit_price=round(exit_px, 6),
            units=round(units, 6),
            gross_pnl=round(gross, 4),
            fees=round(total_fees, 4),
            pnl=round(net, 4),
            exit_reason=reason,
            funding=round(funding_cost, 4),
        )
        fill = {
            "fill_id": (
                f"live-fill-{self.symbol}-{pos['side']}-"
                f"{entry_time_str}-exit-{reason}-{exit_time}"
            ),
            "ts": exit_time,
            "order_id": f"live-exit-{entry_time_str}-{reason}",
            "client_order_id": make_client_order_id(
                f"live:{self.symbol}:{entry_time_str}:{pos['side']}", "exit"
            ),
            "symbol": self.symbol,
            "side": "sell" if side_int == 1 else "buy",
            "quantity": round(units, 8),
            "price": round(exit_px, 8),
            "fee": round(exit_fee, 8),
            "purpose": reason,
            "reduce_only": True,
            "source": "live_state",
        }
        self._close_open_orders(
            filled_order=filled_order, fill_price=exit_px, reason=reason
        )
        self.state["position"] = None
        self.state["entry_price"] = None
        self._record_risk_exit(trade)
        return trade, fill

    def _open_position(
        self,
        desired: int,
        bar,
        bar_idx: int,
        vols,
        params: dict,
        fee_rate: float,
        slip_rate: float,
    ) -> str:
        side = "long" if desired == 1 else "short"
        raw_price = float(bar.close)
        if desired == 1:
            entry_px = raw_price * (1.0 + slip_rate)
        else:
            entry_px = raw_price * (1.0 - slip_rate)
        entry_px = round(entry_px, 8)
        if entry_px <= 0:
            return "skip_size", None
        size_pct = float(params.get("position_size_pct", 0.0))
        vol_target = float(params.get("vol_target_pct", 0.0))
        if (
            vol_target > 0.0
            and vols is not None
            and bar_idx < len(vols)
            and vols[bar_idx] is not None
            and float(vols[bar_idx]) > 0.0
        ):
            size_pct = min(size_pct, vol_target / float(vols[bar_idx]))
        cash = float(self.state["cash"])
        # Reserve entry fees so position_size_pct=1.0 cannot spend more than cash.
        notional = (cash * size_pct) / (1.0 + fee_rate)
        risk_cfg = resolve_risk_config(self.cfg)
        max_notional = float(risk_cfg.get("max_position_notional", 0.0) or 0.0)
        if max_notional > 0:
            notional = min(notional, max_notional)
        if notional <= 0:
            return "skip_size", None
        units = self._round_units(notional / entry_px)
        if units <= 0:
            return "skip_size", None
        if self.spec is not None and units * entry_px < float(self.spec.min_notional):
            return "skip_min_notional", None
        try:
            check_order_allowed(
                self.state_dir,
                self.cfg,
                symbol=self.symbol,
                side="buy" if desired == 1 else "sell",
                quantity=units,
                price=entry_px,
                reduce_only=False,
                current_position_qty=0.0,
                now=bar.ts,
                count_order=True,
            )
        except RiskError as exc:
            self.state["last_risk_error"] = str(exc)
            return "risk_blocked", None
        entry_fee = units * entry_px * fee_rate
        self.state["cash"] = round(cash - entry_fee, 8)
        self.state["fees_paid"] = round(
            float(self.state.get("fees_paid", 0.0)) + entry_fee, 8
        )

        stop_pct = float(params.get("stop_loss_pct", 0.0))
        take_pct = float(params.get("take_profit_pct", 0.0))
        stop_price = None
        take_price = None
        if stop_pct > 0:
            raw_stop = (
                entry_px * (1.0 - stop_pct)
                if desired == 1
                else entry_px * (1.0 + stop_pct)
            )
            if raw_stop > 0:
                stop_price = self._round_price(raw_stop)
        if take_pct > 0:
            raw_take = (
                entry_px * (1.0 + take_pct)
                if desired == 1
                else entry_px * (1.0 - take_pct)
            )
            if raw_take > 0:
                take_price = self._round_price(raw_take)

        entry_time = _fmt_ts(bar.ts)
        self.state["position"] = {
            "side": side,
            "units": units,
            "entry_price": entry_px,
            "entry_time": entry_time,
            "entry_idx": int(bar_idx),
            "entry_fee": round(entry_fee, 8),
            "stop_loss": stop_price,
            "take_profit": take_price,
            "funding_cost": 0.0,
            "bar_ts": entry_time,
        }
        self.state["entry_price"] = entry_px
        order_side = "sell" if desired == 1 else "buy"
        intent_key = f"live:{self.symbol}:{entry_time}:{side}"
        open_orders = []
        for purpose, price in (
            ("stop_loss", stop_price),
            ("take_profit", take_price),
        ):
            if price is None:
                continue
            cid = make_client_order_id(intent_key, purpose)
            open_orders.append(
                {
                    "client_order_id": cid,
                    "order_id": f"live-{cid}",
                    "symbol": self.symbol,
                    "side": order_side,
                    "order_type": purpose,
                    "quantity": units,
                    "price": price,
                    "filled_qty": 0.0,
                    "avg_fill_price": None,
                    "status": "open",
                    "reduce_only": True,
                    "purpose": purpose,
                    "created_at": utc_now(),
                    "bar_ts": entry_time,
                }
            )
        self.state["open_orders"] = open_orders
        self.state["last_risk_error"] = None
        entry_fill = {
            "fill_id": f"live-fill-{self.symbol}-{side}-{entry_time}-entry",
            "ts": entry_time,
            "order_id": f"live-entry-{entry_time}",
            "client_order_id": make_client_order_id(intent_key, "entry"),
            "symbol": self.symbol,
            "side": "buy" if desired == 1 else "sell",
            "quantity": round(units, 8),
            "price": round(entry_px, 8),
            "fee": round(entry_fee, 8),
            "purpose": "entry",
            "reduce_only": False,
            "source": "live_state",
        }
        return f"open_{side}", entry_fill

    def _process_bar(
        self,
        closed,
        i: int,
        fast,
        slow,
        vols,
        params: dict,
        costs: dict,
    ):
        bar = closed[i]
        if self._is_broker_mode:
            return self._process_bar_broker(bar, i, fast, slow, vols, params, costs)
        fee_rate = float(costs.get("fee_bps", 0.0)) / 10000.0
        slip_rate = float(costs.get("slippage_bps", 0.0)) / 10000.0
        trade = None
        actions: list[str] = []
        fills: list[dict] = []
        bar_funding_cost = 0.0

        pos = self.state.get("position")
        # 0) Funding accrual for a position held into this bar.
        if pos is not None:
            prev_ts = self.state.get("last_processed_bar_ts")
            elapsed_days = 0.0
            if prev_ts:
                try:
                    prev_dt = parse_timestamp(str(prev_ts))
                    elapsed_days = (bar.ts - prev_dt).total_seconds() / 86400.0
                except Exception:  # noqa: BLE001
                    elapsed_days = 0.0
            rate = funding_bps_per_day(self.cfg) / 10000.0
            if elapsed_days > 0 and rate != 0.0:
                side_int = 1 if pos["side"] == "long" else -1
                bar_funding_cost = (
                    side_int
                    * float(pos["units"])
                    * float(bar.close)
                    * rate
                    * elapsed_days
                )
                self.state["cash"] = round(
                    float(self.state["cash"]) - bar_funding_cost, 8
                )
                self.state["funding_paid"] = round(
                    float(self.state.get("funding_paid", 0.0)) + bar_funding_cost, 8
                )
                pos["funding_cost"] = round(
                    float(pos.get("funding_cost", 0.0)) + bar_funding_cost, 8
                )

        # 1) Resting stop-loss / take-profit orders triggered by this bar.
        if pos is not None:
            side_int = 1 if pos["side"] == "long" else -1
            open_by_purpose = {
                o.get("purpose"): o
                for o in self.state.get("open_orders", [])
                if o.get("status") == "open"
            }
            sl_order = open_by_purpose.get("stop_loss")
            tp_order = open_by_purpose.get("take_profit")
            sl_price = (
                float(sl_order["price"])
                if sl_order is not None
                else pos.get("stop_loss")
            )
            tp_price = (
                float(tp_order["price"])
                if tp_order is not None
                else pos.get("take_profit")
            )
            exit_raw = None
            reason = None
            filled_order = None
            if side_int == 1:
                hit_sl = sl_price is not None and float(bar.low) <= float(sl_price)
                hit_tp = tp_price is not None and float(bar.high) >= float(tp_price)
                if hit_sl:
                    exit_raw = min(float(sl_price), float(bar.open))
                    reason = "stop_loss"
                    filled_order = sl_order
                elif hit_tp:
                    exit_raw = max(float(tp_price), float(bar.open))
                    reason = "take_profit"
                    filled_order = tp_order
            else:
                hit_sl = sl_price is not None and float(bar.high) >= float(sl_price)
                hit_tp = tp_price is not None and float(bar.low) <= float(tp_price)
                if hit_sl:
                    exit_raw = max(float(sl_price), float(bar.open))
                    reason = "stop_loss"
                    filled_order = sl_order
                elif hit_tp:
                    exit_raw = min(float(tp_price), float(bar.open))
                    reason = "take_profit"
                    filled_order = tp_order
            if reason is not None:
                trade, fill = self._close_position(
                    exit_raw, bar, i, reason, filled_order, fee_rate, slip_rate
                )
                if fill is not None:
                    fills.append(fill)
                actions.append(reason)

        # 2) Daily-close signal (uses this closed bar's close only).
        f = fast[i] if i < len(fast) else None
        s = slow[i] if i < len(slow) else None
        desired = None
        if f is not None and s is not None:
            gap = abs(f - s) / s if s else 0.0
            trend = 1 if f > s else -1
            if trend == -1 and not bool(params.get("allow_short", True)):
                desired = 0
            elif gap < float(params.get("min_momentum_pct", 0.0)):
                desired = 0
            elif self._blocks_entry_on_cost(trend, gap, costs):
                desired = 0
            else:
                desired = trend

        if desired is not None:
            pos = self.state.get("position")
            current_side = (
                0
                if pos is None
                else (1 if pos["side"] == "long" else -1)
            )
            if desired != current_side:
                if current_side != 0:
                    close_trade, close_fill = self._close_position(
                        float(bar.close),
                        bar,
                        i,
                        "signal",
                        None,
                        fee_rate,
                        slip_rate,
                    )
                    trade = close_trade
                    if close_fill is not None:
                        fills.append(close_fill)
                    actions.append("close")
                if desired != 0:
                    open_action, open_fill = self._open_position(
                        desired, bar, i, vols, params, fee_rate, slip_rate
                    )
                    if open_action:
                        actions.append(open_action)
                    if open_fill is not None:
                        fills.append(open_fill)

        # 3) Mark-to-market, equity, cadence marker.
        mark = float(bar.close)
        self.state["mark_price"] = mark
        pos = self.state.get("position")
        if pos is not None:
            side_int = 1 if pos["side"] == "long" else -1
            unrealized = (
                (mark - float(pos["entry_price"]))
                * float(pos["units"])
                * side_int
            )
            equity = float(self.state["cash"]) + unrealized
        else:
            unrealized = 0.0
            equity = float(self.state["cash"])
        self.state["unrealized_pnl"] = round(unrealized, 6)
        self.state["equity"] = round(equity, 6)
        self.state["last_processed_bar_ts"] = _fmt_ts(bar.ts)
        self.state["last_processed_bar_close_ts"] = _fmt_ts(
            bar.ts + timedelta(seconds=interval_seconds(self.interval))
        )
        self.state["bars_processed"] = int(self.state.get("bars_processed", 0)) + 1
        self.state["last_action"] = actions[-1] if actions else "hold"
        self.state["last_decision"] = {
            "bar_ts": _fmt_ts(bar.ts),
            "fast": None if f is None else round(float(f), 6),
            "slow": None if s is None else round(float(s), 6),
            "desired": desired,
            "action": self.state["last_action"],
        }
        return trade, actions, fills, bar_funding_cost

    def advance(
        self,
        bars,
        *,
        now=None,
        bootstrap: str = "all",
    ) -> dict:
        """Process closed bars newer than the last persisted bar.

        ``bootstrap`` only applies when no bar has been processed yet:
        "all" replays closed history; "latest" evaluates only the latest closed
        bar (used by the live serve loop so it starts from current state).
        """
        now_naive = normalize_utc(now) if now is not None else utc_now_dt()
        closed = filter_closed_bars(bars, self.interval, now=now_naive)
        if not closed:
            return {
                "processed_bars": 0,
                "bars_available": 0,
                "new_trades": 0,
                "trades": [],
                "actions": [],
                "last_processed_bar_ts": self.state.get("last_processed_bar_ts"),
                "risk": risk_status(self.state_dir, self.cfg),
                "state": self.state,
            }

        params = {**DEFAULT_PARAMS, **dict(self.cfg.get("params") or {})}
        costs = {**DEFAULT_COSTS, **dict(self.cfg.get("costs") or {})}
        risk_cfg = resolve_risk_config(self.cfg)
        protections_enabled = (
            risk_cfg["cooldown_bars"] > 0
            or risk_cfg["max_consecutive_losses"] > 0
        )
        closes = [b.close for b in closed]
        fast_ma = int(params["fast_ma"])
        slow_ma = int(params["slow_ma"])
        fast = sma(closes, fast_ma)
        slow = sma(closes, slow_ma)
        ppy = periods_per_year(closed)
        vol_target = float(params.get("vol_target_pct", 0.0))
        vols = (
            _annualized_vols(closes, ppy, VOL_LOOKBACK_BARS)
            if vol_target > 0.0
            else None
        )

        last_ts = self.state.get("last_processed_bar_ts")
        if last_ts:
            last_dt = normalize_utc(parse_timestamp(str(last_ts)))
            start_idx = None
            for i, bar in enumerate(closed):
                if normalize_utc(bar.ts) > last_dt:
                    start_idx = i
                    break
            if start_idx is None:
                sync_actions: list[str] = []
                sync_trades: list[dict] = []
                if self._is_broker_mode:
                    sync_actions, closed_sync = self._broker_sync(
                        bar=closed[-1] if closed else None
                    )
                    sync_trades = [asdict(t) for t in closed_sync]
                    if sync_actions or closed_sync:
                        self.state["updated_at"] = utc_now()
                        self._save()
                return {
                    "processed_bars": 0,
                    "bars_available": len(closed),
                    "new_trades": len(sync_trades),
                    "trades": sync_trades,
                    "actions": sync_actions,
                    "last_processed_bar_ts": last_ts,
                    "risk": risk_status(self.state_dir, self.cfg),
                    "state": self.state,
                }
        elif bootstrap == "latest":
            start_idx = len(closed) - 1
        elif bootstrap == "all":
            start_idx = 0
        else:
            raise ValueError(f"unknown bootstrap mode: {bootstrap!r}")

        self.state["params"] = dict(params)
        self.state["strategy_version"] = int(
            self.cfg.get("version", self.state.get("strategy_version", 1))
        )
        self.state["initial_capital"] = float(
            self.cfg.get(
                "initial_capital", self.state.get("initial_capital", 10000.0)
            )
        )

        # Live broker mode only trades the newest closed bar on catch-up; older
        # missed bars are used for indicator warm-up rather than replayed as
        # stale market orders. Sync broker truth before deciding.
        if self._is_broker_mode and start_idx is not None and start_idx < len(closed) - 1:
            start_idx = len(closed) - 1
        sync_actions: list[str] = []
        sync_trades: list[Trade] = []
        first_bar_decayed = False
        if self._is_broker_mode and start_idx is not None:
            # Consume the bar's protection window before broker sync can record
            # this bar's protective exit, matching the paper/backtest ordering.
            if protections_enabled:
                advance_protection_bars(self.state_dir, 1, symbols=[self.symbol])
                first_bar_decayed = True
            sync_actions, sync_trades = self._broker_sync(bar=closed[start_idx])

        processed = 0
        trades_out: list[dict] = [asdict(t) for t in sync_trades]
        pending_trades: list[Trade] = []
        new_trades = 0
        actions: list[str] = []
        account_events: list[dict] = []
        for i in range(start_idx, len(closed)):
            if protections_enabled and not (first_bar_decayed and i == start_idx):
                advance_protection_bars(self.state_dir, 1, symbols=[self.symbol])
            trade, bar_actions, bar_fills, bar_funding = self._process_bar(
                closed, i, fast, slow, vols, params, costs
            )
            if trade is not None:
                if self._is_broker_mode:
                    trades_out.append(asdict(trade))
                else:
                    pending_trades.append(trade)
                    self.state["closed_trades"] = int(
                        self.state.get("closed_trades", 0)
                    ) + 1
                    trades_out.append(asdict(trade))
            if not self._is_broker_mode:
                account_events.append(
                    {
                        "ts": _fmt_ts(closed[i].ts),
                        "fills": bar_fills,
                        "marks": {self.symbol: float(closed[i].close)},
                        "funding_cost": bar_funding,
                    }
                )
            actions.extend(bar_actions)
            processed += 1
            self.state["updated_at"] = utc_now()
            self.state["last_step_at"] = utc_now()
        if sync_actions:
            actions = sync_actions + actions
        if pending_trades:
            new_trades = append_trades(self.state_dir, pending_trades)
        elif self._is_broker_mode:
            new_trades = len(trades_out)
        if account_events:
            record_account_events(
                self.state_dir,
                account_events,
                source="live_state",
                initial_capital=float(self.state["initial_capital"]),
            )
        risk_report = risk_status(self.state_dir, self.cfg)
        if processed:
            risk_report = evaluate_risk(
                self.state_dir,
                self.cfg,
                now=None if self._is_broker_mode else closed[len(closed) - 1].ts,
            )
            self._save()

        return {
            "processed_bars": processed,
            "bars_available": len(closed),
            "new_trades": new_trades,
            "trades": trades_out,
            "actions": actions,
            "last_processed_bar_ts": self.state.get("last_processed_bar_ts"),
            "risk": risk_report,
            "state": self.state,
        }
