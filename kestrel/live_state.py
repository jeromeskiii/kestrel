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
from .data import (
    _parse_ts as parse_timestamp,
    filter_closed_bars,
    interval_seconds,
    normalize_utc,
    utc_now_dt,
)
from .execution import build_instruments, make_client_order_id
from .ledger import append_trades
from .risk import (
    RiskError,
    check_order_allowed,
    evaluate_risk,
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

    def __init__(self, state_dir, cfg: dict):
        self.state_dir = state_dir
        self.cfg = cfg
        self.data_cfg = cfg.get("data", {}) or {}
        validate_market_config(cfg)
        validate_key_safety(cfg)
        self.interval = str(self.data_cfg.get("interval", "1d"))
        self.symbol = str(
            self.data_cfg.get("symbol")
            or (cfg.get("execution", {}) or {}).get("symbol")
            or "BTCUSDT"
        )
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
                    exit_raw = float(tp_price)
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
                    exit_raw = float(tp_price)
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
                return {
                    "processed_bars": 0,
                    "bars_available": len(closed),
                    "new_trades": 0,
                    "trades": [],
                    "actions": [],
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

        processed = 0
        trades_out: list[dict] = []
        pending_trades: list[Trade] = []
        new_trades = 0
        actions: list[str] = []
        account_events: list[dict] = []
        for i in range(start_idx, len(closed)):
            trade, bar_actions, bar_fills, bar_funding = self._process_bar(
                closed, i, fast, slow, vols, params, costs
            )
            if trade is not None:
                pending_trades.append(trade)
                self.state["closed_trades"] = int(
                    self.state.get("closed_trades", 0)
                ) + 1
                trades_out.append(asdict(trade))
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
        if pending_trades:
            new_trades = append_trades(self.state_dir, pending_trades)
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
                now=closed[len(closed) - 1].ts,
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
