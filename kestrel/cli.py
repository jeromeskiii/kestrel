from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from . import memory
from .account import (
    AccountError,
    account_summary,
    load_account,
    sync_account_from_broker,
)
from .broker import BrokerError
from .config import (
    ConfigError,
    LockError,
    atomic_write_text,
    init_state,
    load_baseline,
    load_config,
    lock_info,
    save_baseline,
    save_config,
    _portable_data_path,
    utc_now,
    set_mode,
    state_lock,
    state_paths,
)
from .data import (
    DataError,
    extend_synthetic,
    fetch_ohlcv,
    generate_synthetic,
    load_csv,
    save_bars_csv,
    split_indices,
)
from .drift import drift_report
from .edge_model import (
    freeze_edge_spec,
    validate_edge_registration,
    walk_forward_edge_gate,
)
from .execution import ExecutionError, build_engine, load_execution_state
from .funding import (
    FUNDING_ARMS,
    aggregate_daily_funding,
    fetch_hyperliquid_funding,
    load_daily_funding,
    run_funding_research,
    write_daily_funding,
)
from .ledger import append_trades, ledger_summary, load_ledger
from .live_data import (
    load_data_status,
    prepare_data_for_cycle,
    refresh_market_data,
)
from .live_state import (
    LivePositionStateMachine,
    LiveStateError,
    live_state_summary,
    load_live_state,
)
from .monitor import (
    check_lock_stuck,
    load_alerts,
    run_monitor,
)
from .promotion import load_promotion_intent, reconcile_promotions
from .regime import REGIME_ARMS, run_regime_research
from .research import run_research_pipeline
from .review import backtest_window, compute_baseline, run_review
from .risk import (
    RiskError,
    clear_halts,
    evaluate_risk,
    risk_status,
    set_manual_halt,
)
from .security import (
    SecurityError,
    is_hyperliquid_configured,
    parse_ip_allowlist,
    security_audit,
)
from .venue import (
    VENUE_FEE_SCHEDULES,
    apply_venue_config,
    funding_bps_per_day,
    validate_market_config,
)
from .wallet import WalletError, analyze_wallet


def _add_state(p: argparse.ArgumentParser) -> None:
    p.add_argument("--state", default="state", help="state directory (default: state)")


def _add_data_options(p: argparse.ArgumentParser, *, allow_refresh_flag: bool = True) -> None:
    if allow_refresh_flag:
        p.add_argument(
            "--refresh",
            action="store_true",
            help="fetch closed bars from the exchange before each cycle",
        )
    p.add_argument("--source", choices=["binance", "coinbase", "hyperliquid"], help="live data source override")
    p.add_argument("--symbol", help="live data symbol override")
    p.add_argument("--interval", help="live data interval override")
    p.add_argument(
        "--max-staleness-bars",
        type=float,
        help="fail closed when the latest closed bar is older than this many bars",
    )


def _sync_account_broker(state_dir, cfg: dict, adapter, bars=None) -> dict:
    marks = {}
    ts = None
    if bars:
        cfg_data = cfg.get("data", {}) or {}
        cfg_exec = cfg.get("execution", {}) or {}
        symbol = str(
            cfg_data.get("symbol") or cfg_exec.get("symbol") or "BTCUSDT"
        ).upper()
        marks[symbol] = float(bars[-1].close)
        ts = bars[-1].ts.strftime("%Y-%m-%d %H:%M:%S")
    return sync_account_from_broker(
        state_dir, cfg, adapter, ts=ts, marks=marks
    )


def _apply_data_overrides(cfg: dict, args) -> None:
    data = cfg.setdefault("data", {})
    if getattr(args, "symbol", None):
        data["symbol"] = args.symbol
    if getattr(args, "interval", None):
        data["interval"] = args.interval
    if getattr(args, "source", None):
        data["source"] = args.source
    if getattr(args, "max_staleness_bars", None) is not None:
        data["max_staleness_bars"] = args.max_staleness_bars
    if getattr(args, "refresh", False):
        data["refresh_enabled"] = True
        if str(data.get("source", "synthetic")).lower() == "synthetic":
            data["source"] = "binance"


def cmd_init(args) -> int:
    state_dir = Path(args.state)
    paths = state_paths(state_dir)
    if paths["config"].exists() and not args.force:
        print(f"error: {paths['config']} already exists (use --force to reset state)")
        return 1

    if args.data:
        data_path = Path(args.data).resolve()
        if not data_path.exists():
            print(f"error: data file not found: {data_path}")
            return 1
    else:
        data_path = (Path("data") / "demo.csv").resolve()
        data_path.parent.mkdir(parents=True, exist_ok=True)
        bars = generate_synthetic(n_bars=args.bars, seed=args.seed)
        save_bars_csv(bars, data_path)

    # Validate data and window split before creating state (no partial init).
    bars = load_csv(data_path)
    split_indices(len(bars))

    venue_name = args.venue or "retail_conservative"
    venue_schedule = VENUE_FEE_SCHEDULES.get(venue_name)
    if venue_schedule is None:
        print(f"error: unknown venue {venue_name!r}")
        return 1
    if args.allow_short and venue_schedule["market_type"] == "spot":
        print(
            "error: --allow-short requires a futures/margin venue "
            "(e.g. --venue binance_usdm or --venue retail_futures); spot is long-only"
        )
        return 1

    allowlist = []
    if args.ip_allowlist:
        try:
            parse_ip_allowlist(args.ip_allowlist)
        except SecurityError as exc:
            print(f"error: {exc}")
            return 1
        allowlist = [
            part.strip()
            for part in str(args.ip_allowlist).split(",")
            if part.strip()
        ]

    source = args.source or ("file" if args.data else "synthetic")
    if args.source is None and venue_name == "hyperliquid":
        source = "hyperliquid"
    data_overrides: dict = {}
    if args.symbol:
        data_overrides["symbol"] = args.symbol
    if args.interval:
        data_overrides["interval"] = args.interval
    if args.max_staleness_bars is not None:
        data_overrides["max_staleness_bars"] = args.max_staleness_bars
    if args.refresh or source in ("binance", "coinbase", "hyperliquid"):
        data_overrides["refresh_enabled"] = True

    capital = (
        args.capital
        if args.capital is not None
        else (100.0 if args.tiny else 10000.0)
    )
    cfg = init_state(
        state_dir,
        data_path,
        initial_capital=capital,
        force=args.force,
        data_source=source,
        data_overrides=data_overrides,
    )
    apply_venue_config(cfg, venue_name)
    if venue_name == "hyperliquid":
        hl_symbol = args.symbol
        if not hl_symbol:
            raw_sym = str(
                data_overrides.get("symbol")
                or (cfg.get("data") or {}).get("symbol")
                or "BTC"
            )
            hl_symbol = (
                raw_sym[:-4]
                if raw_sym.upper().endswith("USDT") and len(raw_sym) > 4
                else raw_sym
            )
        hl_symbol = str(hl_symbol).strip()
        cfg["data"]["symbol"] = hl_symbol
        cfg["execution"]["symbol"] = hl_symbol
        cfg["execution"]["quote_currency"] = "USDC"
        cfg["execution"]["instruments"] = {
            hl_symbol: {
                "tick_size": 0.1,
                "lot_size": 0.00001,
                "min_notional": 10.0,
            }
        }
        cfg["execution"]["hyperliquid_network"] = (
            args.hyperliquid_network or "testnet"
        )
    if args.allow_short:
        cfg["params"]["allow_short"] = True
    if args.tiny:
        cfg["risk"].update(
            {
                "max_position_notional": 25.0,
                "max_daily_loss_pct": 2.0,
                "max_orders_per_day": 3,
                "max_drawdown_pct": 5.0,
                "failure_floor_pct": -5.0,
            }
        )
    if allowlist:
        cfg["security"]["ip_allowlist"] = allowlist
    if args.api_key_source:
        cfg["security"]["api_key_source"] = args.api_key_source
    validate_market_config(cfg)
    save_config(state_dir, cfg)
    baseline = compute_baseline(cfg, bars)
    save_baseline(state_dir, baseline)

    print("Initialized self-improving trading agent.")
    print(f"  state:      {paths['state'].resolve()}")
    print(f"  data:       {cfg['data_path']} ({len(bars)} bars) source={cfg['data']['source']}")
    print(
        f"  security:   key_source={cfg['security']['api_key_source']} "
        f"trade_only={cfg['security']['trade_only']} "
        f"withdrawal={cfg['security']['withdrawal_enabled']} "
        f"ip_allowlist={cfg['security']['ip_allowlist']}"
    )
    print(
        f"  venue:      {venue_name} ({cfg['execution']['market_type']}, "
        f"allow_short={cfg['params']['allow_short']}, "
        f"fee={cfg['costs']['fee_bps']} bps, "
        f"funding={cfg['execution']['funding_bps_per_day']} bps/day)"
    )
    print(f"  mode:       {cfg['mode']} (manual gate before any strategy write)")
    print(f"  goals:      {json.dumps(cfg['goals'])}")
    print(f"  params:     {json.dumps(cfg['params'])}")
    print(f"  baseline validation: {json.dumps(baseline['validation']['metrics'])}")
    print(f"  baseline test:       {json.dumps(baseline['test']['metrics'])}")
    print("\nNext: `python -m kestrel paper`, then `python -m kestrel review`.")
    return 0


def cmd_fetch(args) -> int:
    try:
        bars = fetch_ohlcv(
            args.symbol,
            args.interval,
            args.limit,
            closed_only=True,
            source=getattr(args, "source", "auto"),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"fetch failed: {exc}")
        return 1
    save_bars_csv(bars, args.out)
    print(
        f"fetched {len(bars)} closed bars ({args.symbol} {args.interval}) -> {args.out}"
    )
    return 0


def cmd_refresh(args) -> int:
    with state_lock(args.state):
        reconcile_promotions(args.state)
        cfg = load_config(args.state)
        _apply_data_overrides(cfg, args)
        report = refresh_market_data(args.state, cfg)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        freshness = report.get("freshness") or {}
        print(
            f"refresh: ok={report['ok']} source={report['source']} "
            f"symbol={report['symbol']} interval={report['interval']} "
            f"bars={report['bars']} added={report['added']} "
            f"duplicates={report['duplicates']} "
            f"dropped_unclosed={report['dropped_unclosed']} "
            f"gaps={len(report['gaps'])} fresh={freshness.get('fresh')}"
        )
    return 0


def cmd_live(args) -> int:
    return _locked_cycle(args.state, _cmd_live_locked, args)


def _cmd_live_locked(args) -> int:
    cfg = load_config(args.state)
    if any(
        getattr(args, name, None) is not None
        for name in ("symbol", "interval", "source", "max_staleness_bars")
    ) or getattr(args, "refresh", False):
        _apply_data_overrides(cfg, args)
    prepared = prepare_data_for_cycle(args.state, cfg)
    bars = prepared["bars"]
    broker_kind = str((cfg.get("execution") or {}).get("broker", "paper")).lower()
    engine = None
    if broker_kind != "paper":
        engine = build_engine(args.state, cfg, bars=bars)
        engine.start()
        _sync_account_broker(args.state, cfg, engine.adapter, bars=bars)
    machine = LivePositionStateMachine(args.state, cfg, engine=engine)
    res = machine.advance(bars, bootstrap=args.bootstrap)
    if broker_kind != "paper":
        _sync_account_broker(args.state, cfg, engine.adapter, bars=bars)
    state = res["state"]
    out = {
        "processed_bars": res["processed_bars"],
        "bars_available": res["bars_available"],
        "new_trades": res["new_trades"],
        "actions": res["actions"],
        "last_processed_bar_ts": res["last_processed_bar_ts"],
        "position": state.get("position"),
        "entry_price": (
            state.get("position") or {}
        ).get("entry_price"),
        "open_orders": state.get("open_orders", []),
        "cash": state.get("cash"),
        "equity": state.get("equity"),
        "account": account_summary(
            args.state, initial_capital=float(cfg["initial_capital"])
        ),
        "risk": res.get("risk") or risk_status(args.state, cfg),
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        pos = out["position"]
        pos_str = (
            f"{pos['side']} {pos['units']} @ {pos['entry_price']}"
            if pos
            else "flat"
        )
        print(
            f"live: processed_bars={out['processed_bars']} "
            f"new_trades={out['new_trades']} "
            f"actions={out['actions'] or ['none']} "
            f"position={pos_str} equity={out['equity']} "
            f"open_orders={len(out['open_orders'])} "
            f"last_bar={out['last_processed_bar_ts']}"
        )
    return 0


def cmd_position(args) -> int:
    state = load_live_state(args.state)
    if state is None:
        if args.json:
            print(json.dumps(None, indent=2))
        else:
            print("no live position state yet")
        return 0
    if args.json:
        print(json.dumps(state, indent=2))
        return 0
    summary = live_state_summary(args.state)
    pos = summary["position"]
    if pos is not None:
        print(
            f"position: {pos['side']} {pos['units']} @ {pos['entry_price']} "
            f"(entry {pos['entry_time']})"
        )
    else:
        print("position: flat")
    print(
        f"equity: {summary['equity']} | cash: {summary['cash']} "
        f"| unrealized: {summary['unrealized_pnl']} "
        f"| realized: {summary['realized_pnl']}"
    )
    print(f"open_orders: {len(summary['open_orders'])}")
    for order in summary["open_orders"]:
        print(
            f"  - {order['purpose']} {order['side']} {order['quantity']} "
            f"@ {order['price']} ({order['status']})"
        )
    print(
        f"last_processed_bar_ts: {summary['last_processed_bar_ts']} "
        f"| last_action: {summary['last_action']}"
    )
    return 0


def cmd_backtest(args) -> int:
    cfg = load_config(args.state)
    bars = load_csv(cfg["data_path"])
    res = backtest_window(cfg, bars, args.window)
    out = {"window": args.window, "params": cfg["params"], "metrics": res.metrics}
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"window={args.window}  {json.dumps(res.metrics)}")
    return 0


def cmd_edge(args) -> int:
    cfg = load_config(args.state)
    bars = load_csv(cfg["data_path"])
    res = walk_forward_edge_gate(
        bars,
        cfg["params"],
        cfg["costs"],
        args.horizon,
        n_folds=args.folds,
        funding_bps_per_day=funding_bps_per_day(cfg),
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"walk-forward edge gate  horizon={res['horizon']} bars  folds={args.folds}")
    for name, arm in res["pooled"].items():
        print(
            f"  {name:9s} trades={arm['trades']:4d}  "
            f"avg_gross_bps={arm['avg_gross_bps']:8.2f}  avg_net_bps={arm['avg_net_bps']:8.2f}"
        )
    return 0


def _parse_dataset_specs(specs: list[str], fallback_path: str) -> list[tuple[str, list]]:
    if not specs:
        path = Path(fallback_path)
        return [(path.stem, load_csv(str(path)))]
    out: list[tuple[str, list]] = []
    for raw in specs:
        if "=" in raw:
            name, path_text = raw.split("=", 1)
            name = name.strip() or Path(path_text).stem
        else:
            path_text = raw
            name = Path(path_text).stem
        out.append((name, load_csv(path_text.strip())))
    return out


def cmd_research(args) -> int:
    """Read-only offline research pipeline (walk-forward, multi-asset, cost stress, bootstrap)."""
    cfg = load_config(args.state)
    datasets = _parse_dataset_specs(args.dataset or [], cfg["data_path"])
    cost_multiples = [float(x.strip()) for x in args.cost_multiples.split(",") if x.strip()]
    if not cost_multiples:
        print("cost-multiples must contain at least one positive number")
        return 1
    res = run_research_pipeline(
        datasets,
        cfg["params"],
        cfg["costs"],
        horizon=args.horizon,
        n_folds=args.folds,
        cost_multiples=cost_multiples,
        funding_bps_per_day=funding_bps_per_day(cfg),
        n_boot=args.bootstrap_iters,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(
        f"research pipeline  horizon={res['horizon']}  folds={res['n_folds']}  "
        f"boot={res['n_boot']}  seed={res['seed']}"
    )
    for asset in res["assets"]:
        sb = asset["slope_bootstrap"]
        print(
            f"\n[{asset['name']}] bars={asset['bars']}  "
            f"slope={sb['slope']:.4f}  naive_t={sb['naive_t']:.2f}  "
            f"boot_se={sb['boot_se']:.4f}  boot_t={sb['boot_t']:.2f}  "
            f"ci95=[{sb['ci95_low']:.4f}, {sb['ci95_high']:.4f}]  "
            f"spans_zero={sb['spans_zero']}"
        )
        for mult_key, arms in asset["cost_stress"].items():
            print(f"  cost={mult_key}")
            for arm_name, m in arms.items():
                print(
                    f"    {arm_name:9s} trades={m['trades']:4d}  "
                    f"gross={m['avg_gross_bps']:7.2f}  cost={m['avg_cost_bps']:6.2f}  "
                    f"net={m['avg_net_bps']:7.2f}  t={m['naive_t']:5.2f}  "
                    f"ci95=[{m['ci95_low']:7.2f}, {m['ci95_high']:7.2f}]"
                )
    if len(res["assets"]) > 1:
        print("\n[pooled across assets]")
        for mult_key, arms in res["pooled_cost_stress"].items():
            print(f"  cost={mult_key}")
            for arm_name, m in arms.items():
                print(
                    f"    {arm_name:9s} trades={m['trades']:4d}  "
                    f"gross={m['avg_gross_bps']:7.2f}  cost={m['avg_cost_bps']:6.2f}  "
                    f"net={m['avg_net_bps']:7.2f}  t={m['naive_t']:5.2f}  "
                    f"ci95=[{m['ci95_low']:7.2f}, {m['ci95_high']:7.2f}]"
                )
    return 0


def cmd_regime(args) -> int:
    """Read-only regime-conditioned trend test (realized-vol terciles, zero leakage)."""
    cfg = load_config(args.state)
    datasets = _parse_dataset_specs(args.dataset or [], cfg["data_path"])
    cost_multiples = [float(x.strip()) for x in args.cost_multiples.split(",") if x.strip()]
    if not cost_multiples or any(m <= 0 for m in cost_multiples):
        print("cost-multiples must contain positive numbers")
        return 1
    try:
        res = run_regime_research(
            datasets,
            cfg["params"],
            cfg["costs"],
            vol_window=args.vol_window,
            n_folds=args.folds,
            cost_multiples=cost_multiples,
            funding_bps_per_day=funding_bps_per_day(cfg),
            n_boot=args.bootstrap_iters,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"regime: {exc}")
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(
        f"regime-conditioned trend  vol_window={res['vol_window']}  "
        f"folds={res['n_folds']}  boot={res['bootstrap_iters']}  "
        f"seed={res['seed']}  funding={res['funding_bps_per_day']:g} bps/day"
    )
    for asset in res["assets"]:
        print(f"\n[{asset['name']}] bars={asset['bars']}")
        print("  bucket attribution (causal prior-bar vol tercile, net bps/day):")
        for b in ("low", "mid", "high", "all"):
            m = asset["bucket_attribution"][b]
            print(
                f"    {b:4s}  days={m['days']:4d}  mean={m['mean_bps']:+7.3f}  "
                f"ann={m['ann_pct']:+6.2f}%  vol={m['vol_pct']:5.2f}%  "
                f"sharpe={m['sharpe']:+5.2f}  t={m['naive_t']:+5.2f}  "
                f"boot_t={m['boot_t']:+5.2f}  "
                f"ci95=[{m['ci95_low_bps']:+7.3f}, {m['ci95_high_bps']:+7.3f}]"
            )
        for mult_key, arms in asset["cost_stress"].items():
            print(f"  entry-gated trades cost={mult_key}")
            for arm_name in REGIME_ARMS:
                m = arms[arm_name]
                print(
                    f"    {arm_name:9s} trades={m['trades']:4d}  "
                    f"gross={m['avg_gross_bps']:7.2f}  cost={m['avg_cost_bps']:6.2f}  "
                    f"net={m['avg_net_bps']:7.2f}  t={m['naive_t']:+5.2f}  "
                    f"ci95=[{m['ci95_low']:7.2f}, {m['ci95_high']:7.2f}]"
                )
        print("  fold mean net bps/day by bucket (low / mid / high):")
        for f in asset["folds"]:
            ba = f["bucket_attribution"]
            print(
                f"    f{f['fold']} cutoffs=[{f['q33_ann_vol_pct']:5.1f}%, {f['q67_ann_vol_pct']:5.1f}%]  "
                f"low={ba['low']['mean_bps']:+7.2f}({ba['low']['days']})  "
                f"mid={ba['mid']['mean_bps']:+7.2f}({ba['mid']['days']})  "
                f"high={ba['high']['mean_bps']:+7.2f}({ba['high']['days']})"
            )
    if len(res["assets"]) > 1:
        print("\n[pooled across assets]")
        print("  bucket attribution (net bps/day; correlated assets share window):")
        for b in ("low", "mid", "high", "all"):
            m = res["pooled"]["bucket_attribution"][b]
            print(
                f"    {b:4s}  days={m['days']:4d}  mean={m['mean_bps']:+7.3f}  "
                f"ann={m['ann_pct']:+6.2f}%  vol={m['vol_pct']:5.2f}%  "
                f"sharpe={m['sharpe']:+5.2f}  t={m['naive_t']:+5.2f}  "
                f"boot_t={m['boot_t']:+5.2f}  "
                f"ci95=[{m['ci95_low_bps']:+7.3f}, {m['ci95_high_bps']:+7.3f}]"
            )
        for mult_key, arms in res["pooled"]["cost_stress"].items():
            print(f"  entry-gated trades cost={mult_key}")
            for arm_name in REGIME_ARMS:
                m = arms[arm_name]
                print(
                    f"    {arm_name:9s} trades={m['trades']:4d}  "
                    f"gross={m['avg_gross_bps']:7.2f}  cost={m['avg_cost_bps']:6.2f}  "
                    f"net={m['avg_net_bps']:7.2f}  t={m['naive_t']:+5.2f}  "
                    f"ci95=[{m['ci95_low']:7.2f}, {m['ci95_high']:7.2f}]"
                )
    return 0


def cmd_funding_fetch(args) -> int:
    """Fetch Hyperliquid funding history and write daily funding CSVs."""
    from datetime import datetime, timezone

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not symbols:
        print("symbols must contain at least one coin")
        return 1
    start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = None
    if args.end:
        end_dt = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_ms = int(end_dt.timestamp() * 1000)
    out_dir = Path(args.out_dir)
    for symbol in symbols:
        try:
            rows = fetch_hyperliquid_funding(symbol, start_ms, end_ms)
        except Exception as exc:  # noqa: BLE001
            print(f"{symbol}: fetch error: {exc}")
            return 1
        daily = aggregate_daily_funding(rows)
        path = out_dir / f"funding_{symbol.lower()}.csv"
        write_daily_funding(daily, path)
        days = sorted(daily)
        first = days[0] if days else None
        last = days[-1] if days else None
        print(
            f"{symbol}: rows={len(rows)} days={len(days)} "
            f"range={first}..{last} -> {path}"
        )
    return 0


def _parse_funding_dataset_specs(raw_specs, cfg):
    symbol = str(cfg.get("data", {}).get("symbol", "BTC")).lower()
    specs = list(raw_specs or [])
    if not specs:
        bars_path = cfg["data_path"]
        funding_path = str(Path(bars_path).parent / f"funding_{symbol}.csv")
        specs = [f"{Path(bars_path).stem}={bars_path},{funding_path}"]
    out = []
    for spec in specs:
        if "=" in spec:
            name, rest = spec.split("=", 1)
        else:
            rest = spec
            name = Path(rest.split(",", 1)[0]).stem
        paths = [p.strip() for p in rest.split(",")]
        if len(paths) != 2 or not paths[0] or not paths[1]:
            raise ValueError(
                f"dataset must be NAME=BARS_PATH,FUNDING_PATH (got {spec!r})"
            )
        out.append((name.strip(), paths[0], paths[1]))
    return out


def cmd_funding(args) -> int:
    """Read-only funding-carry test: signal, walk-forward, cost stress, bootstrap."""
    cfg = load_config(args.state)
    try:
        specs = _parse_funding_dataset_specs(args.dataset, cfg)
    except ValueError as exc:
        print(f"funding: {exc}")
        return 1
    cost_multiples = [float(x.strip()) for x in args.cost_multiples.split(",") if x.strip()]
    if not cost_multiples:
        print("cost-multiples must contain at least one positive number")
        return 1
    datasets = []
    for name, bars_path, funding_path in specs:
        try:
            bars = load_csv(bars_path)
            daily = load_daily_funding(funding_path)
        except Exception as exc:  # noqa: BLE001
            print(f"funding: {name}: {exc}")
            return 1
        datasets.append((name, bars, daily))
    res = run_funding_research(
        datasets,
        cfg["costs"],
        lookback=args.lookback,
        n_folds=args.folds,
        cost_multiples=cost_multiples,
        funding_multiple=args.funding_multiple,
        n_boot=args.bootstrap_iters,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(
        f"funding carry  lookback={res['lookback']}  folds={res['n_folds']}  "
        f"boot={res['n_boot']}  seed={res['seed']}  "
        f"funding_mult={res['funding_multiple']:g}x"
    )
    for asset in res["assets"]:
        print(
            f"\n[{asset['name']}] bars={asset['bars']}  "
            f"funding_days={asset['funding_days']}"
        )
        for arm_name in FUNDING_ARMS:
            arm = asset["arms"][arm_name]
            m = arm["full"]
            e = arm["episodes"]
            print(
                f"  {arm_name:16s} days={m['days']:4d}  ann={m['ann_return_pct']:7.2f}%  "
                f"vol={m['ann_vol_pct']:6.2f}%  sharpe={m['sharpe']:5.2f}  "
                f"t={m['naive_t']:5.2f}  boot_t={m['boot_t']:5.2f}  "
                f"ci95_ann=[{m['ci95_low_ann_pct']:7.2f}%, {m['ci95_high_ann_pct']:7.2f}%]  "
                f"trades={e['trades']:3d}  net_bps={e['avg_net_bps']:7.2f}  "
                f"win={e['win_rate_pct']:4.1f}%"
            )
        print("  cost stress (ann_return_pct / sharpe):")
        for mult_key, arms in asset["cost_stress"].items():
            parts = [
                f"{name}={arms[name]['ann_return_pct']:.2f}%/{arms[name]['sharpe']:.2f}"
                for name in FUNDING_ARMS
            ]
            print(f"    {mult_key:4s} " + "  ".join(parts))
        print("  walk-forward folds (mean daily net bps per fold):")
        for arm_name in FUNDING_ARMS:
            folds = asset["arms"][arm_name]["folds"]
            parts = [
                f"f{f['fold']}={f['returns']['mean_daily_bps']:.2f}" for f in folds
            ]
            print(f"    {arm_name:16s} " + "  ".join(parts))
    if len(res["assets"]) > 1:
        print("\n[equal-weight portfolio across assets]")
        for mult_key, arms in res["pooled_equal_weight"].items():
            print(f"  cost={mult_key}")
            for arm_name in FUNDING_ARMS:
                m = arms[arm_name]
                print(
                    f"    {arm_name:16s} days={m['days']:4d}  "
                    f"ann={m['ann_return_pct']:7.2f}%  vol={m['ann_vol_pct']:6.2f}%  "
                    f"sharpe={m['sharpe']:5.2f}  t={m['naive_t']:5.2f}  "
                    f"boot_t={m['boot_t']:5.2f}  "
                    f"ci95_ann=[{m['ci95_low_ann_pct']:7.2f}%, {m['ci95_high_ann_pct']:7.2f}%]"
                )
    return 0


def cmd_drift(args) -> int:
    """Read-only drift check of the frozen edge model against realized returns."""
    cfg = load_config(args.state)
    spec = cfg["costs"].get("edge_model")
    if not spec:
        print(f"no frozen edge_model in {args.state}/config.json (run edge-register first)")
        return 1
    bars = load_csv(args.data or cfg["data_path"])
    try:
        rep = drift_report(bars, cfg["params"], spec, window=args.window)
    except ValueError as exc:
        print(f"drift: {exc}")
        return 1
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0
    print(
        f"drift  status={rep['status']}  frozen_slope={rep['frozen_slope']:.4f}  "
        f"horizon={rep['horizon']}  bars_after_fit={rep['bars_after_fit']}"
    )
    for b in rep["blocks"]:
        tag = "in " if b["in_sample"] else "OOS"
        if b["t_effective"] is None:
            print(f"  {tag} {b['start_ts'][:10]}..{b['end_ts'][:10]}  {b['status']}")
            continue
        print(
            f"  {tag} {b['start_ts'][:10]}..{b['end_ts'][:10]}  n={b['n']:3d}  "
            f"resid={b['mean_residual'] * 1e4:8.1f}bps  t_eff={b['t_effective']:5.2f}  "
            f"refit_slope={b['refit_slope'] if b['refit_slope'] is None else round(b['refit_slope'], 3)}  "
            f"{b['status']}"
        )
    return 0


def cmd_edge_register(args) -> int:
    champion = load_config(args.state)
    dest = Path(args.challenger)
    if (dest / "config.json").exists():
        print(f"{dest} is already registered; registrations are never overwritten")
        return 1
    costs = {**champion["costs"], "min_edge_cost_multiple": float(args.multiple)}
    # Fit and validate the exact snapshot before creating any challenger artifacts.
    with tempfile.TemporaryDirectory(prefix="kestrel-edge-register-") as tmp:
        candidate = Path(tmp) / "bars.csv"
        shutil.copyfile(args.data or champion["data_path"], candidate)
        bars = load_csv(candidate)
        try:
            spec = freeze_edge_spec(bars, champion["params"], args.horizon)
            validate_edge_registration(
                bars, champion["params"], spec, costs, funding_bps_per_day(champion)
            )
        except ValueError as exc:
            print(f"edge-register refused: {exc}; no challenger registered")
            return 1
        dest.mkdir(parents=True, exist_ok=True)
        snapshot = dest / "bars.csv"
        shutil.copyfile(candidate, snapshot)

    cfg = copy.deepcopy(champion)
    cfg["data_path"] = _portable_data_path(snapshot)
    cfg["execution"]["broker"] = "paper"
    if args.symbol:
        # The champion's BTC instrument spec must not carry over to another market.
        # Live refresh re-aligns lot size from Hyperliquid meta.
        symbol = args.symbol.strip().upper()
        cfg["data"]["symbol"] = symbol
        cfg["execution"]["symbol"] = symbol
        cfg["execution"]["instruments"] = {
            symbol: {"tick_size": 0.01, "lot_size": 0.0001, "min_notional": 10.0}
        }
    cfg["costs"] = {**costs, "edge_model": spec}
    save_config(dest, cfg)

    prereg = {
        "name": args.name,
        "registered_at": utc_now(),
        "data_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "data_bars": len(bars),
        "last_bar_ts": bars[-1].ts.isoformat(),
        "forward_start": "trades opened after last_bar_ts only; run `live --bootstrap latest`",
        "params": champion["params"],
        "costs": cfg["costs"],
        "broker": "paper",
        "comparison_arm": "gate_off replay of the same params on the same forward bars",
        "decision_rules": {
            "evaluate_only_at_closed_trades": [30, 50, 75],
            "kill_if": (
                "at checkpoint 30 closed trades: mean net bps < 0 -> retire "
                "(futility stop); at checkpoint 50 or 75 closed trades: "
                "mean net bps <= 0, or promote_if not met at 75 -> retire"
            ),
            "promote_if": (
                "at checkpoint 50 or 75 closed trades: mean net bps > 0, "
                "t >= 2.2 (two-sided), and challenger mean net bps per closed trade > "
                "gate_off mean net bps per closed trade on the same forward bars"
            ),
            "extend_if": (
                "at 30 closed trades: mean net bps >= 0 -> continue to 50; "
                "at 50 closed trades: mean net bps > 0 and promote_if not met -> "
                "continue to 75; at 75 -> promote or retire, no further extension"
            ),
            "no_interim_peeking": (
                "no promote/retire judgment except at the fixed checkpoints "
                "(30, 50, 75 closed trades); 30 is futility-only (cannot promote); "
                "interim stats may be logged but not acted on"
            ),
            "gate_off_metric": (
                "mean net bps per closed trade of the gate_off replay "
                "(min_edge_cost_multiple=0, same params) over the same forward bars; "
                "total return is reported but not part of the rule"
            ),
            "frozen": (
                "no rule changes after the first counted trade (opened after "
                "last_bar_ts, excluding the registration-bar trade); amendments only "
                "before it, each logged in amendments"
            ),
        },
    }
    atomic_write_text(dest / "PREREG.json", json.dumps(prereg, indent=2) + "\n")
    print(json.dumps(prereg, indent=2))
    return 0


def cmd_paper(args) -> int:
    with state_lock(args.state):
        reconcile_promotions(args.state)
        cfg = load_config(args.state)
        bars = load_csv(cfg["data_path"])
        res = backtest_window(cfg, bars, args.window)
        new_count = append_trades(args.state, res.trades)
        rows = load_ledger(args.state)
        summary = ledger_summary(rows, float(cfg["initial_capital"]))
    print(
        f"paper run: window={args.window} new_trades={new_count} "
        f"ledger_trades={summary['trades']}"
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_security_check(args) -> int:
    cfg = load_config(args.state)
    audit = security_audit(cfg, require_credentials=bool(args.require_keys))
    if not audit["ok"]:
        from .monitor import emit_alert

        emit_alert(
            args.state,
            cfg,
            "security_issue",
            "security check failed: " + "; ".join(audit["issues"]),
            severity="critical",
            details={"issues": audit["issues"]},
        )
    if args.json:
        print(json.dumps(audit, indent=2))
    else:
        creds = audit.get("credentials", {})
        creds_present = (
            creds.get("hyperliquid_present", False)
            if is_hyperliquid_configured(cfg)
            else creds.get("present", False)
        )
        print(
            f"security: ok={audit['ok']} issues={len(audit['issues'])} "
            f"trade_only={audit['security']['trade_only']} "
            f"withdrawal={audit['security']['withdrawal_enabled']} "
            f"key_source={audit['security']['api_key_source']} "
            f"ip_allowlist_entries={audit['security']['ip_allowlist_entries']} "
            f"credentials_present={creds_present}"
        )
        for issue in audit["issues"]:
            print(f"  - {issue}")
    return 0 if audit["ok"] else 1


def cmd_monitor(args) -> int:
    cfg = load_config(args.state)
    report = run_monitor(args.state, cfg)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"monitor: ok={report['ok']} alerts={report['alerts_count']} "
            f"checked_at={report['checked_at']}"
        )
        for check in report["checks"]:
            print(f"  - {check.get('name')}: ok={check.get('ok')}")
    return 0 if report["ok"] else 1


def cmd_carry_register(args) -> int:
    from .carry import register_carry

    try:
        prereg = register_carry(
            args.state,
            args.challenger,
            name=args.name,
            arm=args.arm,
            funding_csv=args.funding,
            lookback=args.lookback,
            funding_multiple=args.funding_multiple,
            start_date=args.start_date,
        )
    except ValueError as exc:
        print(f"carry-register refused: {exc}")
        return 1
    print(
        f"carry challenger registered: {args.challenger} "
        f"arm={prereg['arm']} start={prereg['forward_start_date']}"
    )
    return 0


def cmd_carry(args) -> int:
    from .carry import (
        advance_carry,
        carry_verdict,
        load_carry_rows,
        summarize_carry,
    )

    with state_lock(args.state):
        step = advance_carry(args.state)
    rows = load_carry_rows(args.state)
    summary = summarize_carry(rows)
    verdict = carry_verdict(summary)
    report = {
        "state": args.state,
        "appended": step["appended"],
        **summary,
        **verdict,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"carry: days={summary['days']} mean={summary['mean_net_bps']:.4f} bps/day "
            f"t={summary['t']:.2f} cum={summary['cum_net_bps']:.2f} bps "
            f"ann={summary['ann_pct']:.2f}% (on notional)"
        )
        print(f"  cost-stress 2x mean={summary['cost_stress_mean_bps']:.4f} bps/day")
        print(f"  verdict: {verdict['verdict']} - {verdict['reason']}")
    return 0


def cmd_alerts(args) -> int:
    alerts = load_alerts(args.state, limit=args.limit)
    if args.json:
        print(json.dumps(alerts, indent=2))
    elif not alerts:
        print("no alerts")
    else:
        for alert in alerts:
            print(
                f"{alert.get('ts')} [{alert.get('severity')}] "
                f"{alert.get('type')}: {alert.get('message')}"
            )
    return 0


def cmd_halt(args) -> int:
    with state_lock(args.state):
        reconcile_promotions(args.state)
        info = set_manual_halt(args.state, args.reason)
    print(
        f"trading HALTED (manual): {info.get('reason')} at {info.get('at')} "
        f"[{info.get('path')}]"
    )
    return 0


def cmd_resume(args) -> int:
    with state_lock(args.state):
        reconcile_promotions(args.state)
        clear_halts(args.state)
        status = risk_status(args.state, load_config(args.state))
    print(f"trading resumed: halted={status['halted']}")
    return 0


def cmd_risk(args) -> int:
    with state_lock(args.state):
        reconcile_promotions(args.state)
        cfg = load_config(args.state)
        report = evaluate_risk(args.state, cfg)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        reasons = "; ".join(
            f"{r.get('type')}: {r.get('detail', '')}"
            for r in report.get("reasons", [])
            if isinstance(r, dict)
        )
        daily = report.get("daily") or {}
        print(
            f"risk: halted={report['halted']} manual={report['manual_halt']} "
            f"reasons={reasons or 'none'} "
            f"equity=${report.get('equity')} "
            f"total_return={report.get('total_return_pct')}% "
            f"drawdown={report.get('drawdown_pct')}% "
            f"daily_pnl={daily.get('daily_pnl_pct', 0)}% "
            f"orders_today={daily.get('orders', 0)}"
        )
    return 0


def _alert_lock_if_stuck(state_dir) -> None:
    try:
        cfg = load_config(state_dir)
    except Exception:  # noqa: BLE001
        cfg = {}
    try:
        check_lock_stuck(state_dir, cfg)
    except Exception:  # noqa: BLE001
        pass


def _locked_cycle(state_dir, fn, *args, **kwargs):
    with state_lock(state_dir):
        reconcile_promotions(state_dir)
        return fn(*args, **kwargs)


def cmd_account(args) -> int:
    if getattr(args, "sync", False):
        with state_lock(args.state):
            reconcile_promotions(args.state)
            return _cmd_account_impl(args)
    return _cmd_account_impl(args)


def _cmd_account_impl(args) -> int:
    cfg = load_config(args.state)
    if getattr(args, "sync", False):
        engine = build_engine(args.state, cfg)
        bars = (
            load_csv(cfg["data_path"])
            if Path(cfg["data_path"]).exists()
            else None
        )
        if bars:
            _sync_account_broker(args.state, cfg, engine.adapter, bars=bars)
        else:
            sync_account_from_broker(args.state, cfg, engine.adapter)
    summary = account_summary(
        args.state, initial_capital=float(cfg["initial_capital"])
    )
    account = load_account(args.state)
    if args.json:
        print(json.dumps({"summary": summary, "account": account}, indent=2))
    else:
        print(
            f"account: fills={summary['fills']} trades={summary['trades']} "
            f"equity=${summary['equity']} cash=${summary['cash']} "
            f"net_pnl=${summary['net_pnl']} "
            f"total_return={summary['total_return_pct']}% "
            f"30d={summary['return_last_30d_pct']}% "
            f"sharpe={summary['sharpe']} max_dd={summary['max_drawdown_pct']}%"
        )
        for sym, pos in sorted((summary.get("positions") or {}).items()):
            print(
                f"  position {sym}: {pos['quantity']} @ {pos['avg_price']} "
                f"mark={pos['mark_price']} unrealized={pos['unrealized_pnl']}"
            )
    return 0


def cmd_order(args) -> int:
    return _locked_cycle(args.state, _cmd_order_locked, args)


def _cmd_order_locked(args) -> int:
    cfg = load_config(args.state)
    if args.order_type == "limit" and args.price is None:
        print("error: --price is required for --type limit")
        return 1
    if args.order_type == "market" and args.price is not None:
        print("error: --price is only valid for --type limit")
        return 1
    data_cfg = cfg.get("data", {}) or {}
    needs_data_gate = (
        Path(cfg["data_path"]).exists()
        or str(data_cfg.get("source", "synthetic")).lower() != "synthetic"
        or bool(data_cfg.get("refresh_enabled", False))
    )
    if needs_data_gate:
        prepared = prepare_data_for_cycle(args.state, cfg)
        bars = prepared["bars"]
    else:
        bars = None
    engine = build_engine(args.state, cfg)
    symbol = args.symbol or cfg.get("execution", {}).get("symbol", "BTCUSDT")
    used_mark = args.mark_price
    if hasattr(engine.adapter, "set_market_price"):
        mark = args.mark_price
        if mark is None and bars:
            mark = float(bars[-1].close)
        if mark is not None:
            engine.adapter.set_market_price(symbol, mark)
            used_mark = mark
    engine.start()
    result = engine.place_bracket(
        symbol=symbol,
        side=args.side,
        quantity=args.qty,
        entry_type=args.order_type,
        price=args.price,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        intent_key=args.intent_key,
    )
    sync_marks = {}
    if used_mark is not None:
        sync_marks[symbol] = float(used_mark)
    sync_account_from_broker(
        args.state,
        cfg,
        engine.adapter,
        ts=(bars[-1].ts.strftime("%Y-%m-%d %H:%M:%S") if bars else None),
        marks=sync_marks,
    )
    evaluate_risk(args.state, cfg)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        entry = result["entry"]
        print(
            f"order: status={result['status']} "
            f"filled={entry['filled_qty']}/{entry['quantity']} "
            f"entry={entry['client_order_id']} "
            f"protection={result['protection_status']}"
        )
        if entry.get("reject_reason"):
            print(f"  reject_reason: {entry['reject_reason']}")
        for key in ("stop_loss", "take_profit"):
            order = result.get(key)
            if order:
                print(
                    f"  {key}: {order['client_order_id']} "
                    f"status={order['status']} price={order['price']}"
                )
        for err in result.get("errors", []):
            print(f"  error: {err}")
    return 0 if result["ok"] else 1


def cmd_cancel(args) -> int:
    return _locked_cycle(args.state, _cmd_cancel_locked, args)


def _cmd_cancel_locked(args) -> int:
    cfg = load_config(args.state)
    engine = build_engine(args.state, cfg)
    engine.reconcile()
    order = engine.cancel_order(args.client_order_id)
    if args.json:
        print(json.dumps(order.to_dict(), indent=2))
    else:
        print(
            f"cancel: {order.client_order_id} status={order.status} "
            f"filled={order.filled_qty}/{order.quantity}"
        )
    return 0


def cmd_reconcile(args) -> int:
    return _locked_cycle(args.state, _cmd_reconcile_locked, args)


def _cmd_reconcile_locked(args) -> int:
    cfg = load_config(args.state)
    engine = build_engine(args.state, cfg)
    report = engine.reconcile()
    sync_account_from_broker(args.state, cfg, engine.adapter)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"reconcile: ok={report['ok']} positions={len(report['positions'])} "
            f"open_orders={len(report['open_orders'])} "
            f"discrepancies={len(report['discrepancies'])} "
            f"unprotected={len(report['unprotected_positions'])}"
        )
        for disc in report["discrepancies"]:
            print(f"  - {disc['type']}: {json.dumps(disc)}")
        for item in report["unprotected_positions"]:
            print(f"  - unprotected: {json.dumps(item)}")
    return 0


def cmd_advance(args) -> int:
    """Append synthetic future bars to the configured CSV (demo helper)."""
    with state_lock(args.state):
        reconcile_promotions(args.state)
        cfg = load_config(args.state)
        bars = load_csv(cfg["data_path"])
        extended = extend_synthetic(bars, args.bars, seed=args.seed)
        save_bars_csv(extended, cfg["data_path"])
    print(f"appended {args.bars} synthetic bars -> {cfg['data_path']} ({len(extended)} bars)")
    return 0


def cmd_memory(args) -> int:
    state_dir = args.state
    cfg = load_config(state_dir)
    bars = load_csv(cfg["data_path"])
    settled = []
    if args.settle:
        with state_lock(state_dir, force=args.force_unlock):
            reconcile_promotions(state_dir)
            settled = memory.settle_due(state_dir, bars, cfg, use_llm=args.llm)
    dataset = Path(cfg["data_path"]).name
    summary = memory.memory_summary(state_dir, dataset, latest_idx=len(bars) - 1)
    out = {
        "dataset": dataset,
        "decisions": summary["decisions"],
        "pending": summary["pending"],
        "settled": summary["settled"],
        "lessons": summary["lessons"],
        "newly_settled": [o["decision"] for o in settled],
        "recall": summary["recall"],
    }
    if args.json:
        out["entries"] = summary["entries"]
    print(json.dumps(out, indent=2))
    return 0


def cmd_status(args) -> int:
    p = state_paths(args.state)["promotion_intent"]
    if p.exists():
        intent = load_promotion_intent(args.state)
        if intent and intent.get("status") == "pending":
            with state_lock(args.state):
                reconcile_promotions(args.state)
    cfg = load_config(args.state)
    bars = load_csv(cfg["data_path"])
    baseline = load_baseline(args.state)
    rows = load_ledger(args.state)
    summary = ledger_summary(rows, float(cfg["initial_capital"]))
    exec_state = load_execution_state(args.state)
    open_exec_orders = [
        o for o in exec_state.get("orders", {}).values()
        if o.get("status") in ("open", "partially_filled")
    ]
    last_reconcile = exec_state.get("last_reconcile")
    promotion_intent = load_promotion_intent(args.state)
    out = {
        "state_dir": str(Path(args.state).resolve()),
        "mode": cfg["mode"],
        "version": cfg["version"],
        "params": cfg["params"],
        "goals": cfg["goals"],
        "costs": cfg["costs"],
        "data": {
            "path": cfg["data_path"],
            "bars": len(bars),
            "source": cfg.get("data", {}).get("source"),
            "symbol": cfg.get("data", {}).get("symbol"),
            "interval": cfg.get("data", {}).get("interval"),
            "refresh_enabled": cfg.get("data", {}).get("refresh_enabled"),
        },
        "venue": {
            "name": cfg.get("execution", {}).get("venue"),
            "market_type": cfg.get("execution", {}).get("market_type", "spot"),
            "allow_short": bool(cfg.get("params", {}).get("allow_short", False)),
            "funding_bps_per_day": cfg.get("execution", {}).get(
                "funding_bps_per_day", 0.0
            ),
        },
        "data_status": load_data_status(args.state),
        "security": security_audit(cfg),
        "ops": {"alerts_count": len(load_alerts(args.state))},
        "promotion": (
            {
                "status": promotion_intent.get("status"),
                "id": promotion_intent.get("id"),
                "review_no": promotion_intent.get("review_no"),
                "committed_at": promotion_intent.get("committed_at"),
            }
            if isinstance(promotion_intent, dict)
            else None
        ),
        "live": live_state_summary(args.state),
        "risk": risk_status(args.state, cfg),
        "account": account_summary(
            args.state, initial_capital=float(cfg["initial_capital"])
        ),
        "baseline": baseline,
        "ledger": summary,
        "execution": {
            "broker": cfg.get("execution", {}).get("broker", "paper"),
            "positions": exec_state.get("positions", {}),
            "balances": exec_state.get("balances", {}),
            "open_orders": len(open_exec_orders),
            "last_reconcile_at": (
                last_reconcile.get("reconciled_at")
                if isinstance(last_reconcile, dict)
                else None
            ),
        },
        "lock": lock_info(args.state),
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_mode(args) -> int:
    with state_lock(args.state):
        reconcile_promotions(args.state)
        cfg = set_mode(args.state, args.mode)
    if args.mode == "write":
        print(
            "mode set to write. The next `review` may change ONE parameter and update "
            "the baseline, then mode returns to read_only."
        )
    else:
        print("mode set to read_only. Reviews will propose but never write changes.")
    print(f"strategy version: {cfg['version']} | params: {json.dumps(cfg['params'])}")
    return 0


def cmd_review(args) -> int:
    try:
        res = run_review(args.state, use_llm=args.llm, force_unlock=args.force_unlock)
    except LockError as exc:
        print(f"error: {exc}")
        return 1
    print(f"review #{res['review_no']}: {res['decision']}")
    if res.get("risk", {}).get("halted"):
        print(
            "  risk: HALTED — "
            + ", ".join(
                str(r.get("type"))
                for r in res["risk"].get("reasons", [])
                if isinstance(r, dict)
            )
        )
    live = res.get("live_account")
    if live:
        print(
            f"  live account: fills={live.get('fills', 0)} "
            f"equity=${live.get('equity', 0)} net_pnl=${live.get('net_pnl', 0)} "
            f"30d={live.get('return_last_30d_pct', 0)}% "
            f"sharpe={live.get('sharpe', 0)} "
            f"max_dd={live.get('max_drawdown_pct', 0)}%"
        )
    if res.get("settled"):
        print(f"  settled: {[o['decision'] for o in res['settled']]}")
    if res.get("decision_id"):
        print(f"  decision recorded: {res['decision_id']} (memory)")
    cand = res.get("candidate")
    if cand:
        print(
            f"  candidate: {cand['variable']} {cand['old']} -> {cand['new']} | "
            f"val Sharpe {cand['validation'].get('sharpe')} | "
            f"test Sharpe {cand['test'].get('sharpe') if cand.get('test') else None} | "
            f"gate={'PASS' if cand['gate']['passed'] else 'FAIL'}"
        )
    print(f"  report: {res['report']}")
    return 0


def _one_cycle(
    state_dir,
    window: str,
    use_llm: bool,
    data_options=None,
    *,
    skip_data_gate: bool = False,
    now=None,
    fetch_fn=None,
) -> None:
    with state_lock(state_dir):
        reconcile_promotions(state_dir)
        _one_cycle_locked(
            state_dir,
            window,
            use_llm,
            data_options=data_options,
            skip_data_gate=skip_data_gate,
            now=now,
            fetch_fn=fetch_fn,
        )


def _one_cycle_locked(
    state_dir,
    window: str,
    use_llm: bool,
    data_options=None,
    *,
    skip_data_gate: bool = False,
    now=None,
    fetch_fn=None,
) -> None:
    cfg = load_config(state_dir)
    if data_options is not None:
        _apply_data_overrides(cfg, data_options)
    if skip_data_gate:
        bars = load_csv(cfg["data_path"])
    else:
        prepared = prepare_data_for_cycle(state_dir, cfg, now=now, fetch_fn=fetch_fn)
        bars = prepared["bars"]
        report = prepared["report"]
        if not report.get("skipped"):
            freshness = report.get("freshness") or {}
            print(
                f"data: ok={report.get('ok')} source={report.get('source')} "
                f"bars={len(bars)} fresh={freshness.get('fresh')} "
                f"added={report.get('added', 0)} "
                f"gaps={len(report.get('gaps', []))}"
            )
    engine = build_engine(state_dir, cfg, bars=bars)
    rep = engine.start()
    print(
        f"reconcile: ok={rep['ok']} positions={len(rep['positions'])} "
        f"open_orders={len(rep['open_orders'])} "
        f"discrepancies={len(rep['discrepancies'])}"
    )
    _sync_account_broker(state_dir, cfg, engine.adapter, bars=bars)
    broker_kind = str((cfg.get("execution") or {}).get("broker", "paper")).lower()
    machine = LivePositionStateMachine(state_dir, cfg, engine=engine)
    live_res = machine.advance(bars, now=now, bootstrap="latest")
    if broker_kind != "paper":
        _sync_account_broker(state_dir, cfg, engine.adapter, bars=bars)
    live_state = live_res["state"]
    pos = live_state.get("position")
    pos_str = (
        f"{pos['side']} {pos['units']} @ {pos['entry_price']}"
        if pos
        else "flat"
    )
    print(
        f"live: processed_bars={live_res['processed_bars']} "
        f"new_trades={live_res['new_trades']} "
        f"actions={live_res['actions'] or ['none']} "
        f"position={pos_str} equity={live_state.get('equity')} "
        f"open_orders={len(live_state.get('open_orders', []))} "
        f"last_bar={live_state.get('last_processed_bar_ts')}"
    )
    if live_res.get("processed_bars", 0) == 0:
        risk_now = evaluate_risk(state_dir, cfg, now=now)
    else:
        risk_now = live_res.get("risk") or risk_status(state_dir, cfg)
    print(
        f"risk: halted={risk_now.get('halted')} "
        f"reasons={[r.get('type') for r in risk_now.get('reasons', []) if isinstance(r, dict)]}"
    )
    rev = run_review(state_dir, use_llm=use_llm, under_lock=True)
    print(f"review #{rev['review_no']}: {rev['decision']} -> {rev['report']}")
    mon = run_monitor(state_dir, cfg, now=now)
    print(
        f"monitor: ok={mon['ok']} alerts={mon['alerts_count']} "
        f"checks={','.join(c.get('name','?') for c in mon.get('checks', []))}"
    )


def cmd_run(args) -> int:
    for i in range(args.cycles):
        try:
            _one_cycle(args.state, args.window, args.llm, data_options=args)
        except LockError as exc:
            _alert_lock_if_stuck(args.state)
            print(f"error: {exc}")
            return 1
        except (DataError, LiveStateError, ExecutionError, BrokerError) as exc:
            print(f"error: {exc}")
            return 1
        if args.sleep_seconds and i < args.cycles - 1:
            time.sleep(args.sleep_seconds)
    return 0


def cmd_serve(args) -> int:
    interval = float(args.interval_hours) * 3600.0
    cycle = 0
    startup_prepared = False
    try:
        with state_lock(args.state):
            reconcile_promotions(args.state)
            cfg = load_config(args.state)
            _apply_data_overrides(cfg, args)
            prepared = prepare_data_for_cycle(args.state, cfg)
            bars = prepared["bars"]
            report = prepared["report"]
            if not report.get("skipped"):
                freshness = report.get("freshness") or {}
                print(
                    f"startup data: ok={report.get('ok')} source={report.get('source')} "
                    f"bars={len(bars)} fresh={freshness.get('fresh')} "
                    f"added={report.get('added', 0)} "
                    f"gaps={len(report.get('gaps', []))}",
                    flush=True,
                )
            startup_prepared = True
            rep = build_engine(args.state, cfg, bars=bars).start()
            print(
                f"startup reconcile: ok={rep['ok']} positions={len(rep['positions'])} "
                f"open_orders={len(rep['open_orders'])} "
                f"discrepancies={len(rep['discrepancies'])}",
                flush=True,
            )
    except (ConfigError, DataError, LockError, ExecutionError, BrokerError) as exc:
        if isinstance(exc, LockError):
            _alert_lock_if_stuck(args.state)
        print(f"error: {exc}", flush=True)
        return 1
    try:
        while True:
            cycle += 1
            print(f"=== serve cycle {cycle} ===", flush=True)
            try:
                _one_cycle(
                    args.state,
                    args.window,
                    args.llm,
                    data_options=args,
                    skip_data_gate=(cycle == 1 and startup_prepared),
                )
            except LockError as exc:
                _alert_lock_if_stuck(args.state)
                print(f"cycle error: {exc}", flush=True)
            except DataError as exc:
                print(f"cycle error (data): {exc}", flush=True)
                if args.once:
                    return 1
            except (ExecutionError, BrokerError) as exc:
                print(f"cycle error (execution): {exc}", flush=True)
                if args.once:
                    return 1
            except LiveStateError as exc:
                print(f"error: {exc}", flush=True)
                return 1
            except ConfigError as exc:
                print(f"error: {exc}", flush=True)
                return 1
            if args.once:
                break
            print(f"sleeping {args.interval_hours}h ...", flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        print("serve stopped")
    return 0


def cmd_unlock(args) -> int:
    p = state_paths(args.state)["lock"]
    if p.exists():
        if args.force:
            p.unlink(missing_ok=True)
            print("lock cleared")
        else:
            print(f"lock held: {lock_info(args.state)} (use --force to clear)")
            return 1
    else:
        print("no lock present")
    return 0


def cmd_report(args) -> int:
    reviews_dir = state_paths(args.state)["reviews"]
    files = sorted(reviews_dir.glob("*-review-*.md"))
    if not files:
        print("no reviews yet")
        return 1
    if args.last or int(args.number) == 0:
        target = files[-1]
    else:
        number = int(args.number)
        if not 1 <= number <= len(files):
            print(f"error: review #{number} not found ({len(files)} available)")
            return 1
        target = files[number - 1]
    print(target.read_text())
    return 0


def cmd_wallet(args) -> int:
    address = args.address or os.environ.get("KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS")
    if not address:
        print("error: wallet address required (positional or KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS)")
        return 1
    result = analyze_wallet(
        address,
        days=args.days,
        max_fills=args.max_fills,
        network=args.network,
        include_twap=not args.no_twap,
        refresh=args.refresh,
        cache_dir=args.cache_dir,
        out_dir=args.out,
        timing=not args.no_timing,
        timing_days=args.timing_days,
        max_coins=args.max_coins,
        latency=not args.no_latency,
        latency_days=args.latency_days,
        fee_bps=args.fee_bps,
        log=(None if args.quiet else (lambda msg: print(msg, file=sys.stderr))),
    )
    if args.json:
        print(json.dumps(result["metrics"], indent=2, default=str))
    else:
        print(result["report"])
        print(f"saved: {result['paths']['report']} · {result['paths']['metrics']} · {result['paths']['charts']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kestrel",
        description="Kestrel, a self-improving trading agent: strategy config, ledger, weekly review, "
        "single-variable improvement, frozen baseline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create state, generate demo data (or use --data), set baseline")
    _add_state(p)
    p.add_argument("--data", help="CSV file with timestamp,open,high,low,close,volume")
    p.add_argument("--bars", type=int, default=2600, help="synthetic bars (default 2600)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--capital", type=float, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--tiny",
        action="store_true",
        help="start with tiny capital ($100) and tight risk caps",
    )
    p.add_argument(
        "--ip-allowlist",
        help="comma-separated CIDRs allowed for API/control IP allowlist",
    )
    p.add_argument(
        "--api-key-source",
        choices=["env", "keychain"],
        help="where API keys live (never in config)",
    )
    p.add_argument("--source", choices=["synthetic", "file", "binance", "coinbase", "hyperliquid"])
    p.add_argument(
        "--venue",
        choices=sorted(VENUE_FEE_SCHEDULES),
        help="venue fee/market profile (default retail_conservative)",
    )
    p.add_argument(
        "--allow-short",
        action="store_true",
        help="enable shorting (futures/margin venues only)",
    )
    p.add_argument("--symbol", help="live data symbol (default BTCUSDT)")
    p.add_argument("--interval", help="live data interval (default 1d)")
    p.add_argument("--refresh", action="store_true", help="enable scheduled live data refresh")
    p.add_argument(
        "--max-staleness-bars",
        type=float,
        help="fail closed when the latest closed bar is older than this many bars",
    )
    p.add_argument(
        "--hyperliquid-network",
        choices=["mainnet", "testnet"],
        help="Hyperliquid network for venue=hyperliquid (default testnet)",
    )
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("fetch", help="fetch closed public klines to CSV")
    p.add_argument("symbol", nargs="?", default="BTCUSDT")
    p.add_argument("--interval", default="1d")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--out", default="data/fetched.csv")
    p.add_argument("--source", choices=["auto", "binance", "coinbase", "hyperliquid"], default="auto")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("refresh", help="refresh state CSV from live exchange data")
    _add_state(p)
    _add_data_options(p, allow_refresh_flag=False)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_refresh)

    p = sub.add_parser("account", help="show continuous fill-based account P&L/metrics")
    _add_state(p)
    p.add_argument("--sync", action="store_true", help="ingest pending broker fills first")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_account)

    p = sub.add_parser(
        "security-check", help="audit secret handling, trade-only permissions, IP allowlist, launch caps"
    )
    _add_state(p)
    p.add_argument(
        "--require-keys",
        action="store_true",
        help="also require API credentials in the configured secret source",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_security_check)

    p = sub.add_parser(
        "monitor", help="check stale data, stuck lock, drawdown breach, and order errors; emit alerts"
    )
    _add_state(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser(
        "carry-register",
        help="freeze a delta-neutral funding-carry paper challenger + PREREG.json",
    )
    _add_state(p)
    p.add_argument("--challenger", default="state-carry")
    p.add_argument("--name", default="carry-dn")
    p.add_argument("--arm", default="dn_always")
    p.add_argument("--funding", help="daily funding CSV (default data/funding_<symbol>.csv)")
    p.add_argument("--lookback", type=int, default=7)
    p.add_argument("--funding-multiple", type=float, default=1.0)
    p.add_argument("--start-date", help="first tracked funding day (default: last day in CSV)")
    p.set_defaults(func=cmd_carry_register)

    p = sub.add_parser(
        "carry", help="advance + report the funding-carry paper challenger"
    )
    _add_state(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_carry)

    p = sub.add_parser("alerts", help="show persisted alerts")
    _add_state(p)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_alerts)

    p = sub.add_parser("halt", help="set the manual kill-switch halt flag")
    _add_state(p)
    p.add_argument("--reason", default="manual halt")
    p.set_defaults(func=cmd_halt)

    p = sub.add_parser("resume", help="clear manual and auto risk halts")
    _add_state(p)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("risk", help="evaluate and show risk limits / kill-switch status")
    _add_state(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_risk)

    p = sub.add_parser("live", help="advance the live position state machine on closed bars")
    _add_state(p)
    p.add_argument("--bootstrap", choices=["latest", "all"], default="latest")
    _add_data_options(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("position", help="show persisted live position/open orders/equity")
    _add_state(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_position)

    p = sub.add_parser(
        "edge-register",
        help="freeze a paper challenger (fitted edge gate) and write PREREG.json",
    )
    _add_state(p)
    p.add_argument("--challenger", default="state-challenger")
    p.add_argument("--name", default="edge-h20-2x")
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--multiple", type=float, default=2.0)
    p.add_argument("--data", help="bars CSV to snapshot (default: champion data_path)")
    p.add_argument("--symbol", help="market for the challenger, e.g. ETH (default: champion symbol)")
    p.set_defaults(func=cmd_edge_register)
    p = sub.add_parser(
        "edge", help="walk-forward test of the calibrated edge gate vs gate-off"
    )
    _add_state(p)
    p.add_argument("--horizon", type=int, default=10, help="forward return horizon in bars")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_edge)
    p = sub.add_parser(
        "research",
        help="read-only walk-forward, multi-asset, cost-stress, and block-bootstrap pipeline",
    )
    _add_state(p)
    p.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="repeatable NAME=PATH (or PATH) CSV; defaults to state data_path",
    )
    p.add_argument("--horizon", type=int, default=20, help="forward return horizon in bars")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--cost-multiples", default="1,1.5,2", help="comma-separated cost stress multiples")
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_research)
    p = sub.add_parser(
        "regime",
        help="read-only regime-conditioned trend test (realized-vol terciles, zero leakage)",
    )
    _add_state(p)
    p.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="repeatable NAME=PATH (or PATH) CSV; defaults to state data_path",
    )
    p.add_argument("--vol-window", type=int, default=20, help="realized-vol lookback in bars")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--cost-multiples", default="1,1.5,2", help="comma-separated cost stress multiples")
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_regime)
    p = sub.add_parser(
        "funding-fetch",
        help="fetch Hyperliquid funding history into daily funding CSVs",
    )
    p.add_argument("--symbols", default="BTC", help="comma-separated coins, e.g. BTC,ETH,SOL")
    p.add_argument("--start", default="2023-01-01", help="start date YYYY-MM-DD (UTC)")
    p.add_argument("--end", default=None, help="end date YYYY-MM-DD (UTC); default now")
    p.add_argument("--out-dir", default="data", help="output directory")
    p.set_defaults(func=cmd_funding_fetch)
    p = sub.add_parser(
        "funding",
        help="read-only funding-carry test (walk-forward, cost stress, bootstrap)",
    )
    _add_state(p)
    p.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="repeatable NAME=BARS_CSV,FUNDING_CSV; defaults to state data_path + data/funding_<symbol>.csv",
    )
    p.add_argument("--lookback", type=int, default=7, help="trailing funding mean lookback in days")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--cost-multiples", default="1,1.5,2", help="comma-separated spread cost multiples")
    p.add_argument("--funding-multiple", type=float, default=1.0, help="scale funding income (stress)")
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_funding)
    p = sub.add_parser("drift", help="read-only drift check of the frozen edge model")
    _add_state(p)
    p.add_argument("--data", default=None, help="CSV path; defaults to state data_path")
    p.add_argument("--window", type=int, default=120, help="block size in bars")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_drift)
    p = sub.add_parser("backtest", help="backtest current strategy params")
    _add_state(p)
    p.add_argument("--window", default="all", choices=["all", "train", "validation", "test"])
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("paper", help="run paper trading on a window and append to the ledger")
    _add_state(p)
    p.add_argument("--window", default="test", choices=["all", "train", "validation", "test"])
    p.set_defaults(func=cmd_paper)

    p = sub.add_parser("order", help="place a bracket order (entry + stop-loss + take-profit)")
    _add_state(p)
    p.add_argument("side", choices=["buy", "sell"])
    p.add_argument("--symbol", help="instrument symbol (default: execution.symbol)")
    p.add_argument("--qty", type=float, required=True)
    p.add_argument("--type", dest="order_type", default="market", choices=["market", "limit"])
    p.add_argument("--price", type=float, help="limit price (required for --type limit)")
    p.add_argument("--stop-loss", type=float)
    p.add_argument("--take-profit", type=float)
    p.add_argument("--intent-key", help="idempotency key; reuse it to retry the same bracket")
    p.add_argument("--mark-price", type=float, help="override paper broker mark price")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_order)

    p = sub.add_parser("cancel", help="cancel an order by client order id")
    _add_state(p)
    p.add_argument("client_order_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("reconcile", help="reconcile broker positions/balances/orders with local state")
    _add_state(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_reconcile)

    p = sub.add_parser("advance", help="append synthetic future bars (demo helper)")
    _add_state(p)
    p.add_argument("--bars", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_advance)

    p = sub.add_parser("memory", help="decisions/outcomes/lessons; --settle to settle due decisions")
    _add_state(p)
    p.add_argument("--settle", action="store_true")
    p.add_argument("--llm", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--force-unlock", action="store_true")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("status", help="show config, baseline, ledger, lock")
    _add_state(p)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("mode", help="set read_only (default) or write mode")
    _add_state(p)
    p.add_argument("mode", choices=["read_only", "write"])
    p.set_defaults(func=cmd_mode)

    p = sub.add_parser("review", help="run weekly reflection (single-writer lock)")
    _add_state(p)
    p.add_argument("--llm", action="store_true", help="add optional OpenAI-compatible narrative")
    p.add_argument("--force-unlock", action="store_true")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("run", help="paper + review cycles (local demo)")
    _add_state(p)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--window", default="test", choices=["all", "train", "validation", "test"])
    p.add_argument("--llm", action="store_true")
    p.add_argument("--sleep-seconds", type=float, default=0.0)
    _add_data_options(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("serve", help="24/7 loop: refresh data, paper + review, then sleep")
    _add_state(p)
    p.add_argument("--interval-hours", type=float, default=24.0)
    p.add_argument("--window", default="test", choices=["all", "train", "validation", "test"])
    p.add_argument("--llm", action="store_true")
    p.add_argument("--once", action="store_true", help="run one cycle then exit")
    _add_data_options(p)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("unlock", help="inspect/clear stale review lock")
    _add_state(p)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_unlock)

    p = sub.add_parser("report", help="print a review report (latest by default)")
    _add_state(p)
    p.add_argument("--last", action="store_true", default=False)
    p.add_argument("--number", type=int, default=0)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser(
        "wallet",
        help="forensic analysis of a Hyperliquid wallet (skill vs luck, fees, timing, latency)",
    )
    p.add_argument("address", nargs="?", help="wallet address (default: KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS)")
    p.add_argument("--days", type=int, default=90, help="lookback days, 0 = all history (default 90)")
    p.add_argument("--max-fills", type=int, default=30000, help="cap fills to most recent N, 0 = unlimited")
    p.add_argument("--network", choices=["mainnet", "testnet"], default="mainnet")
    p.add_argument("--refresh", action="store_true", help="ignore cached API data")
    p.add_argument("--cache-dir", default="data/wallet_cache", help="cache directory")
    p.add_argument("--out", default=None, help="report directory (default reports/<address>)")
    p.add_argument("--fee-bps", type=float, default=0.0, help="hypothetical extra fee bps for sensitivity")
    p.add_argument("--no-twap", action="store_true", help="exclude TWAP slice fills")
    p.add_argument("--no-timing", action="store_true", help="skip entry timing vs prior price move")
    p.add_argument("--timing-days", type=int, default=30, help="recent days of entries for entry timing")
    p.add_argument("--max-coins", type=int, default=8, help="max coins for entry timing candles")
    p.add_argument("--no-latency", action="store_true", help="skip Binance 1s latency alignment")
    p.add_argument("--latency-days", type=int, default=3, help="recent days of entries for latency alignment")
    p.add_argument("--quiet", action="store_true", help="suppress progress logs")
    p.add_argument("--json", action="store_true", help="print machine-readable metrics JSON")
    p.set_defaults(func=cmd_wallet)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except LockError as exc:
        state_dir = getattr(args, "state", None)
        if state_dir:
            _alert_lock_if_stuck(state_dir)
        print(f"error: {exc}")
        return 1
    except (
        ConfigError,
        FileNotFoundError,
        ValueError,
        BrokerError,
        ExecutionError,
        DataError,
        LiveStateError,
        AccountError,
        RiskError,
        WalletError,
    ) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
