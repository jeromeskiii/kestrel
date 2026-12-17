from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import memory
from .config import (
    ConfigError,
    LockError,
    PARAM_GRID,
    init_state,
    load_baseline,
    load_config,
    lock_info,
    save_baseline,
    set_mode,
    state_lock,
    state_paths,
)
from .data import (
    extend_synthetic,
    fetch_ohlcv,
    generate_synthetic,
    load_csv,
    save_bars_csv,
    split_indices,
)
from .ledger import append_trades, ledger_summary, load_ledger
from .review import backtest_window, compute_baseline, run_review


def _add_state(p: argparse.ArgumentParser) -> None:
    p.add_argument("--state", default="state", help="state directory (default: state)")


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

    cfg = init_state(
        state_dir, data_path, initial_capital=args.capital, force=args.force
    )
    baseline = compute_baseline(cfg, bars)
    save_baseline(state_dir, baseline)

    print("Initialized self-improving trading agent.")
    print(f"  state:      {paths['state'].resolve()}")
    print(f"  data:       {cfg['data_path']} ({len(bars)} bars)")
    print(f"  mode:       {cfg['mode']} (manual gate before any strategy write)")
    print(f"  goals:      {json.dumps(cfg['goals'])}")
    print(f"  params:     {json.dumps(cfg['params'])}")
    print(f"  baseline validation: {json.dumps(baseline['validation']['metrics'])}")
    print(f"  baseline test:       {json.dumps(baseline['test']['metrics'])}")
    print("\nNext: `python -m kestrel paper`, then `python -m kestrel review`.")
    return 0


def cmd_fetch(args) -> int:
    try:
        bars = fetch_ohlcv(args.symbol, args.interval, args.limit)
    except Exception as exc:  # noqa: BLE001
        print(f"fetch failed: {exc}")
        return 1
    save_bars_csv(bars, args.out)
    print(f"fetched {len(bars)} bars ({args.symbol} {args.interval}) -> {args.out}")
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


def cmd_paper(args) -> int:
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


def cmd_advance(args) -> int:
    """Append synthetic future bars to the configured CSV (demo helper)."""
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
    cfg = load_config(args.state)
    bars = load_csv(cfg["data_path"])
    baseline = load_baseline(args.state)
    rows = load_ledger(args.state)
    summary = ledger_summary(rows, float(cfg["initial_capital"]))
    out = {
        "state_dir": str(Path(args.state).resolve()),
        "mode": cfg["mode"],
        "version": cfg["version"],
        "params": cfg["params"],
        "goals": cfg["goals"],
        "costs": cfg["costs"],
        "data": {"path": cfg["data_path"], "bars": len(bars)},
        "baseline": baseline,
        "ledger": summary,
        "lock": lock_info(args.state),
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_mode(args) -> int:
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


def _one_cycle(state_dir, window: str, use_llm: bool) -> None:
    cfg = load_config(state_dir)
    bars = load_csv(cfg["data_path"])
    res = backtest_window(cfg, bars, window)
    new_count = append_trades(state_dir, res.trades)
    rows = load_ledger(state_dir)
    summary = ledger_summary(rows, float(cfg["initial_capital"]))
    print(
        f"paper: window={window} new_trades={new_count} ledger_trades={summary['trades']} "
        f"net_pnl={summary['net_pnl']}"
    )
    rev = run_review(state_dir, use_llm=use_llm)
    print(f"review #{rev['review_no']}: {rev['decision']} -> {rev['report']}")


def cmd_run(args) -> int:
    for i in range(args.cycles):
        try:
            _one_cycle(args.state, args.window, args.llm)
        except LockError as exc:
            print(f"error: {exc}")
            return 1
        if args.sleep_seconds and i < args.cycles - 1:
            time.sleep(args.sleep_seconds)
    return 0


def cmd_serve(args) -> int:
    interval = float(args.interval_hours) * 3600.0
    cycle = 0
    try:
        while True:
            cycle += 1
            print(f"=== serve cycle {cycle} ===", flush=True)
            try:
                _one_cycle(args.state, args.window, args.llm)
            except LockError as exc:
                print(f"cycle error: {exc}", flush=True)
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
    p.add_argument("--capital", type=float, default=10000.0)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("fetch", help="fetch public Binance klines to CSV")
    p.add_argument("symbol", nargs="?", default="BTCUSDT")
    p.add_argument("--interval", default="1d")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--out", default="data/fetched.csv")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("backtest", help="backtest current strategy params")
    _add_state(p)
    p.add_argument("--window", default="all", choices=["all", "train", "validation", "test"])
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("paper", help="run paper trading on a window and append to the ledger")
    _add_state(p)
    p.add_argument("--window", default="test", choices=["all", "train", "validation", "test"])
    p.set_defaults(func=cmd_paper)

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
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("serve", help="24/7 loop: paper + review, then sleep")
    _add_state(p)
    p.add_argument("--interval-hours", type=float, default=24.0)
    p.add_argument("--window", default="test", choices=["all", "train", "validation", "test"])
    p.add_argument("--llm", action="store_true")
    p.add_argument("--once", action="store_true", help="run one cycle then exit")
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

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, LockError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
