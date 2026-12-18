from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import llm, memory
from .account import account_summary
from .backtest import VOL_LOOKBACK_BARS, run_backtest
from .config import (
    PARAM_GRID,
    ConfigError,
    load_baseline,
    load_config,
    save_baseline,
    save_config,
    state_lock,
    state_paths,
    utc_now,
)
from .data import load_csv, split_indices
from .promotion import reconcile_promotions, start_promotion
from .risk import evaluate_risk
from .security import validate_key_safety
from .venue import (
    funding_bps_per_day,
    market_type,
    short_allowed,
    validate_market_config,
)


def window_indices(n: int, window: str) -> tuple[int, int]:
    windows = split_indices(n)
    if window not in windows:
        raise ConfigError(f"unknown window {window!r}; choose from {sorted(windows)}")
    return windows[window]


def backtest_window(cfg: dict, bars, window: str = "all"):
    validate_market_config(cfg)
    start, end = window_indices(len(bars), window)
    return run_backtest(
        bars,
        cfg["params"],
        cfg["costs"],
        start_idx=start,
        end_idx=end,
        initial_capital=cfg["initial_capital"],
        funding_bps_per_day=funding_bps_per_day(cfg),
    )


def compute_baseline(cfg: dict, bars) -> dict:
    out = {
        "created_at": utc_now(),
        "version": cfg["version"],
        "params": dict(cfg["params"]),
    }
    for win in ("validation", "test"):
        res = backtest_window(cfg, bars, win)
        out[win] = {"metrics": res.metrics}
    return out


def ensure_baseline(state_dir, cfg: dict, bars) -> dict:
    baseline = load_baseline(state_dir)
    fresh = (
        baseline
        and baseline.get("version") == cfg["version"]
        and baseline.get("params") == cfg["params"]
    )
    current = compute_baseline(cfg, bars)
    if fresh and baseline.get("created_at"):
        current["created_at"] = baseline["created_at"]
    baseline = current
    save_baseline(state_dir, baseline)
    return baseline


def goal_checks(metrics: dict, goals: dict) -> list[dict]:
    checks = []
    checks.append(
        {
            "name": "30d return",
            "target": f">= {goals['target_return_pct_30d']}%",
            "actual": f"{metrics.get('return_last_30d_pct', 0.0)}%",
            "passed": metrics.get("return_last_30d_pct", 0.0) >= goals["target_return_pct_30d"],
        }
    )
    checks.append(
        {
            "name": "Sharpe",
            "target": f">= {goals['min_sharpe']}",
            "actual": f"{metrics.get('sharpe', 0.0)}",
            "passed": metrics.get("sharpe", 0.0) >= goals["min_sharpe"],
        }
    )
    checks.append(
        {
            "name": "Max drawdown",
            "target": f"<= {goals['max_drawdown_pct']}%",
            "actual": f"{metrics.get('max_drawdown_pct', 0.0)}%",
            "passed": metrics.get("max_drawdown_pct", 0.0) <= goals["max_drawdown_pct"],
        }
    )
    checks.append(
        {
            "name": "Failure floor",
            "target": f"> {goals['failure_floor_pct']}%",
            "actual": f"{metrics.get('total_return_pct', 0.0)}%",
            "passed": metrics.get("total_return_pct", 0.0) > goals["failure_floor_pct"],
        }
    )
    return checks


def valid_params(params: dict) -> bool:
    try:
        if int(params["fast_ma"]) < 1 or int(params["fast_ma"]) >= int(params["slow_ma"]):
            return False
        if float(params["stop_loss_pct"]) <= 0.0 or float(params["take_profit_pct"]) <= 0.0:
            return False
        if not (0.0 < float(params["position_size_pct"]) <= 1.0):
            return False
        if float(params["min_momentum_pct"]) < 0.0:
            return False
        if float(params.get("vol_target_pct", 0.0)) < 0.0:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def build_candidates(params: dict, *, allow_short_allowed: bool = True) -> list[dict]:
    """Every candidate changes exactly ONE variable from the current params."""
    out = []
    for name, options in PARAM_GRID.items():
        for opt in options:
            if opt == params.get(name):
                continue
            if name == "allow_short" and opt is True and not allow_short_allowed:
                continue
            cand = dict(params)
            cand[name] = opt
            if valid_params(cand):
                out.append(
                    {
                        "variable": name,
                        "old": params.get(name),
                        "new": opt,
                        "params": cand,
                    }
                )
    return out


def select_candidate(cfg: dict, bars, base_val: dict, base_test: dict) -> dict:
    goals = cfg["goals"]
    base_sharpe = float(base_val.get("sharpe", 0.0))
    pct = float(goals.get("min_sharpe_improvement_pct", 10.0)) / 100.0
    min_improvement = max(0.05, abs(base_sharpe) * pct)

    val_start, val_end = window_indices(len(bars), "validation")
    scored = []
    funding = funding_bps_per_day(cfg)
    for cand in build_candidates(
        cfg["params"], allow_short_allowed=short_allowed(cfg)
    ):
        res = run_backtest(
            bars,
            cand["params"],
            cfg["costs"],
            start_idx=val_start,
            end_idx=val_end,
            initial_capital=cfg["initial_capital"],
            funding_bps_per_day=funding,
        )
        cand = dict(cand)
        cand["validation"] = res.metrics
        scored.append(cand)

    min_trades = int(goals.get("min_trades_for_review", 5))
    max_dd = float(goals.get("max_drawdown_pct", 20.0))
    eligible = []
    for cand in scored:
        m = cand["validation"]
        if m.get("trades", 0) < min_trades:
            continue
        if m.get("max_drawdown_pct", 0.0) > max_dd:
            continue
        if m.get("sharpe", 0.0) < base_sharpe + min_improvement - 1e-9:
            continue
        eligible.append(cand)

    eligible.sort(
        key=lambda c: (
            c["validation"].get("sharpe", 0.0),
            c["validation"].get("total_return_pct", 0.0),
        ),
        reverse=True,
    )

    runner_up = None
    if len(eligible) > 1:
        ru = eligible[1]
        runner_up = {
            "variable": ru["variable"],
            "old": ru["old"],
            "new": ru["new"],
            "validation": ru["validation"],
        }

    if not eligible:
        best = None
        if scored:
            best = max(
                scored,
                key=lambda c: (
                    c["validation"].get("sharpe", 0.0),
                    c["validation"].get("total_return_pct", 0.0),
                ),
            )
        return {
            "status": "no_candidate",
            "candidate": None,
            "best_considered": best,
            "runner_up": None,
            "candidates_evaluated": len(scored),
            "min_improvement_required": round(min_improvement, 3),
        }

    chosen = eligible[0]
    test_start, test_end = window_indices(len(bars), "test")
    test_res = run_backtest(
        bars,
        chosen["params"],
        cfg["costs"],
        start_idx=test_start,
        end_idx=test_end,
        initial_capital=cfg["initial_capital"],
        funding_bps_per_day=funding,
    )
    chosen["test"] = test_res.metrics

    slack = float(goals.get("oos_gate_sharpe_slack", 0.10))
    dd_slack = float(goals.get("oos_gate_max_dd_slack_pct", 5.0))
    test_sharpe = float(test_res.metrics.get("sharpe", 0.0))
    base_test_sharpe = float(base_test.get("sharpe", 0.0))
    test_dd = float(test_res.metrics.get("max_drawdown_pct", 0.0))
    base_test_dd = float(base_test.get("max_drawdown_pct", 0.0))
    gate_ok = (test_sharpe >= base_test_sharpe - slack) and (
        test_dd <= base_test_dd + dd_slack
    )
    chosen["gate"] = {
        "passed": gate_ok,
        "detail": (
            f"test Sharpe {test_sharpe} vs baseline {base_test_sharpe} (slack {slack}); "
            f"test maxDD {test_dd}% vs baseline {base_test_dd}% (slack {dd_slack}%)"
        ),
    }
    return {
        "status": "candidate" if gate_ok else "gate_failed",
        "candidate": chosen,
        "best_considered": chosen,
        "runner_up": runner_up,
        "candidates_evaluated": len(scored),
        "min_improvement_required": round(min_improvement, 3),
    }


def make_thesis(cand: dict, base_val: dict, goals: dict) -> str:
    m = cand["validation"]
    return (
        f"Changing `{cand['variable']}` {cand['old']} -> {cand['new']} should raise validation "
        f"Sharpe from {base_val.get('sharpe', 0.0)} to {m.get('sharpe', 0.0)} while keeping max "
        f"drawdown {m.get('max_drawdown_pct', 0.0)}% (goal <= {goals.get('max_drawdown_pct')}%), "
        f"based on {m.get('trades', 0)} validation trades."
    )


def make_falsifier(cand: dict, base_test: dict, goals: dict) -> str:
    obs = int(goals.get("observation_bars", 21))
    slack = goals.get("oos_gate_sharpe_slack", 0.10)
    return (
        f"Falsified if, over the next {obs} bars, the new params return less than the old params "
        f"(counterfactual) or buy-and-hold, or if test Sharpe drops more than {slack} below the "
        f"baseline ({base_test.get('sharpe', 0.0)})."
    )


def bear_case(selection: dict, base_val: dict, base_test: dict, goals: dict) -> list[str]:
    """Deterministic devil's advocate / pre-mortem before promoting a change."""
    cand = selection.get("candidate")
    if not cand:
        return []
    m = cand["validation"]
    n_eval = selection.get("candidates_evaluated", 0)
    obs = int(goals.get("observation_bars", 21))
    bullets = [
        (
            f"Pre-mortem: if this fails over the next {obs} bars, the likeliest cause is that the "
            f"validation gain was noise from {m.get('trades', 0)} trades after screening "
            f"{n_eval} candidates (multiple-comparisons risk)."
        )
    ]
    if m.get("trades", 0) <= base_val.get("trades", 0):
        bullets.append(
            f"Sample shrinks: candidate trades {m.get('trades')} vs baseline {base_val.get('trades')}; "
            "a higher Sharpe on fewer trades is fragile."
        )
    test = cand.get("test") or {}
    if test:
        bullets.append(
            f"Holdout check: test Sharpe {test.get('sharpe')} vs baseline "
            f"{base_test.get('sharpe')}; the fixed test window is reused each cycle, so repeated "
            "promotions can still leak holdout information."
        )
    runner_up = selection.get("runner_up")
    if runner_up:
        delta = float(m.get("sharpe", 0.0)) - float(
            runner_up["validation"].get("sharpe", 0.0)
        )
        if delta < 0.05:
            bullets.append(
                f"Low margin: runner-up `{runner_up['variable']}` {runner_up['old']} -> "
                f"{runner_up['new']} is within {delta:.3f} Sharpe; the chosen variable may not be robust."
            )
    if cand["variable"] == "vol_target_pct":
        bullets.append(
            "Volatility targeting: size = vol target / trailing realized volatility "
            f"({VOL_LOOKBACK_BARS}-bar lookback), capped at position_size_pct; sizing lags "
            "regime shifts and adds estimation noise."
        )
    bullets.append(
        "Regime risk: validation and test are fixed historical slices; the edge may be specific to them."
    )
    return bullets


def _fmt_metrics(m: dict) -> str:
    pf = m.get("profit_factor")
    dd_dates = ""
    if m.get("max_drawdown_peak_date"):
        rec = "yes" if m.get("max_drawdown_recovered", True) else "no"
        dd_dates = (
            f" ({m.get('max_drawdown_peak_date')} -> {m.get('max_drawdown_trough_date')}, "
            f"recovered: {rec})"
        )
    return (
        f"- Return: {m.get('total_return_pct', 0.0)}% | 30d: {m.get('return_last_30d_pct', 0.0)}% "
        f"| Sharpe: {m.get('sharpe', 0.0)} | Sortino: {m.get('sortino', 0.0)} "
        f"| Calmar: {m.get('calmar', 0.0)} | AnnVol: {m.get('ann_volatility_pct', 0.0)}% "
        f"| VolDrag: {m.get('volatility_drag_pct', 0.0)}% "
        f"| Max DD: {m.get('max_drawdown_pct', 0.0)}%{dd_dates} "
        f"| VaR95: {m.get('var_95_pct', 0.0)}% | ES95: {m.get('expected_shortfall_pct', 0.0)}% "
        f"| Trades: {m.get('trades', 0)} | Win rate: {m.get('win_rate_pct', 0.0)}% "
        f"| Profit factor: {pf if pf is not None else 'n/a'} | Fees: ${m.get('total_fees', 0.0)} "
        f"| Funding: ${m.get('total_funding', 0.0)}"
    )


def _deterministic_reflection(checks, selection, decision_entry=None) -> str:
    failed = [c["name"] for c in checks if not c["passed"]]
    status = selection["status"]
    cand = selection.get("candidate")
    if status == "no_candidate":
        head = "No single-variable change beat the required validation Sharpe improvement."
        tail = "Keep collecting live account results and revisit next cycle rather than forcing a change."
    elif status == "gate_failed":
        head = (
            f"Candidate `{cand['variable']}` {cand['old']} -> {cand['new']} improved validation "
            "but failed the out-of-sample test gate."
        )
        tail = "Hold the current baseline; do not promote an in-sample-only improvement."
    else:
        head = (
            f"Proposed single-variable change `{cand['variable']}` {cand['old']} -> {cand['new']}: "
            f"validation Sharpe {cand['validation'].get('sharpe', 0.0)} vs baseline. "
            f"OOS gate passed."
        )
        tail = (
            "Only one variable changes, so attribution stays clean; lock it in as the new baseline "
            "only in write mode."
        )
        if decision_entry:
            tail += (
                f" Decision {decision_entry['id']} recorded before outcome; lesson due after "
                f"{decision_entry['observation_bars']} bars."
            )
    goals_line = (
        "All numeric goals passed on the live account."
        if not failed
        else "Goals missed on the live account: " + ", ".join(failed) + "."
    )
    return f"- {head}\n- {goals_line}\n- {tail}"


def _build_report(
    review_no: int,
    cfg: dict,
    baseline: dict,
    account: dict,
    risk: dict | None,
    checks: list[dict],
    selection: dict,
    bear: list[str],
    decision: str,
    llm_text: str | None,
    recall: str,
    settled: list[dict],
    decision_entry: dict | None,
) -> str:
    now = datetime.now(timezone.utc)
    goals = cfg["goals"]
    lines = [
        f"# Weekly Review #{review_no}",
        "",
        f"- Generated: {now.strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Mode: `{cfg['mode']}` | Strategy version: {cfg['version']}",
        f"- Decision: **{decision}**",
        f"- Conditioning: data=`{cfg['data_path']}` | venue="
        f"{cfg.get('execution', {}).get('venue', 'n/a')} market="
        f"{market_type(cfg)} allow_short={bool(cfg['params'].get('allow_short', False))} "
        f"funding={funding_bps_per_day(cfg)} bps/day | costs: fee "
        f"{cfg['costs']['fee_bps']} bps/side, slippage "
        f"{cfg['costs']['slippage_bps']} bps/side",
        "",
        "## 1. Numeric goals vs live account",
        "",
    ]
    for c in checks:
        mark = "PASS" if c["passed"] else "MISS"
        lines.append(f"- [{mark}] {c['name']}: target {c['target']}, actual {c['actual']}")
    lines += [
        "",
        "## 2. Live account ledger (fill-based, continuous)",
        "",
        f"- Fills: {account.get('fills', 0)} | Trades: {account.get('trades', 0)} "
        f"| Equity: ${account.get('equity', 0)} | Net P&L: ${account.get('net_pnl', 0)} "
        f"| Total return: {account.get('total_return_pct', 0)}% "
        f"| Last 30d: {account.get('return_last_30d_pct', 0)}% "
        f"| Sharpe: {account.get('sharpe', 0)} "
        f"| Max DD: {account.get('max_drawdown_pct', 0)}% "
        f"| Win rate: {account.get('win_rate_pct', 0)}% "
        f"| Profit factor: {account.get('profit_factor')} "
        f"| Fees: ${account.get('total_fees', 0)} "
        f"| Funding: ${account.get('total_funding', 0)}",
        f"- Cash: ${account.get('cash', 0)} | Realized: ${account.get('realized_pnl', 0)} "
        f"| Unrealized: ${account.get('unrealized_pnl', 0)} "
        f"| Positions: {len(account.get('positions') or {})}",
        (
            "- Risk kill switch: HALTED — "
            + ("; ".join(
                f"{r.get('type')}: {r.get('detail', '')}"
                for r in (risk.get("reasons") or [])
                if isinstance(r, dict)
            ) or "engaged")
            if risk and risk.get("halted")
            else "- Risk kill switch: clear"
        ),
        "",
        "## 3. Frozen baseline metrics (backtest reference for candidate selection)",
        "",
        "Validation (in-sample for candidate selection):",
        _fmt_metrics(baseline["validation"]["metrics"]),
        "",
        "Test (out-of-sample gate):",
        _fmt_metrics(baseline["test"]["metrics"]),
        "",
        "## 4. Single-variable candidates",
        "",
    ]
    if selection.get("candidate"):
        cand = selection["candidate"]
        lines += [
            f"- Selected variable: `{cand['variable']}` {cand['old']} -> {cand['new']}",
            f"- Candidates evaluated: {selection.get('candidates_evaluated')} "
            f"| Required validation Sharpe improvement: {selection.get('min_improvement_required')}",
            "",
            "Candidate validation:",
            _fmt_metrics(cand["validation"]),
            "",
            "Candidate test:",
            _fmt_metrics(cand.get("test", {})),
            "",
            f"- OOS gate: {'PASS' if cand['gate']['passed'] else 'FAIL'} — {cand['gate']['detail']}",
            f"- Thesis: {cand.get('thesis', '')}",
            f"- Falsifier: {cand.get('falsifier', '')}",
            "",
            "### Bear case / pre-mortem",
            "",
        ]
        lines += [f"- {b}" for b in bear] or ["- (none)"]
    else:
        best = selection.get("best_considered")
        lines.append(
            f"- Required validation Sharpe improvement: {selection.get('min_improvement_required')}"
        )
        lines.append(
            "- No candidate met trade-count, drawdown, and Sharpe-improvement constraints."
        )
        if best:
            lines.append(
                f"- Best considered: `{best['variable']}` {best['old']} -> {best['new']} "
                f"(val Sharpe {best['validation'].get('sharpe', 0.0)}, "
                f"maxDD {best['validation'].get('max_drawdown_pct', 0.0)}%)"
            )
    lines += [
        "",
        "## 5. Reflection",
        "",
        _deterministic_reflection(checks, selection, decision_entry),
        "",
    ]
    if llm_text:
        lines += ["## 6. AI reflection (LLM)", "", llm_text, ""]
        mem_heading = "## 7. Memory recall (past decisions, outcomes, lessons)"
    else:
        mem_heading = "## 6. Memory recall (past decisions, outcomes, lessons)"
    lines += [
        mem_heading,
        "",
        recall if recall else "- No past changes recorded yet.",
        "",
    ]
    if settled:
        lines.append(
            "Settled this cycle: "
            + ", ".join(
                f"{o['decision']} ({o['verdict']}, {o['alpha_vs_counterfactual_pct']:+.2f}%)"
                for o in settled
            )
        )
        lines.append("")
    if decision_entry:
        lines += [
            f"- Decision recorded: {decision_entry['id']} (thesis + falsifier logged before outcome; "
            f"observation window {decision_entry['observation_bars']} bars).",
            "",
        ]
    next_due = now + timedelta(days=float(goals.get("reflection_cadence_days", 7)))
    lines += [
        "## Governance",
        "",
        "- Single-writer lock held during review; one variable per cycle.",
        f"- Mode `{cfg['mode']}`: writes happen only when mode is `write` "
        "(`python -m kestrel mode write`); write mode is single-shot and reverts "
        "to `read_only` after an applied change.",
        "- Decisions are appended to `state/memory.jsonl` before the outcome is known; settlement "
        "compares new params vs old params and buy-and-hold over a fixed bar count.",
        f"- Next review due: {next_due.strftime('%Y-%m-%d')}.",
        "- Caveat: the fixed test window is reused as a gate across cycles, so repeated "
        "promotions can still leak holdout information. Use walk-forward folds for serious validation.",
        "",
    ]
    return "\n".join(lines)


def run_review(
    state_dir,
    use_llm: bool = False,
    force_unlock: bool = False,
    *,
    under_lock: bool = False,
) -> dict:
    if under_lock:
        return _run_review_locked(state_dir, use_llm=use_llm)
    with state_lock(state_dir, force=force_unlock):
        return _run_review_locked(state_dir, use_llm=use_llm)


def _run_review_locked(state_dir, use_llm: bool = False) -> dict:
    reconcile_promotions(state_dir)
    cfg = load_config(state_dir)
    validate_market_config(cfg)
    validate_key_safety(cfg)
    bars = load_csv(cfg["data_path"])
    if len(bars) < 30:
        raise ConfigError("need at least 30 bars of data")

    baseline = ensure_baseline(state_dir, cfg, bars)
    baseline_before = baseline
    base_val = baseline["validation"]["metrics"]
    base_test = baseline["test"]["metrics"]

    # Settle prior decisions whose observation window has elapsed, then recall memory.
    settled = memory.settle_due(state_dir, bars, cfg, use_llm=use_llm)
    dataset = Path(cfg["data_path"]).name
    recall = memory.recall_text(state_dir, dataset, latest_idx=len(bars) - 1)

    live_account = account_summary(
        state_dir, initial_capital=float(cfg["initial_capital"])
    )
    risk_report = evaluate_risk(state_dir, cfg, account=live_account)
    checks = goal_checks(live_account, cfg["goals"])

    selection = select_candidate(cfg, bars, base_val, base_test)
    status = selection["status"]
    cand = selection.get("candidate")
    bear: list[str] = []
    if cand:
        cand["thesis"] = make_thesis(cand, base_val, cfg["goals"])
        cand["falsifier"] = make_falsifier(cand, base_test, cfg["goals"])
        bear = bear_case(selection, base_val, base_test, cfg["goals"])

    reviews_dir = state_paths(state_dir)["reviews"]
    reviews_dir.mkdir(parents=True, exist_ok=True)
    review_no = len(list(reviews_dir.glob("*-review-*.md"))) + 1

    mode_used = cfg["mode"]
    applied = False
    decision_entry = None
    planned_cfg = None
    planned_baseline = None
    if status == "candidate" and mode_used == "write" and not risk_report.get("halted"):
        applied = True
        decision = "APPLIED"
        planned_cfg = {**cfg}
        planned_cfg["params"] = dict(cand["params"])
        planned_cfg["version"] = int(cfg.get("version", 1)) + 1
        # Single-shot manual gate: one approval applies at most one change.
        planned_cfg["mode"] = "read_only"
        planned_baseline = compute_baseline(planned_cfg, bars)
        decision_entry = memory.build_decision_entry(
            state_dir,
            planned_cfg,
            cand,
            review_no,
            bars,
            cand["thesis"],
            cand["falsifier"],
        )
    elif status == "candidate" and risk_report.get("halted"):
        decision = "HALTED (risk kill switch engaged; clear with `resume` before applying)"
    elif status == "candidate":
        decision = (
            "PROPOSED (read-only; flip `mode` to write and re-run review to apply)"
        )
    elif status == "gate_failed":
        decision = "REJECTED BY OOS GATE"
    else:
        decision = "NO CHANGE"

    llm_text = None
    if use_llm:
        context = {
            "goals": cfg["goals"],
            "goal_checks": checks,
            "live_account": live_account,
            "risk": risk_report,
            "ledger": live_account,
            "baseline_validation": base_val,
            "baseline_test": base_test,
            "selection_status": selection["status"],
            "min_improvement_required": selection.get("min_improvement_required"),
            "candidate": cand,
            "bear_case": bear,
            "memory_recall": recall,
            "settled_this_cycle": settled,
        }
        llm_text = llm.reflect_report(context)

    report_cfg = {
        **(planned_cfg if applied and planned_cfg is not None else cfg),
        "mode": mode_used,
    }  # report shows the mode used for this decision
    report = _build_report(
        review_no,
        report_cfg,
        baseline_before,
        live_account,
        risk_report,
        checks,
        selection,
        bear,
        decision,
        llm_text,
        recall,
        settled,
        decision_entry,
    )
    date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report_path = reviews_dir / f"{review_no:03d}-review-{date_tag}.md"

    history_entry = {
        "ts": utc_now(),
        "event": "review",
        "review_no": review_no,
        "mode": mode_used,
        "decision": decision,
        "applied": applied,
        "strategy_version": (
            planned_cfg["version"] if applied and planned_cfg else cfg["version"]
        ),
        "decision_id": decision_entry["id"] if decision_entry else None,
        "settled": [o["decision"] for o in settled],
        "live_account": {
            "fills": live_account.get("fills", 0),
            "equity": live_account.get("equity", 0),
            "net_pnl": live_account.get("net_pnl", 0),
            "total_return_pct": live_account.get("total_return_pct", 0),
            "return_last_30d_pct": live_account.get("return_last_30d_pct", 0),
            "sharpe": live_account.get("sharpe", 0),
            "max_drawdown_pct": live_account.get("max_drawdown_pct", 0),
        },
        "candidate": (
            {
                "variable": cand["variable"],
                "old": cand["old"],
                "new": cand["new"],
                "validation": cand["validation"],
                "test": cand.get("test"),
                "gate": cand.get("gate"),
            }
            if cand
            else None
        ),
        "report": str(report_path),
    }
    if applied and planned_cfg is not None and planned_baseline is not None:
        promotion_id = f"promo-{review_no:03d}-v{planned_cfg['version']}"
        history_entry["promotion_id"] = promotion_id
        start_promotion(
            state_dir,
            {
                "version": 1,
                "id": promotion_id,
                "status": "pending",
                "created_at": utc_now(),
                "review_no": review_no,
                "new_config": planned_cfg,
                "baseline": planned_baseline,
                "decision_entry": decision_entry,
                "report_path": str(report_path),
                "report_content": report,
                "history_entry": history_entry,
            },
        )
    else:
        report_path.write_text(report)
        with open(state_paths(state_dir)["history"], "a") as f:
            f.write(json.dumps(history_entry) + "\n")

    return {
        "review_no": review_no,
        "decision": decision,
        "applied": applied,
        "status": status,
        "decision_id": decision_entry["id"] if decision_entry else None,
        "settled": settled,
        "goal_checks": checks,
        "live_account": live_account,
        "risk": risk_report,
        "candidate": (
            {
                k: cand[k]
                for k in ("variable", "old", "new", "validation", "test", "gate", "thesis", "falsifier")
            }
            if cand
            else None
        ),
        "report": str(report_path),
    }
