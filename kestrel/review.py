from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import llm, memory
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
from .ledger import ledger_summary, load_ledger


def window_indices(n: int, window: str) -> tuple[int, int]:
    windows = split_indices(n)
    if window not in windows:
        raise ConfigError(f"unknown window {window!r}; choose from {sorted(windows)}")
    return windows[window]


def backtest_window(cfg: dict, bars, window: str = "all"):
    start, end = window_indices(len(bars), window)
    return run_backtest(
        bars,
        cfg["params"],
        cfg["costs"],
        start_idx=start,
        end_idx=end,
        initial_capital=cfg["initial_capital"],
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


def build_candidates(params: dict) -> list[dict]:
    """Every candidate changes exactly ONE variable from the current params."""
    out = []
    for name, options in PARAM_GRID.items():
        for opt in options:
            if opt == params.get(name):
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
    for cand in build_candidates(cfg["params"]):
        res = run_backtest(
            bars,
            cand["params"],
            cfg["costs"],
            start_idx=val_start,
            end_idx=val_end,
            initial_capital=cfg["initial_capital"],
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
        f"| Profit factor: {pf if pf is not None else 'n/a'} | Fees: ${m.get('total_fees', 0.0)}"
    )


def _deterministic_reflection(checks, selection, decision_entry=None) -> str:
    failed = [c["name"] for c in checks if not c["passed"]]
    status = selection["status"]
    cand = selection.get("candidate")
    if status == "no_candidate":
        head = "No single-variable change beat the required validation Sharpe improvement."
        tail = "Keep collecting paper trades and revisit next cycle rather than forcing a change."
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
        "All numeric goals passed on validation."
        if not failed
        else "Goals missed on validation: " + ", ".join(failed) + "."
    )
    return f"- {head}\n- {goals_line}\n- {tail}"


def _build_report(
    review_no: int,
    cfg: dict,
    baseline: dict,
    ledger: dict,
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
        f"- Conditioning: data=`{cfg['data_path']}` | costs: fee {cfg['costs']['fee_bps']} bps/side, "
        f"slippage {cfg['costs']['slippage_bps']} bps/side",
        "",
        "## 1. Numeric goals vs validation baseline",
        "",
    ]
    for c in checks:
        mark = "PASS" if c["passed"] else "MISS"
        lines.append(f"- [{mark}] {c['name']}: target {c['target']}, actual {c['actual']}")
    lines += [
        "",
        "## 2. Paper / live trade ledger (window-to-date)",
        "",
        f"- Trades: {ledger['trades']} | Net P&L: ${ledger['net_pnl']} "
        f"| Total return: {ledger['total_return_pct']}% | Last 30d: {ledger['return_30d_pct']}% "
        f"| Win rate: {ledger['win_rate_pct']}% | Profit factor: {ledger['profit_factor']} "
        f"| Max DD: {ledger['max_drawdown_pct']}% | Fees: ${ledger['total_fees']}",
        "",
        "## 3. Frozen baseline metrics",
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


def run_review(state_dir, use_llm: bool = False, force_unlock: bool = False) -> dict:
    with state_lock(state_dir, force=force_unlock):
        cfg = load_config(state_dir)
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

        rows = load_ledger(state_dir)
        lsummary = ledger_summary(rows, float(cfg["initial_capital"]))
        checks = goal_checks(base_val, cfg["goals"])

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
        if status == "candidate" and mode_used == "write":
            applied = True
            decision = "APPLIED"
            cfg["params"] = dict(cand["params"])
            cfg["version"] = int(cfg.get("version", 1)) + 1
            # Single-shot manual gate: one approval applies at most one change.
            cfg["mode"] = "read_only"
            save_config(state_dir, cfg)
            baseline = compute_baseline(cfg, bars)
            save_baseline(state_dir, baseline)
            decision_entry = memory.record_decision(
                state_dir, cfg, cand, review_no, bars, cand["thesis"], cand["falsifier"]
            )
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
                "ledger": lsummary,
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

        report_cfg = {**cfg, "mode": mode_used}  # report shows the mode used for this decision
        report = _build_report(
            review_no,
            report_cfg,
            baseline_before,
            lsummary,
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
        report_path.write_text(report)

        history_entry = {
            "ts": utc_now(),
            "event": "review",
            "review_no": review_no,
            "mode": mode_used,
            "decision": decision,
            "applied": applied,
            "strategy_version": cfg["version"],
            "decision_id": decision_entry["id"] if decision_entry else None,
            "settled": [o["decision"] for o in settled],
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
        with open(state_paths(state_dir)["history"], "a") as f:
            f.write(json.dumps(history_entry) + "\n")

        return {
            "review_no": review_no,
            "decision": decision,
            "applied": applied,
            "status": status,
            "decision_id": decision_entry["id"] if decision_entry else None,
            "settled": settled,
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
