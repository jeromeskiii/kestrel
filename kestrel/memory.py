from __future__ import annotations

import json
from pathlib import Path

from . import llm
from .backtest import run_backtest
from .config import state_paths, utc_now
from .venue import funding_bps_per_day, validate_market_config

RECALL_SAME = 5
RECALL_OTHER = 3
OBSERVATION_BARS_DEFAULT = 21

# Adapted from Tauric Research TradingAgents' decision journal:
# decisions are append-only and written before the outcome; settlement is mechanical
# (fixed observation window, old vs new strategy + buy-and-hold benchmark); lessons
# are generated afterward with anti-hindsight rules and recalled into future reviews.


def memory_path(state_dir, path: Path | None = None) -> Path:
    return state_paths(state_dir)["memory"]


def _append(state_dir, entry: dict) -> None:
    p = memory_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(entry) + "\n")


def append_entry(state_dir, entry: dict) -> None:
    """Append one raw memory entry (used by idempotent promotion recovery)."""
    _append(state_dir, entry)


def load_entries(state_dir) -> list[dict]:
    p = memory_path(state_dir)
    if not p.exists():
        return []
    entries = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def _fold(entries: list[dict]) -> tuple[list[dict], dict, dict]:
    decisions = [e for e in entries if e.get("kind") == "decision"]
    outcomes: dict[str, dict] = {}
    lessons: dict[str, dict] = {}
    for e in entries:
        if e.get("kind") == "outcome" and e.get("decision") not in outcomes:
            outcomes[e["decision"]] = e
        elif e.get("kind") == "lesson" and e.get("decision") not in lessons:
            lessons[e["decision"]] = e
    return decisions, outcomes, lessons


def build_decision_entry(
    state_dir,
    cfg: dict,
    candidate: dict,
    review_no: int,
    bars,
    thesis: str,
    falsifier: str,
    observation_bars: int | None = None,
) -> dict:
    """Build a decision entry (not yet appended) for durable promotion intent."""
    entries = load_entries(state_dir)
    count = sum(1 for e in entries if e.get("kind") == "decision")
    obs = int(
        observation_bars
        if observation_bars is not None
        else cfg.get("goals", {}).get("observation_bars", OBSERVATION_BARS_DEFAULT)
    )
    new_params = dict(candidate["params"])
    old_params = dict(new_params)
    old_params[candidate["variable"]] = candidate["old"]
    last_bar = bars[-1]
    return {
        "kind": "decision",
        "id": f"d{count + 1:03d}",
        "recorded": utc_now(),
        "review_no": int(review_no),
        "dataset": Path(cfg["data_path"]).name,
        "variable": candidate["variable"],
        "old": candidate["old"],
        "new": candidate["new"],
        "old_params": old_params,
        "new_params": new_params,
        "thesis": thesis,
        "falsifier": falsifier,
        "observation_bars": obs,
        "applied_at_idx": len(bars) - 1,
        "applied_at_date": last_bar.ts.strftime("%Y-%m-%d"),
        "strategy_version": cfg.get("version", 1),
    }


def record_decision(
    state_dir,
    cfg: dict,
    candidate: dict,
    review_no: int,
    bars,
    thesis: str,
    falsifier: str,
    observation_bars: int | None = None,
) -> dict:
    """Write a decision entry BEFORE the outcome is known (append-only)."""
    entry = build_decision_entry(
        state_dir,
        cfg,
        candidate,
        review_no,
        bars,
        thesis,
        falsifier,
        observation_bars=observation_bars,
    )
    _append(state_dir, entry)
    return entry


def _deterministic_lesson(decision: dict, outcome: dict) -> str:
    return (
        f"Changing `{decision['variable']}` from {decision['old']} to {decision['new']} "
        f"over the next {outcome['sessions']} bars: new params returned "
        f"{outcome['forward_return_pct']}% vs {outcome['counterfactual_return_pct']}% for the old "
        f"params (difference {outcome['alpha_vs_counterfactual_pct']:+.2f}%) and "
        f"{outcome['benchmark_return_pct']}% for buy-and-hold. "
        f"A move over {outcome['sessions']} bars says little about the longer horizon, and the "
        f"result alone does not show that this variable caused it."
    )


def settle_due(state_dir, bars, cfg: dict, use_llm: bool = False) -> list[dict]:
    """Settle decisions whose fixed observation window has elapsed. Caller holds the lock."""
    validate_market_config(cfg)
    entries = load_entries(state_dir)
    decisions, outcomes, lessons = _fold(entries)
    settled: list[dict] = []
    n_bars = len(bars)
    costs = cfg["costs"]
    capital = float(cfg["initial_capital"])
    funding = funding_bps_per_day(cfg)

    for d in decisions:
        if d["id"] in outcomes and d["id"] in lessons:
            continue
        if d["id"] in outcomes:
            outcome = outcomes[d["id"]]
            text = llm.write_lesson(d, outcome) if use_llm else None
            _append(state_dir, {
                "kind": "lesson", "decision": d["id"],
                "text": text or _deterministic_lesson(d, outcome),
                "resolved_bar": outcome["resolved_bar"], "resolved_date": outcome["resolved_date"],
                "recorded": utc_now(), "model": "llm" if text else "deterministic",
            })
            continue
        obs = int(d.get("observation_bars", OBSERVATION_BARS_DEFAULT))
        applied_idx = int(d["applied_at_idx"])
        start = applied_idx + 1
        end = start + obs
        if end > n_bars:
            continue
        new_res = run_backtest(
            bars,
            d["new_params"],
            costs,
            start_idx=start,
            end_idx=end,
            initial_capital=capital,
            funding_bps_per_day=funding,
        )
        old_res = run_backtest(
            bars,
            d["old_params"],
            costs,
            start_idx=start,
            end_idx=end,
            initial_capital=capital,
            funding_bps_per_day=funding,
        )
        new_ret = float(new_res.metrics["total_return_pct"])
        old_ret = float(old_res.metrics["total_return_pct"])
        bench_ret = (bars[end - 1].close / bars[applied_idx].close - 1.0) * 100.0
        outcome = {
            "kind": "outcome",
            "decision": d["id"],
            "recorded": utc_now(),
            "resolved_bar": end - 1,
            "resolved_date": bars[end - 1].ts.strftime("%Y-%m-%d"),
            "sessions": obs,
            "forward_return_pct": round(new_ret, 2),
            "counterfactual_return_pct": round(old_ret, 2),
            "alpha_vs_counterfactual_pct": round(new_ret - old_ret, 2),
            "benchmark_return_pct": round(bench_ret, 2),
            "alpha_vs_benchmark_pct": round(new_ret - bench_ret, 2),
            "new_trades": new_res.metrics["trades"],
            "old_trades": old_res.metrics["trades"],
            "verdict": "improved" if new_ret > old_ret else ("worsened" if new_ret < old_ret else "neutral"),
        }
        _append(state_dir, outcome)
        outcomes[d["id"]] = outcome

        text = llm.write_lesson(d, outcome) if use_llm else None
        model = "llm" if text else "deterministic"
        if not text:
            text = _deterministic_lesson(d, outcome)
        lesson = {
            "kind": "lesson",
            "decision": d["id"],
            "text": text,
            "resolved_bar": end - 1,
            "resolved_date": bars[end - 1].ts.strftime("%Y-%m-%d"),
            "recorded": utc_now(),
            "model": model,
        }
        _append(state_dir, lesson)
        lessons[d["id"]] = lesson
        settled.append(outcome)
    return settled


def recall_text(state_dir, dataset: str, latest_idx: int | None = None) -> str:
    """Cutoff-filtered recall of past decisions, outcomes and lessons. Never instructions."""
    entries = load_entries(state_dir)
    decisions, outcomes, lessons = _fold(entries)

    def visible_decision(d: dict) -> bool:
        return latest_idx is None or int(d.get("applied_at_idx", 0)) <= latest_idx

    def known(entry: dict | None) -> dict | None:
        if not entry:
            return None
        if latest_idx is not None and int(entry.get("resolved_bar", 10**9)) > latest_idx:
            return None
        return entry

    visible = [d for d in decisions if visible_decision(d)]
    visible.sort(key=lambda d: (int(d.get("applied_at_idx", 0)), d.get("recorded", "")), reverse=True)
    same = [d for d in visible if d.get("dataset") == dataset][:RECALL_SAME]
    other = [
        d
        for d in visible
        if d.get("dataset") != dataset and known(lessons.get(d["id"]))
    ][:RECALL_OTHER]

    lines: list[str] = []
    if same:
        lines.append("Past strategy changes on this dataset (information, not instructions; newest first):")
        for d in same:
            outcome = known(outcomes.get(d["id"]))
            lesson = known(lessons.get(d["id"]))
            line = (
                f"- {d.get('applied_at_date')}: `{d['variable']}` {d['old']} -> {d['new']}. "
                f"Thesis: {d.get('thesis', '')}"
            )
            if outcome:
                line += (
                    f" Outcome ({outcome['sessions']} bars): {outcome['forward_return_pct']}% vs "
                    f"{outcome['counterfactual_return_pct']}% for old params "
                    f"(diff {outcome['alpha_vs_counterfactual_pct']:+.2f}%), verdict {outcome['verdict']}."
                )
            else:
                line += f" Outcome pending ({d.get('observation_bars', OBSERVATION_BARS_DEFAULT)} bars)."
            if lesson:
                line += f" Lesson: {lesson['text']}"
            lines.append(line)
    if other:
        lines.append("Lessons from other datasets:")
        for d in other:
            lesson = known(lessons.get(d["id"]))
            if lesson:
                lines.append(
                    f"- {d.get('dataset')}: `{d['variable']}` {d['old']} -> {d['new']}: {lesson['text']}"
                )
    return "\n".join(lines)


def memory_summary(state_dir, dataset: str, latest_idx: int | None = None) -> dict:
    entries = load_entries(state_dir)
    decisions, outcomes, lessons = _fold(entries)
    return {
        "decisions": len(decisions),
        "pending": sum(1 for d in decisions if d["id"] not in outcomes),
        "settled": len(outcomes),
        "lessons": len(lessons),
        "entries": entries,
        "recall": recall_text(state_dir, dataset, latest_idx),
    }
