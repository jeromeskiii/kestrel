from __future__ import annotations

import json
from pathlib import Path

from . import memory
from .config import (
    ConfigError,
    save_baseline,
    save_config,
    state_paths,
    utc_now,
)


class PromotionError(ConfigError):
    """Raised when a durable promotion intent is corrupt or unrecoverable."""


def load_promotion_intent(state_dir) -> dict | None:
    p = state_paths(state_dir)["promotion_intent"]
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError) as exc:
        raise PromotionError(f"invalid promotion intent {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise PromotionError(f"invalid promotion intent {p}: expected object")
    return data


def _write_intent(state_dir, intent: dict) -> None:
    p = state_paths(state_dir)["promotion_intent"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(intent, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def append_history_once(state_dir, entry: dict, promotion_id: str | None = None) -> bool:
    """Append a history event unless one with the same promotion id exists."""
    p = state_paths(state_dir)["history"]
    p.parent.mkdir(parents=True, exist_ok=True)
    pid = promotion_id or (
        entry.get("promotion_id") if isinstance(entry, dict) else None
    )
    if pid and p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                existing = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(existing, dict) and existing.get("promotion_id") == pid:
                return False
    with open(p, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return True


def apply_promotion_intent(state_dir, intent: dict) -> dict:
    """Idempotently apply a durable promotion intent to every state artifact."""
    intent = dict(intent)
    new_config = intent.get("new_config")
    if isinstance(new_config, dict):
        save_config(state_dir, new_config)
    baseline = intent.get("baseline")
    if isinstance(baseline, dict):
        save_baseline(state_dir, baseline)
    decision = intent.get("decision_entry")
    if isinstance(decision, dict):
        entries = memory.load_entries(state_dir)
        exists = any(
            e.get("kind") == "decision" and e.get("id") == decision.get("id")
            for e in entries
        )
        if not exists:
            memory.append_entry(state_dir, decision)
    report_path = intent.get("report_path")
    report_content = intent.get("report_content")
    if report_path and report_content is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(report_content))
    history_entry = intent.get("history_entry")
    if isinstance(history_entry, dict):
        append_history_once(state_dir, history_entry, intent.get("id"))
    intent["status"] = "committed"
    intent["committed_at"] = utc_now()
    _write_intent(state_dir, intent)
    return intent


def start_promotion(state_dir, intent: dict) -> dict:
    intent = dict(intent)
    intent.setdefault("status", "pending")
    _write_intent(state_dir, intent)
    return apply_promotion_intent(state_dir, intent)


def reconcile_promotions(state_dir) -> dict:
    """Finish a promotion interrupted after its durable intent was written."""
    intent = load_promotion_intent(state_dir)
    if intent is None:
        return {"status": "none"}
    status = intent.get("status")
    if status == "committed":
        return {
            "status": "committed",
            "id": intent.get("id"),
            "review_no": intent.get("review_no"),
        }
    if status != "pending":
        raise PromotionError(f"unknown promotion intent status: {status!r}")
    applied = apply_promotion_intent(state_dir, intent)
    return {
        "status": "recovered",
        "id": applied.get("id"),
        "review_no": applied.get("review_no"),
        "decision_id": (applied.get("decision_entry") or {}).get("id"),
    }
