# Remediation Report — Medium-Severity Findings

## Round 2 (branch `fix/medium-remediation`) — 2026-12-18

Source: the two **Medium** findings in the baseline `main` README
(`git show 9ff7f23:README.md`, "Remaining risks / known limitations"). Scope:
FIND-1 and FIND-2 only; existing feature work in the working tree carries the
supporting implementation and regression tests.

| ID | Title | Severity | Status |
|----|-------|----------|--------|
| FIND-1 | Serving does not refresh market data; stale/gapped CSV can be traded on indefinitely | Medium | Fixed |
| FIND-2 | Shared state is not consistently locked; concurrent commands and interrupted promotions race/desync | Medium | Fixed |

---

### FIND-1 — Serving does not refresh market data; stale/gapped CSV can be traded on indefinitely

- **Severity:** Medium (Confirmed; baseline README Medium finding)
- **Affected:** `kestrel/data.py` (fetch/load/save), `kestrel/live_data.py`
  (new), `kestrel/config.py` (data config, `data_status`), `kestrel/cli.py`
  (`init`, `fetch`, `refresh`, `serve`, `run`, `live`, `order`, `status`),
  `kestrel/monitor.py` (stale-data alerts), `README.md`.
- **Impact:** `serve` re-read whatever CSV was on disk every cycle without
  fetching new bars; manual `fetch` was capped at 1000 bars and could include
  the still-open candle. A long-running `serve` deployment could keep
  paper-trading, reviewing, and promoting strategies against a stale CSV
  indefinitely, with no detection of stale data, gaps, duplicate timestamps, or
  timezone offsets. Condition: any deployment relying on scheduled data, or a
  manual fetch larger than one exchange page.
- **Root cause:** No live data loop existed: `cmd_serve`/`_one_cycle` called
  `load_csv` directly; `fetch_ohlcv` passed `min(limit, 1000)`, did not filter
  unclosed candles, did not normalize timezone-aware CSV timestamps to UTC, and
  had no merge/dedupe/gap/freshness validation or fail-closed gate.
- **Recommended remediation:** Add a `data` config section (source, symbol,
  interval, refresh_enabled, max_staleness_bars, gap_tolerance_bars,
  fetch_limit, max_fetch_bars). Implement closed-bar-only fetching with Binance
  pagination past 1000 bars and Coinbase closed-candle filtering; normalize all
  timestamps/CSV offsets to UTC; merge/dedupe by timestamp, gap-check the merged
  series, write CSV atomically, and persist `state/data_status.json`. Refresh at
  startup and on every serve/run/order cycle when live data is configured or
  requested, and raise `DataError` subclasses (fail closed) on fetch failure,
  gaps, stale data, or insufficient bars so `serve --once` exits 1 and cycles do
  not trade/review/execute against old data. Add `refresh` CLI and stale-data
  monitoring alerts.
- **Acceptance criteria:**
  1. `filter_closed_bars`/fetch functions drop the unclosed candle and return
     UTC-normalized timestamps; timezone-offset CSV timestamps normalize to UTC.
  2. Binance fetch paginates past 1000 bars; Coinbase filters unclosed candles.
  3. Merge dedupes by timestamp; gap detection flags missing bars (with
     tolerance); freshness assessment rejects stale and unclosed data.
  4. `serve`/`run`/`order` invoke the gate; stale file source causes
     `serve --once` to exit 1 without writing ledger/history/execution state;
     `refresh`/serve cycles update data and status; alerts emit `stale_data`.
- **Verification (targeted):**
  `python3 -m pytest tests/test_live_data.py -q -p no:cacheprovider` →
  **28 passed**.
- **Residual risk:** Coinbase fallback remains single-page (~350 bars); there is
  no exchange API auth or rate-limit backoff; synthetic demo data intentionally
  bypasses the live gate; historical `paper`/`backtest` remain ungated while
  `serve`/`run`/`order` are gated.

---

### FIND-2 — Shared state is not consistently locked; concurrent commands and interrupted promotions race/desync

- **Severity:** Medium (Confirmed; baseline README Medium finding)
- **Affected:** `kestrel/config.py` (`state_lock`), `kestrel/cli.py`
  (`order`, `cancel`, `reconcile`, `live`, `paper`, `mode`, `advance`,
  `refresh`, `halt`/`resume`/`risk`, `account --sync`, `memory --settle`,
  `serve` startup, `_one_cycle`), `kestrel/review.py`
  (`run_review(..., under_lock=True)`), `kestrel/promotion.py` (new),
  `kestrel/execution.py` (reconciliation recovery), `kestrel/monitor.py`
  (stuck-lock alerts), `README.md`.
- **Impact:** Only `review` and `memory --settle` took `state/.lock`; concurrent
  `paper`, `mode`, `advance`, review, and the new order/live commands could
  race config/ledger/account/broker files, lose updates, double-place orders, or
  corrupt state. Promotion wrote config, baseline, decision journal, report,
  and history as separate steps, so an interruption could leave a promoted
  config with no journal decision (or stale baseline); a crash after broker
  order acceptance before local state save could prompt a duplicate order on
  retry.
- **Root cause:** Lock acquisition was not applied around the whole order/live
  cycle; nested review would deadlock if the outer cycle held the lock; there
  was no durable intent/recovery for multi-file promotions; execution retries
  relied only on same-process state and did not recover terminal broker orders
  from fills during reconciliation.
- **Recommended remediation:** Wrap every state-mutating command and each
  serve/run cycle in the single-writer lock, with `run_review(..., under_lock=True)`
  inside the cycle and clean `LockError` handling; add durable
  `state/promotion_intent.json` with pending/committed status containing the
  complete planned config, baseline, decision entry, report, and history entry,
  apply artifacts idempotently (decision deduped by id, history by promotion_id,
  report overwrite), and run `reconcile_promotions()` on restart paths; retain
  deterministic client order IDs and broker pre-lookup, complete missing
  protection after restart, and recover broker fills/terminal orders missing
  from local state in `ExecutionEngine.reconcile()`.
- **Acceptance criteria:**
  1. Holding `state/.lock` blocks `order`, `cancel`, `reconcile`, `live`,
     `paper`, `mode`, `advance`, and `serve --once` with clean exit 1 and no
     writes.
  2. Concurrent identical order intents place exactly one entry fill.
  3. Promotion interruption before config save, before decision journal, or
     before history append leaves a pending intent; restart reconciliation
     completes config/baseline/decision/report/history consistently and
     idempotently (no duplicate journal/history entries).
  4. Crash after broker order acceptance does not double-order on restart;
     reconcile recovers broker-filled orders missing locally.
- **Verification (targeted):**
  `python3 -m pytest tests/test_safety.py -q -p no:cacheprovider` →
  **9 passed**.
- **Residual risk:** The lock is a single-host O_EXCL lock file with a 2h stale
  TTL, not a distributed lease; promotion recovery stores the original report
  path; `recovered_order` is an auto-halt reconciliation mismatch requiring
  operator `resume`; broker adapters must honor deterministic
  `client_order_id`/`get_order`/`get_fills`.

---

### Round 2 validation results

Environment: Python 3.14.4, pytest 9.1.1. Branch `fix/medium-remediation` off
`main` commit `9ff7f23`.

| Check | Command | Result |
|---|---|---|
| Baseline full suite (`main` 9ff7f23) | `python3 -m pytest tests/ -q -p no:cacheprovider` | 31 passed / 0 failed / 0 skipped |
| Fail-first FIND-1 (new test on baseline archive) | `python3 -m pytest tests/test_live_data.py -q -p no:cacheprovider` | collection error: `ImportError: cannot import name 'DataError' from 'kestrel.data'` |
| Fail-first FIND-2 (new test on baseline archive) | `python3 -m pytest tests/test_safety.py -q -p no:cacheprovider` | collection error: `ModuleNotFoundError: No module named 'kestrel.account'` |
| Targeted FIND-1 (after fix) | `python3 -m pytest tests/test_live_data.py -q -p no:cacheprovider` | 28 passed / 0 failed |
| Targeted FIND-2 (after fix) | `python3 -m pytest tests/test_safety.py -q -p no:cacheprovider` | 9 passed / 0 failed |
| Combined targeted | `python3 -m pytest tests/test_live_data.py tests/test_safety.py -q -p no:cacheprovider` | 37 passed / 0 failed |
| Full suite (after fix) | `python3 -m pytest tests/ -q -p no:cacheprovider` | **147 passed / 0 failed / 0 skipped / 0 blocked** |

Acceptance criteria: FIND-1 criteria 1–4 covered and **Met** by
`tests/test_live_data.py` (closed/UTC/pagination/dedupe/gap/freshness and CLI
fail-closed stale serve tests); FIND-2 criteria 1–4 covered and **Met** by
`tests/test_safety.py` (lock-blocked cycle commands, concurrent idempotent
orders, crash-point promotion recovery, broker-accept crash and reconcile
recovery). Full suite has no regressions vs the 31-passing baseline.

Round 2 outstanding work (out-of-scope discoveries): strict CSV financial
validation remains High/deferred; Coinbase single-page/live-endpoint rate-limit
backoff remains; live-state protective orders are not yet routed through the
execution PaperBroker; legacy `paper --window` ledger remains a compatibility
log; IP allowlisting is client-side audited and exchange-side configuration is
still an operator step.

---

# Round 1 (historical) — initial evaluation 2026-12-17

Source: initial evaluation of Kestrel (2026-12-17). Scope: the three **Medium**
findings (D1, D2, D6). Low/Info findings are recorded under
[Outstanding work](#outstanding-work) and intentionally left out of this change.

| ID | Title | Severity | Status |
|----|-------|----------|--------|
| D1 | Ledger duplicates trades on repeated paper/serve cycles | Medium | Fixed |
| D2 | `init --force` leaves `memory.jsonl` and `reviews/` behind | Medium | Fixed |
| D6 | Write mode persists; "manual gate" allows unattended changes | Medium | Fixed |

---

## D1 — Ledger duplicates trades on repeated paper/serve cycles

- **Severity:** Medium (Confirmed)
- **Affected:** `kestrel/ledger.py::append_trades`; callers `kestrel/cli.py::cmd_paper`
  and `kestrel/cli.py::_one_cycle` (used by `run` and `serve`); ledger metrics in
  `kestrel/ledger.py::ledger_summary` and the review report's "Paper / live trade
  ledger" section.
- **Impact:** Every `paper`, `run`, or `serve` cycle re-simulates the fixed
  `test` window and appends the same closed trades again. In `serve`
  (24/7 loop) the ledger grows by the full trade list each cycle, inflating
  trade count, net P&L, total return, win rate, max drawdown, and fees that
  feed `ledger_summary` and every review report. Anyone trusting those numbers
  is misled, and the distortion grows without bound. Trigger: any pipeline
  that runs more than one paper cycle (e.g. two `serve` intervals). Observed
  evidence: after one `serve --once` cycle the ledger had 31 trades /
  $6,376.82; after one further `run --cycles 1` it had 62 trades / $12,753.65.
- **Root cause:** `append_trades()` blindly appends every trade passed to it.
  There is no trade-identity or idempotency check; `run_id` is just a timestamp
  written for provenance and never consulted. `_one_cycle` re-runs the same
  fixed historical window on every cycle, so the identical trade set is sent
  to `append_trades` over and over.
- **Recommended remediation:** Make `append_trades()` idempotent on trade
  identity at the shared function (so all callers benefit). A trade's identity
  is `(entry_time, exit_time, side, entry_price, exit_price, units)` formatted
  identically to the CSV. Existing ledger rows are loaded and skipped; only
  trades not already present are appended, and the function returns the number
  of rows actually written. Under the single-position design an identical
  identity can only be the same trade. New trades (e.g. after data advances or
  parameters change) still append.
- **Acceptance criteria:**
  1. `append_trades(state, trades)` called twice with the same trades returns
     `len(trades)` then `0`, and `load_ledger(state)` holds exactly
     `len(trades)` rows.
  2. `python -m kestrel paper` run twice on the same state leaves
     `ledger_trades` and `net_pnl` equal to a single run.
  3. Repeating `serve --once` does not change ledger totals.
  4. Distinct trades (after the data extends or parameters change) are still
     appended.
- **Residual risk:** Identity uses prices rounded to 6 decimals as written to
  CSV; two genuinely distinct fills with identical timestamps, side, entry/exit
  price and units cannot be told apart — impossible under the current
  one-position-at-a-time engine. Trades that are identical to previously
  recorded ones after a parameter change are treated as the same trade and
  skipped (intended). The ledger remains a simulated paper log, not a broker
  execution blotter.

---

## D2 — `init --force` leaves `memory.jsonl` and `reviews/` behind

- **Severity:** Medium (Confirmed)
- **Affected:** `kestrel/config.py::state_paths` and `kestrel/config.py::init_state`
  (`force` reset path, lines 91–93); `kestrel/memory.py::memory_path`;
  `kestrel/review.py` review numbering (derives from files in `reviews/`).
- **Impact:** Running `init --force` (used by `demo.sh` and documented as "use
  `--force` to reset state") resets `config.json`, `baseline.json`, `ledger.csv`
  and `history.jsonl`, but leaves `memory.jsonl` and prior review reports in
  `reviews/` intact. A re-initialised state then recalls decisions, outcomes,
  and lessons from the previous run (they reference old bar indices and a
  different data generation), review numbering continues from the stale report
  count (e.g. reviews #3/#4 instead of #1/#2), and the resulting reports mix
  two state generations. Observed evidence: second `demo.sh` run produced
  reviews 003/004 and kept the previous run's `d001` decision/outcome/lesson.
- **Root cause:** `state_paths()` has no `memory` entry; `init_state(force=True)`
  only unlinks the keys `("baseline", "ledger", "history")`. `memory.jsonl` and
  `reviews/*` are never deleted, and `review_no` is computed as the count of
  existing `*-review-*.md` files plus one.
- **Recommended remediation:** Add `"memory": state / "memory.jsonl"` to
  `state_paths()` and reuse it from `memory.memory_path()`. On `force`, delete
  `memory.jsonl` and every `reviews/*-review-*.md` report in addition to the
  existing baseline/ledger/history reset.
- **Acceptance criteria:**
  1. After `init_state(..., force=True)`: `load_entries(state) == []`, no
     `*-review-*.md` files remain in `reviews/`, ledger is empty, `history.jsonl`
     is absent, baseline is absent (regenerated by `init`), and config is reset
     to `version == 1` and `mode == "read_only"`.
  2. The next `run_review` after a forced re-init produces review #1 and its
     memory recall shows no prior entries.
- **Residual risk:** Only `*-review-*.md` files are removed from `reviews/`;
  any other user-placed files there are left alone. The lock file is not
  force-cleared (stale-lock TTL still handles it), and `init --force` is an
  operator action that assumes no concurrent writer; concurrent `init`/`review`
  atomicity is out of scope.

---

## D6 — Write mode persists; "manual gate" allows unattended changes

- **Severity:** Medium (Confirmed by code and execution)
- **Affected:** `kestrel/review.py::run_review` (apply branch, lines 539–552),
  `kestrel/review.py::_build_report` (mode display / governance section),
  `kestrel/cli.py::cmd_mode` message, README ("Read-only by default", commands,
  "What a review does").
- **Impact:** `mode write` is persistent. After one manual flip, every
  subsequent review — including each cycle of `serve`/`run` — can apply another
  strategy parameter change with no further human approval, contradicting the
  README's "manual gate before any strategy write" and the CLI text "The next
  `review` may change ONE parameter". An operator who approves one change can
  get unattended strategy drift afterwards. Observed evidence: after `mode
  write`, review #2 applied `slow_ma 50 -> 100` (version 2) and review #3,
  with no new approval, immediately applied `fast_ma 20 -> 40` (version 3).
  Trigger: leaving `mode` at `write` across more than one review.
- **Root cause:** The apply branch updates params and version and saves the
  config without changing `mode`; nothing re-arms the gate per change. The
  report and governance text also describe a gate that is actually one-time.
- **Recommended remediation:** Make write mode single-shot. When a review
  applies a change, persist `mode = "read_only"` in the same config save that
  bumps params/version, so the next change requires a fresh
  `python -m kestrel mode write`. Pass the mode actually used for the decision
  (`mode_used`) into the report builder so the applied report still reads
  `Mode: write`; add a governance line stating the single-shot behaviour; update
  the CLI `mode write` message and README wording.
- **Acceptance criteria:**
  1. `set_mode(state, "write")` followed by `run_review(state)` returns
     `applied is True`, and `load_config(state)["mode"] == "read_only"`.
  2. The applied review report still shows ``Mode: `write` `` and the bumped
     version.
  3. A second `run_review` without re-arming does not apply any change
     (`applied is False`; decision is `PROPOSED ...` or `NO CHANGE`), and the
     strategy version is unchanged.
  4. `python -m kestrel mode write` output states the gate is single-shot.
- **Residual risk:** Operators must re-arm for every change (intended friction).
  Existing configs already left in `write` keep that mode until their next
  applied change, which then reverts to `read_only` (no migration required).
  Automated pipelines that relied on continuous write mode must call `mode
  write` for each desired change. This is a governance default, not an
  authentication boundary: anyone who can run the CLI can still set write mode.

---

## Outstanding work

Out-of-scope findings from the initial evaluation, deferred and not touched
by this change:

| ID | Severity | Summary |
|----|----------|---------|
| D3 | Low | `memory --settle` does not catch `LockError`; prints a traceback instead of a clean error (unlike `review`). |
| D4 | Low | `init` writes `config.json` before validating data/baseline; a failed init leaves a partial state dir that blocks a plain retry. |
| D5 | Low | `report --number N` raises `IndexError` when N is out of range. |
| D7 | Low | `serve` retries `ConfigError` forever on a bad/missing state dir instead of failing fast or capping retries. |
| D9 | Low (Suspected) | `state_lock` can raise uncaught `FileExistsError` instead of `LockError` in a concurrent-acquire race. |
| D8 | Info | Docker image build/run now verified (see `docs/remediation-report-docker.md`); Railway deployment itself unverified (no account/credentials). |
| D10 | Info | Fixed: `--state` wording, hosting docs, and `init` now stores a working-directory-relative `data_path` for repo-local data (branch `fix/portable-data-path`). Remaining nit: demo artifacts under `state/demo` vs `demo.sh`'s `state-demo` (both git-ignored local artifacts). |

## Validation results

Environment: Python 3.14.4, pytest 9.1.1. Branch `fix/medium-findings` off
baseline `main` commit `68fafe5` (pytest plugins cache/benchmark disabled so no
artifacts are written: `-p no:cacheprovider -p no:benchmark`).

| Check | Command | Result |
|---|---|---|
| Baseline on `main` | `python3 -m pytest tests/ -q -p no:cacheprovider -p no:benchmark` | 14 passed / 0 failed / 0 skipped |
| Fail-first (new tests vs `main` code, temp checkout of `git archive main`) | same `pytest -k 'idempotent or duplicate_ledger or init_force or single_shot'` | 4 failed — D1 `31 != 0` and `124 != 31`; D2 memory list `!= []`; D6 `'write' != 'read_only'` |
| Targeted tests (after fix) | `python3 -m pytest tests/test_kestrel.py -q -p no:cacheprovider -p no:benchmark -k 'idempotent or duplicate_ledger or init_force or single_shot'` | 4 passed, 14 deselected |
| Full suite (after fix) | `python3 -m pytest tests/ -q -p no:cacheprovider -p no:benchmark` | **18 passed / 0 failed / 0 skipped / 0 blocked** |

Acceptance criteria verification:

- **D1** — `append_trades` twice returns `31` then `0` and the ledger holds 31
  rows; `paper` twice reports `new_trades=31 ledger_trades=31` then
  `new_trades=0 ledger_trades=31`; `serve --once` repeated stays at
  `ledger_trades=31 net_pnl=6376.82`; different params still append new trades
  (`test_append_trades_is_idempotent`). **Met.**
- **D2** — after `init_state(..., force=True)` (and CLI `init --force`):
  `memory.jsonl`, `history.jsonl`, `ledger.csv` and all `reviews/*.md` are
  removed, config resets to version 1 / `read_only`, baseline is regenerated by
  `init`, and the next review is `#1` with empty memory recall
  (`test_init_force_resets_memory_and_reviews` + CLI check). **Met.**
- **D6** — `set_mode("write")` + `run_review` → `applied=True`, config saved
  with `mode=read_only` and `version=2`; the applied report still shows
  ``Mode: `write` ``; the next `run_review` is `PROPOSED` with version unchanged
  (`test_write_mode_is_single_shot` + CLI check); `mode write` message states
  the revert. **Met.**

End-to-end CLI verification (isolated temp dir, `PYTHONPATH` to the project):
`init` → `paper` ×2 → `serve --once` ×2 → `mode write` → `review` (APPLIED,
`mode=read_only`, version 2) → `review` again (PROPOSED, version still 2) →
`advance 30` → `memory --settle` → `init --force` (state left with
`config.json`, `baseline.json`, empty `reviews/`) → `review` (#1). All **PASS**.

Assumptions: legacy `state/` directories and configs are not migrated —
configs left in `write` keep that mode until their next applied change, which
then reverts; existing duplicate ledger rows (if any) are not deleted
automatically (the fix prevents new duplicates only).


