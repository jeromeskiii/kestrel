# Remediation Report — Low-Severity Findings (`fix/low-findings`)

Follow-up batch to `docs/remediation-report.md` (Medium findings). Scope: the
five Low-severity CLI/locking robustness findings D3, D4, D5, D7, D9, plus the
one-line README accuracy fix for D10. D8 (Docker/Railway verification) stays
outstanding because no Docker daemon is available in this environment.

| ID | Title | Severity | Status |
|----|-------|----------|--------|
| D3 | `memory --settle` crashes uncaught on lock contention | Low | Fixed |
| D4 | Failed `init` leaves a partial state directory | Low | Fixed |
| D5 | `report --number N` raises `IndexError` out of range | Low | Fixed |
| D7 | `serve` retries config errors forever instead of failing fast | Low | Fixed |
| D9 | Lock-acquire race raises `FileExistsError` instead of `LockError` | Low (Suspected) | Fixed |
| D10 | README "All commands accept `--state`" inaccurate | Info | Fixed (docs wording) |

---

## D3 — `memory --settle` crashes uncaught on lock contention

- **Severity:** Low (Confirmed)
- **Affected:** `kestrel/cli.py::cmd_memory` and `kestrel/cli.py::main`
  (error-handler tuple); `kestrel/config.py::state_lock` caller.
- **Impact:** When the single-writer lock is held by another process,
  `python -m kestrel memory --settle` prints a full Python traceback
  (`kestrel.config.LockError`) instead of a clean error message, unlike
  `review`, `run`, and `serve` which already print `error: state is locked ...`.
  An operator or automation parsing CLI output gets a crash-looking failure.
  Trigger: `memory --settle` while `state/.lock` is fresh.
- **Root cause:** `cmd_memory` calls `state_lock(...)` without catching
  `LockError`, and `main()` only catches `(ConfigError, FileNotFoundError,
  ValueError)` — `LockError` is not a subclass of any of them.
- **Recommended remediation:** Add `LockError` to the exception tuple handled
  in `main()` so any command that does not catch it gets the standard
  `error: <message>` output and exit code 1.
- **Acceptance criteria:**
  1. With a fresh lock held, `memory --settle` returns exit code 1, prints
     `error: state is locked ...`, and raises no traceback.
- **Residual risk:** Output stays plain-text (no structured error codes); lock
  staleness rules are unchanged (2h TTL, or `unlock --force`).

---

## D4 — Failed `init` leaves a partial state directory

- **Severity:** Low (Confirmed)
- **Affected:** `kestrel/cli.py::cmd_init` (calls `init_state` before loading
  and validating the data file).
- **Impact:** `python -m kestrel init --data short.csv` (fewer than 30 bars)
  prints `error: need at least 30 bars ...` and exits 1, but has already
  written `state/config.json` and `state/reviews/`. A plain retry is then
  refused with "already exists (use --force to reset state)", and running
  `init --force` with bad data wiped the previous good state before failing.
  Trigger: any `init` where data loading or window splitting fails.
- **Root cause:** `init_state()` (which persists `config.json`) is called
  before `load_csv()` and `compute_baseline()` validate the data.
- **Recommended remediation:** In `cmd_init`, load the CSV and validate the
  window split (`split_indices(len(bars))`, which enforces the 30-bar minimum)
  **before** calling `init_state`. This also prevents `--force` from wiping a
  good state when the new data is invalid.
- **Acceptance criteria:**
  1. `init --data short.csv` returns 1 with `error: ...` and leaves no
     `config.json` (no partial state dir).
  2. A plain retry with valid data succeeds without `--force`.
- **Residual risk:** The synthetic-data branch still writes `data/demo.csv`
  before validation; that is a data file, not state. Validation covers CSV
  parsing and the 30-bar split minimum, not strategy-parameter sanity.

---

---

## D5 — `report --number N` raises `IndexError` out of range

- **Severity:** Low (Confirmed)
- **Affected:** `kestrel/cli.py::cmd_report`.
- **Impact:** `python -m kestrel report --number 99` prints an `IndexError`
  traceback (`files[int(args.number) - 1]`) instead of a friendly message.
  Triggers on any out-of-range or nonsensical review number.
- **Root cause:** No bounds check before list indexing; `main()` does not
  catch `IndexError`.
- **Recommended remediation:** Treat `--last` or `--number 0` (the default) as
  "latest review"; for an explicit number, require `1 <= number <= len(files)`
  and otherwise print `error: review #N not found (M available)` and return 1.
- **Acceptance criteria:**
  1. `report --number 99` returns 1 with `error: ...`, no traceback.
  2. `report --number 1` and default/no-flag `report` still print the expected
     report and return 0.
- **Residual risk:** Very large integers are handled by Python; negative
  numbers are rejected by the bounds check rather than wrapping.

---

## D7 — `serve` retries config errors forever instead of failing fast

- **Severity:** Low (Confirmed)
- **Affected:** `kestrel/cli.py::cmd_serve` (cycle error handler).
- **Impact:** `python -m kestrel serve --state missing` (uninitialized or
  corrupt config) prints `cycle error: ... not found`, sleeps for the whole
  interval, and repeats forever while staying "alive" — a misconfigured
  container or volume looks healthy but never works. With `--once` it printed
  the cycle error and exited **0** (false success).
- **Root cause:** The loop catches `(ConfigError, LockError)` uniformly and
  continues; `ConfigError` is a permanent configuration problem, not a
  transient contention condition.
- **Recommended remediation:** Keep retrying `LockError` cycles (another
  process holds the lock), but on `ConfigError` print `error: ...` and return
  1 immediately so the process fails fast (containers can restart via
  `restartPolicyType: ON_FAILURE`).
- **Acceptance criteria:**
  1. `serve --once` against a missing state dir returns 1, prints `error: ...`,
     and does not print `sleeping`.
  2. A `LockError` cycle still logs `cycle error: ...` and continues (existing
     behavior preserved by code path; covered by the exception split).
- **Residual risk:** A transiently unavailable state mount still exits; the
  container restart policy (3 retries) is the intended retry mechanism.

---

## D9 — Lock-acquire race raises `FileExistsError` instead of `LockError`

- **Severity:** Low (Suspected — code reading; hard to hit deterministically)
- **Affected:** `kestrel/config.py::state_lock`.
- **Impact:** Two processes that both pass the `lock_path.exists()` check and
  race into `os.open(..., O_CREAT | O_EXCL | O_WRONLY)` produce an uncaught
  `FileExistsError` (a traceback, and not matched by `except LockError`
  handlers) for the losing process instead of the friendly "state is locked"
  error path. The same class of race exists on the stale-lock unlink path.
- **Root cause:** The atomic `os.open` can fail with `FileExistsError` after
  the non-atomic `exists()` pre-check; that specific exception is not
  translated to `LockError`.
- **Recommended remediation:** Wrap the `os.open` in
  `try/except FileExistsError` and raise `LockError("state is locked by
  another process (...)")` from it.
- **Acceptance criteria:**
  1. When `os.open` raises `FileExistsError` during lock acquisition,
     `state_lock` raises `LockError` (verified with a mocked `os.open`).
- **Residual risk:** The stale-lock unlink race (two processes both deciding
  a lock is stale) is left as-is; the worst case is one process acquiring and
  the other raising `LockError`, which is acceptable for a CLI tool.

---

## D10 — README accuracy nit (docs only)

- **Severity:** Info
- **Change:** README said "All commands accept `--state DIR`", but `fetch`
  does not use state. Reworded to say all state-using commands accept
  `--state DIR`.

---

## Outstanding work

| ID | Severity | Summary |
|----|----------|---------|
| D8 | Info | Docker image build/run verified in `docs/remediation-report-docker.md`; Railway deployment itself unverified (no account/credentials). |
| D10 (rest) | Info | Demo artifacts live under `state/demo` while `demo.sh` uses `state-demo`; the committed demo `config.json` stores a machine-specific absolute `data_path`. |

## Validation results

Environment: Python 3.14.4, pytest 9.1.1. Branch `fix/low-findings` off `main`
commit `989e85c` (pytest cache/benchmark plugins disabled so no artifacts are
written: `-p no:cacheprovider -p no:benchmark`).

| Check | Command | Result |
|---|---|---|
| Baseline on `main` (after medium merge) | `python3 -m pytest tests/ -q -p no:cacheprovider -p no:benchmark` | 18 passed / 0 failed / 0 skipped |
| Fail-first (new tests on unmodified code) | same command | 5 failed, 18 passed — D3 `LockError` traceback; D4 `config.json` exists after failed init; D5 `IndexError`; D7 exit 0 on missing state; D9 `FileExistsError` raised |
| Targeted tests (after fix) | `python3 -m pytest tests/test_kestrel.py -q -p no:cacheprovider -p no:benchmark -k 'lock_error_is_clean or partial_state or out_of_range or fails_fast or acquire_race'` | 5 passed, 18 deselected |
| Full suite (after fix) | `python3 -m pytest tests/ -q -p no:cacheprovider -p no:benchmark` | **23 passed / 0 failed / 0 skipped / 0 blocked** |

Acceptance criteria verification:

- **D3** — held lock + `memory --settle` → `error: state is locked by unknown
  (age 0s); ...`, exit 1, no traceback (`test_memory_settle_lock_error_is_clean`).
  **Met.**
- **D4** — `init --data short.csv` → `error: need at least 30 bars ...` exit 1,
  no state directory created (`ls: s2: No such file or directory`); a plain
  retry with valid data exits 0 (`test_failed_init_leaves_no_partial_state`).
  **Met.**
- **D5** — `report --number 99` → `error: review #99 not found (1 available)`
  exit 1; `--number 1` and default print the report and exit 0
  (`test_report_number_out_of_range_is_clean`). **Met.**
- **D7** — `serve --state missing --once` → `error: missing/config.json not
  found ...` exit 1, no retry/sleep (`test_serve_fails_fast_on_config_error`).
  **Met.**
- **D9** — mocked `os.open` raising `FileExistsError` → `LockError` raised
  (`test_lock_acquire_race_raises_lock_error`). **Met.**
- **D10** — README wording corrected (state-using commands vs `fetch`). **Met.**

Assumptions: lock-error handling is verified with a pre-created lock file and
a mocked `os.open`; no real multi-process race was reproduced. `LockError`
cycles in `serve` still log `cycle error` and continue (verified by code path
only, not by a dedicated test).

