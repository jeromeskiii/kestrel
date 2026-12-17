# Remediation Report — D8 Verification & Docker Restart Finding (D11)

Follow-up to `docs/remediation-report.md` and `docs/remediation-report-low.md`.
Docker Desktop was started for this check (daemon 29.10.2), so the deferred D8
image build/run verification could finally be executed. It passed — and exposed
one new Medium deployment finding (D11), fixed on the same branch.

## D8 — Docker image build/run verification (was BLOCKED)

| Check | Command | Result |
|---|---|---|
| Image build | `docker build -t kestrel:verify .` (base `python:3.12-slim`) | **PASS** (exit 0) |
| Runtime Python | `docker run --rm kestrel:verify python --version` | `Python 3.12.16` |
| Build context hygiene | `docker run --rm kestrel:verify sh -c 'ls -a /app'` | only project files — no `.git`, `state/`, `data/demo.csv` (`.dockerignore` respected) |
| First boot | `docker run --rm -v <state>:/app/state kestrel:verify sh -c '[ -f state/config.json ] || python -m kestrel init; python -m kestrel serve --interval-hours 24 --once'` | exit 0, `init` 2600 bars, `paper new_trades=31 ledger_trades=31`, `review #1: PROPOSED` |
| Restart (fresh container, same state volume) | same command again | **FAIL before D11 fix** — `error: data file not found: /app/data/demo.csv`, exit 1 |

Railway deployment itself remains unverified (no Railway account/credentials);
`railway.json` validates against its own structure and points at the Dockerfile.

---

## D11 — Container restart fails: synthetic data file is not persisted

- **Severity:** Medium (Confirmed by container execution)
- **Affected:** `Dockerfile` (CMD startup line), `README.md` ("24/7 hosting"
  run instructions), `state/config.json` `data_path` (absolute
  `/app/data/demo.csv`).
- **Impact:** The documented deployment (`docker run -v "$PWD/state:/app/state"
  kestrel`) only persists `state/`. On first boot `init` writes
  `/app/data/demo.csv` into the container's writable layer; `state/config.json`
  persists `data_path: /app/data/demo.csv`. On **any container recreation**
  (redeploy, restart, new `docker run`), init is skipped because the config
  exists, but the data file is gone → `error: data file not found:
  /app/data/demo.csv`, exit 1. With `railway.json`'s
  `restartPolicyType: ON_FAILURE` (max 3 retries) the service crash-loops and
  stops. Evidence: second `docker run` against the same mounted state volume
  printed the error and exited 1.
- **Root cause:** Startup only guards `state/config.json`; nothing recreates
  the data file that was written to the ephemeral container filesystem. The
  README instructions mount only `state/`.
- **Recommended remediation:** Make the Dockerfile startup line regenerate the
  deterministic default synthetic dataset when `data/demo.csv` is missing
  (`generate_synthetic(2600, seed=42)` = identical bytes/values to what `init`
  writes, so the persisted baseline/ledger/memory indices stay valid), and
  document that `data/` can be mounted to persist other datasets. Custom
  datasets referenced by a custom `config.json` are not silently substituted —
  `serve` still fails fast (D7) if a configured real data path is missing.
- **Acceptance criteria:**
  1. Fresh container, empty state volume: first run does `init` + one `serve`
     cycle (31 trades, review #1), exit 0.
  2. Fresh container, same state volume, no data volume: second run exits 0,
     `init` skipped, data regenerated, `new_trades=0`, review #2.
  3. The Dockerfile's real default CMD starts, completes cycle 1 and enters
     its sleep (verified with a bounded `timeout`).
  4. Local shell simulation of the startup line shows the same behavior.
- **Residual risk:** Regeneration covers the default 2600-bar / seed-42
  synthetic dataset only; a container initialised with non-default
  `--bars/--seed` or a custom `data_path` must mount that data (documented).
  Regenerating overwrites `data/demo.csv` inside the container layer, which is
  deterministic for the default config.

## Validation results

Environment: Docker Desktop daemon 29.10.2 (started for this check), Python
3.12.16 inside `python:3.12-slim`; image `kestrel:verify` built from the repo.

| Check | Command | Result |
|---|---|---|
| Image build | `docker build -t kestrel:verify .` | exit 0 |
| Image files | `docker run --rm kestrel:verify sh -c 'ls -a /app'` | project files only; no `.git`, `state/`, `data/demo.csv` |
| Startup line, local shell simulation | fresh; data file deleted; data dir deleted | boot 1: 31 trades, review #1, exit 0; boot 2: regenerated, `new_trades=0`, review #2, exit 0; boot 3: regenerated, `new_trades=0`, review #3, exit 0 |
| Container run #1 (fresh state volume) | `docker run --rm -v <state>:/app/state kestrel:verify sh -c '... serve --once'` | exit 0; `init` 2600 bars; `paper new_trades=31 ledger_trades=31`; `review #1: PROPOSED` |
| Container run #2 (fresh container, same state volume — previously failing) | same command | exit 0; `new_trades=0 ledger_trades=31`; `review #2: PROPOSED`; ledger 31 rows |
| Default CMD (bounded 6s, named container) | `timeout 6 docker run --rm --name kestrel-d11-cmd -v <state>:/app/state kestrel:verify` | cycle 1: `new_trades=0 ledger_trades=31`, `review #3`, `sleeping 24.0h ...`; container removed afterwards |
| Unit suite | `python3 -m pytest tests/ -q -p no:cacheprovider -p no:benchmark` | 23 passed / 0 failed / 0 skipped |

Acceptance criteria: (1) fresh first boot ✅, (2) fresh-container restart with
only `state/` mounted ✅, (3) real default CMD starts, runs cycle 1 and sleeps
✅, (4) local shell simulation ✅ — all met.

Assumptions: bounded default-CMD check used `timeout` to kill the CLI after
6s (the container kept running and was stopped/removed explicitly); Railway's
own deployment/runtime (volume semantics, restart policy behavior) is still
unverified — only `railway.json` structure and the Docker image it points to.
