# Kestrel

Kestrel is a dependency-free Python self-improving trading agent. It implements
the workflow from the video brief *How To Build A Self-Improving AI Trading
Agent*: strategy config → trade ledger → weekly reflection → single-variable
improvement → frozen baseline.

It keeps the video's four pillars (accurate data, 24/7 loop, numeric goals,
feedback loop) and adds fixes for the brief's weaknesses:

- **Read-only by default, single-shot write gate.** Reviews propose; nothing
  changes until you manually flip `mode` to `write`. One write-mode review can
  apply at most one change, then `mode` reverts to `read_only`.
- **Single-writer lock.** Two optimizers cannot mutate the strategy at once.
- **One variable at a time.** Every candidate differs from the current params
  in exactly one field, so attribution stays clean.
- **Realistic costs.** Fee + slippage charged on every entry and exit.
- **No leakage by construction in selection.** Candidates are ranked on a
  validation window; promotion also has to clear a separate out-of-sample test
  gate against the frozen baseline.
- **Numeric goals checked every review** (30d return, Sharpe, max drawdown,
  failure floor).
- **Decision memory** (adapted from Tauric Research's TradingAgents): every
  applied change is logged *before* its outcome with a thesis and falsifier in
  `state/memory.jsonl`; after a fixed observation window it is settled against
  the old params and buy-and-hold, a 2–4 sentence lesson is written, and past
  decisions/outcomes/lessons are recalled into later reviews.
- **Bear case / pre-mortem** before promotion: sample-size shrinkage,
  multiple-comparisons risk, low margin over the runner-up, holdout reuse.
- **Richer risk metrics**: Sharpe, Sortino, Calmar, annualized volatility,
  volatility drag (arithmetic minus geometric/log return, annualized; ≈ σ²/2
  for small i.i.d. returns), max drawdown with dates and recovery, historical
  1-bar VaR95 and expected shortfall.

## Quickstart

Run from this `kestrel/` directory (stdlib only):

```sh
PY=python3

$PY -m kestrel init                 # creates state/, synthetic data (2600 daily bars), baseline
$PY -m kestrel paper                # simulate current strategy on test window -> ledger
$PY -m kestrel review               # read-only: proposes one change, writes report
$PY -m kestrel report --last        # read the markdown review

$PY -m kestrel mode write           # single-shot manual approval gate
$PY -m kestrel review               # applies one change, reverts to read_only
$PY -m kestrel status
```

Or run `sh demo.sh` (uses `state-demo/`).

## Commands

- `init [--data CSV] [--bars N] [--seed S] [--capital C] [--force] [--state DIR]`
- `fetch [SYMBOL] [--interval 1d] [--limit 1000] [--out data/x.csv]` — public Binance klines (Coinbase fallback)
- `backtest [--window all|train|validation|test] [--json]`
- `paper [--window test]` — run the strategy and append new closed trades to `state/ledger.csv` (idempotent: trades already recorded are skipped)
- `mode read_only|write` — single-shot manual gate: `write` lets the next review apply one change, then reverts to `read_only`
- `review [--llm] [--force-unlock]` — weekly reflection under a single-writer lock
- `run [--cycles N] [--window test]` — paper + review cycles (local demo)
- `serve [--interval-hours 24] [--once]` — 24/7 loop, for containers/Railway
- `memory [--settle] [--llm] [--json]` — inspect decisions/outcomes/lessons, settle due decisions
- `advance [--bars 30] [--seed 7]` — demo helper: append synthetic future bars to the data CSV
- `status` — config, params, goals, baseline, ledger, lock
- `report [--last | --number N]` — print a review report
- `unlock [--force]` — clear a stale lock

Baseline parameters remain frozen until promotion, but baseline validation and
test metrics are recomputed for the current data, window boundaries, costs, and
capital on each review. Stops crossed by an opening gap fill at the adverse open
before slippage. An interrupted settlement with an outcome but no lesson is
completed on the next settlement.

## Remaining risks / known limitations

- **High — paper ledger is not a continuous account.** It aggregates distinct
  backtest trades, including potentially overlapping runs. This was not changed
  because existing callers and tests rely on the append contract. Follow up with
  an explicitly versioned continuous-account mode and migration of old ledgers;
  do not interpret its current totals as one account's performance.
- **High — promotion is not transactional across files.** An interruption can
  save a strategy without its decision journal. A safe recovery protocol and
  migration require a separate design; follow up with durable intent and restart
  reconciliation, including fault-injection tests.
- **High — imported bars lack strict financial validation.** Existing CSV loading
  accepts and skips inputs that stricter validation would reject. Changing that
  contract needs an explicit compatibility decision; follow up with a versioned
  strict importer and UTC-normalized timestamps.
- **Medium — serving does not refresh market data.** Existing deployments may
  provide their own updater; automatic fetching or a freshness failure would
  change their contract. Monitor the input file's latest timestamp externally and
  add an opt-in freshness threshold in a follow-up.
- **Medium — shared state is not consistently locked.** Concurrent `paper`,
  `mode`, `advance`, and review operations can race. A shared locking protocol
  requires compatibility and recovery design; operate with a single local writer
  until that is implemented and tested.

All state-using commands accept `--state DIR` (default `state`); `fetch` does not use state.

## What a review does

1. Acquires `state/.lock` (single writer; stale after 2h).
2. Loads config, data, frozen baseline, ledger.
3. Checks numeric goals on validation metrics (30d return, Sharpe, max drawdown,
   failure floor).
4. Builds candidates from the discrete param grid, changing exactly one variable.
5. Ranks candidates on the **validation** window (must have enough trades, stay
   under the max-drawdown goal, and beat baseline Sharpe by ≥ 10% or 0.05).
6. Runs the best candidate on the **test** window as an OOS gate (Sharpe within
   0.10 of baseline, max DD within +5%).
7. Settles any prior decision whose observation window has closed (new params vs
   old params and buy-and-hold), writes a lesson, and recalls past memory.
8. In `read_only`: writes report and proposes. In `write`: applies params,
   bumps version, saves new baseline, records a decision (thesis + falsifier)
   before its outcome is known, and reverts `mode` to `read_only` so the next
   change needs a fresh manual gate.
9. Writes `state/reviews/NNN-review-YYYY-MM-DD.md` and appends `state/history.jsonl`.

## State layout

```
state/
  config.json    mode, version, params, costs, goals, data_path, initial_capital
  baseline.json  frozen params + validation/test metrics
  ledger.csv     closed paper/live trades
  memory.jsonl   append-only decisions, outcomes, lessons
  history.jsonl  every review event
  reviews/       markdown reflection reports
  .lock          single-writer lock
```

## Decision memory

When a change is applied, a `decision` entry is appended to `state/memory.jsonl`
with the variable change, thesis, falsifier, and old/new params. When enough new
bars exist (default 21, `goals.observation_bars`), the next review or `memory
--settle` appends:

- `outcome`: new params' forward return vs old params (counterfactual) and vs
  buy-and-hold over that window.
- `lesson`: 2–4 sentence anti-hindsight lesson (LLM if `--llm` + API key,
  otherwise deterministic).

Recall is cutoff-filtered (only outcomes/lessons whose window has closed at the
current bar) and injected into the review report and LLM context. Inspect with
`python -m kestrel memory`; use `python -m kestrel advance --bars 30` on synthetic
data to simulate new bars arriving so a pending decision settles.

Strategy params: `fast_ma`, `slow_ma`, `min_momentum_pct`, `stop_loss_pct`,
`take_profit_pct`, `position_size_pct`, `vol_target_pct`, `allow_short`.
`vol_target_pct` is 0.0 (fixed `position_size_pct` sizing) by default; when
positive, each new position is sized as `vol_target_pct / trailing realized
volatility` (20-bar annualized lookback, known at the signal bar) capped at
`position_size_pct`. Edit `DEFAULT_GOALS`, `DEFAULT_PARAMS`, `PARAM_GRID`,
`DEFAULT_COSTS` in `kestrel/config.py` to change targets, grid, or friction.
Costs default to 10 bps fee + 5 bps slippage per side.

## Data

- Default: deterministic synthetic regime-switching daily bars.
- Real data: `python -m kestrel fetch BTCUSDT --interval 1d --out data/btc.csv`
  (Binance first; Coinbase fallback caps at ~350 bars) or `init --data your.csv`
  with columns `timestamp,open,high,low,close,volume`.
- `init` stores `data_path` relative to the working directory when the data file
  lives under it (e.g. `data/demo.csv`), so a copied project and state keep
  working after being moved; data outside the working directory is stored as an
  absolute path. Run commands from the directory you initialized in.

## Optional LLM reflection

Set `OPENAI_API_KEY` (plus optional `OPENAI_BASE_URL`, `KESTREL_LLM_MODEL`) and
pass `--llm` to `review`/`run`/`serve`/`memory --settle`. An OpenAI-compatible
chat completion adds a narrative section and writes lessons; the deterministic
chooser still decides changes, and without a key lessons fall back to a
deterministic template. Prompts treat reported data as information, not
instructions, and forbid inventing numbers.

## 24/7 hosting

`Dockerfile` + `railway.json` are included for Railway-style deployment:

```sh
docker build -t kestrel .
docker run -v "$PWD/state:/app/state" -v "$PWD/data:/app/data" kestrel
```

On first boot the container runs `init` (synthetic data) then `serve
--interval-hours 24`. If the default synthetic `data/demo.csv` is missing on a
later boot (container recreated with only `state/` persisted) it is regenerated
deterministically. Mount `state/` always, and `data/` for other datasets (or
point `config.json` at a mounted real-data path). `serve` runs paper + review
once per interval (read-only until you set `write`). `.dockerignore` keeps
`.git/`, local `state/`, CSV data and caches out of the image build context.

## Limits

- Paper/simulated execution only; no broker or exchange wiring.
- The fixed test window is reused as a gate each cycle, so repeated promotions
  can leak holdout information; use walk-forward folds for serious validation.
- Synthetic data has an edge by construction; real markets are harder.
- `paper`/`run`/`serve` re-simulate the fixed test window; the ledger is
  idempotent on trade identity (re-recording the same trade appends nothing and
  reports `new_trades=0`), but it is still a simulated paper log, not an
  execution blotter. Trades identical to previously recorded ones are treated
  as duplicates by design.
- Write mode is single-shot: an applied review persists `mode = read_only`, so
  unattended `serve`/`run` cycles only propose until you re-arm the gate with
  `mode write`.
- Deferred/known: the Docker image build/run is verified (see
  `docs/remediation-report-docker.md`), but a live Railway deployment is not
  (no account/credentials here). Demo artifacts are machine-specific
  (`state/demo`, absolute `data_path`). The CLI assumes a single local user;
  lock/config operations are not hardened against hostile concurrent actors.

## Hardening & validation

Revision `fix/medium-findings` (merged to `main`) fixed the three Medium
findings from `docs/remediation-report.md`: ledger trade duplication on
repeated paper/serve cycles (D1), incomplete `init --force` reset of
memory/reviews (D2), and persistent `write` mode (D6).

Revision `fix/low-findings` fixes the Low findings in
`docs/remediation-report-low.md`: `memory --settle` lock errors print cleanly
(D3), `init` validates data before creating state (D4), `report --number` is
bounds-checked (D5), `serve` fails fast on config errors (D7), and a
lock-acquire race raises `LockError` (D9).

Revision `fix/docker-restart-data` fixes D11, a container-restart bug found
while running the D8 Docker verification: the default synthetic `data/demo.csv`
is now regenerated deterministically on boot when missing, so recreating a
container with only `state/` mounted works. Docker build/run results are in
`docs/remediation-report-docker.md`.

Verify locally:

```sh
python3 -m pytest tests/ -q                        # 23 tests
python3 -m kestrel paper --state state             # run twice: second prints new_trades=0
python3 -m kestrel mode write --state state
python3 -m kestrel review --state state            # APPLIED, then config mode returns to read_only
python3 -m kestrel init --force --state state      # clears memory.jsonl and reviews/*.md
python3 -m kestrel serve --state missing --once    # fails fast: error + exit 1
```

Validation results (Python 3.14.4, pytest 9.1.1): baseline on `main` was
14 passed; after `fix/medium-findings` 18 passed; after `fix/low-findings`
23 passed / 0 failed / 0 skipped / 0 blocked (9 new tests in total, each
failing before its fix and passing after). End-to-end CLI checks confirmed: a
second `paper` reports `new_trades=0` with `ledger_trades` unchanged; repeated
`serve --once` leaves ledger totals unchanged; an applied review leaves
`mode=read_only` and the next review only proposes; `init --force` leaves only
`config.json`, `baseline.json` and an empty `reviews/`, and the next review is
`#1`; a held lock gives a clean `error: state is locked ...`; `init` with a
short CSV leaves no state directory and a valid retry succeeds; `report
--number 99` and `serve --state missing --once` fail fast with exit code 1.
The Docker image builds on `python:3.12-slim` and the container completes
`init` + one `serve` cycle on first boot; a second fresh container with the
same state volume regenerates the data, reports `new_trades=0` and creates
review #2 (verified against Docker Desktop 29.10.2).
