# Kestrel

Kestrel is a dependency-free Python self-improving trading agent. It implements
the workflow from the video brief *How To Build A Self-Improving AI Trading
Agent*: strategy config → trade ledger → weekly reflection → single-variable
improvement → frozen baseline.

It keeps the video's four pillars (accurate data, 24/7 loop, numeric goals,
feedback loop) and adds fixes for the brief's weaknesses:

- **Read-only by default.** Reviews propose; nothing changes until you manually
  flip `mode` to `write`.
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
- **Richer risk metrics**: Sharpe, Sortino, Calmar, max drawdown with dates
  and recovery, historical 1-bar VaR95 and expected shortfall.

## Quickstart

Run from this `kestrel/` directory (stdlib only):

```sh
PY=python3

$PY -m kestrel init                 # creates state/, synthetic data (2600 daily bars), baseline
$PY -m kestrel paper                # simulate current strategy on test window -> ledger
$PY -m kestrel review               # read-only: proposes one change, writes report
$PY -m kestrel report --last        # read the markdown review

$PY -m kestrel mode write           # manual approval gate
$PY -m kestrel review               # applies one change + saves new baseline
$PY -m kestrel status
```

Or run `sh demo.sh` (uses `state-demo/`).

## Commands

- `init [--data CSV] [--bars N] [--seed S] [--capital C] [--force] [--state DIR]`
- `fetch [SYMBOL] [--interval 1d] [--limit 1000] [--out data/x.csv]` — public Binance klines (Coinbase fallback)
- `backtest [--window all|train|validation|test] [--json]`
- `paper [--window test]` — run the strategy and append closed trades to `state/ledger.csv`
- `mode read_only|write` — the manual gate before any strategy write
- `review [--llm] [--force-unlock]` — weekly reflection under a single-writer lock
- `run [--cycles N] [--window test]` — paper + review cycles (local demo)
- `serve [--interval-hours 24] [--once]` — 24/7 loop, for containers/Railway
- `memory [--settle] [--llm] [--json]` — inspect decisions/outcomes/lessons, settle due decisions
- `advance [--bars 30] [--seed 7]` — demo helper: append synthetic future bars to the data CSV
- `status` — config, params, goals, baseline, ledger, lock
- `report [--last | --number N]` — print a review report
- `unlock [--force]` — clear a stale lock

All commands accept `--state DIR` (default `state`).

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
   bumps version, saves new baseline, and records a decision (thesis + falsifier)
   before its outcome is known.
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
`take_profit_pct`, `position_size_pct`, `allow_short`.
Edit `DEFAULT_GOALS`, `DEFAULT_PARAMS`, `PARAM_GRID`, `DEFAULT_COSTS` in
`kestrel/config.py` to change targets, grid, or friction. Costs default to
10 bps fee + 5 bps slippage per side.

## Data

- Default: deterministic synthetic regime-switching daily bars.
- Real data: `python -m kestrel fetch BTCUSDT --interval 1d --out data/btc.csv`
  (Binance first; Coinbase fallback caps at ~350 bars) or `init --data your.csv`
  with columns `timestamp,open,high,low,close,volume`.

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
docker run -v "$PWD/state:/app/state" kestrel
```

On first boot the container runs `init` (synthetic data) then `serve
--interval-hours 24`. Mount `state/` and point `config.json` at your data.
`serve` runs paper + review once per interval (read-only until you set `write`).

## Limits

- Paper/simulated execution only; no broker or exchange wiring.
- The fixed test window is reused as a gate each cycle, so repeated promotions
  can leak holdout information; use walk-forward folds for serious validation.
- Synthetic data has an edge by construction; real markets are harder.
