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
- **Execution cost gate** (`kestrel/cost_engine.py`). Set
  `costs.min_edge_cost_multiple` (e.g. `2.0`) to block new entries and flips
  unless the signal edge is at least that multiple of expected round-trip cost
  (fees + slippage both sides, plus one day of funding). Off by default (`0`).
  Backtests and live cycles use the same rule. Backtest metrics now report
  `gross_pnl_total`, `net_pnl_total`, and `avg_gross_bps` / `avg_cost_bps` /
  `avg_net_bps` per trade. By default the edge is the MA gap, a trend-strength
  proxy. `kestrel/edge_model.py` fits a calibrated gap -> forward-return line on
  the training window only; it is used in the `edge` report and is not wired
  into live trading.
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
- **Broker execution layer**: a `BrokerAdapter` seam plus a persistent
  simulated `PaperBroker` for entry/stop-loss/take-profit bracket orders,
  partial fills, rejects, retries with idempotent client order IDs, tick/lot/
  min-notional constraints, and broker position/balance reconciliation on
  startup and every cycle.
- **Live data loop**: scheduled closed-bar refresh in `serve`/`run` (paginated
  exchange fetch, UTC-normalized, deduped, gap-checked) with a fail-closed
  staleness gate so cycles never trade on an old CSV; `refresh` command and
  closed-only `fetch` with Binance pagination past 1000 bars.
- **Live position state machine**: `serve`/`run`/`live` advance a persistent
  state (`state/live_state.json`) tracking current position, entry price,
  resting stop-loss/take-profit open orders, cash and equity across restarts.
  It acts at most once per newly closed daily bar (repeated cycles after the
  same close are no-ops) instead of replaying `backtest_window()` every cycle.
- **Real account ledger**: append-only broker fills (`state/fills.csv`) feed a
  continuous single-account snapshot (`state/account.json`) with cash,
  positions, average cost, realized/unrealized P&L, fees, equity and equity
  curve. Goals and weekly review score these live account metrics instead of a
  re-run backtest.
- **Hard risk controls / kill switch**: max position notional, max daily loss,
  max orders/day, failure-floor halt and max-drawdown auto-stop, reconciliation
  mismatch auto-halt, and a manual halt flag (`halt`/`resume`/`risk`) persisted
  in `state/HALT`/`state/risk.json`. Sizing reserves entry fees so full-size
  `position_size_pct=1.0` cannot spend more than cash.
- **Instrument/venue consistency + realistic fees**: default is long-only spot
  (`allow_short=false`, spot rejects shorts in broker/execution/live/review),
  with optional futures/margin venues that permit shorts and model per-day
  funding. Retail-conservative fee defaults are 25 bps + 10 bps slippage (not
  the optimistic 10 bps), with per-venue schedules selectable at `init` time.
- **Crash/concurrency safety**: single-writer lock spans the whole order/live/
  review cycle; promotions use a durable `state/promotion_intent.json` with
  idempotent replay/recovery on restart; broker order vs local state recovers
  via deterministic client order IDs, broker fill recovery in reconcile, and
  no-double-order retry lookups.
- **Ops & security**: API keys live only in env/macOS Keychain (never config),
  trade-only/no-withdrawal policy and IP allowlist are audited and enforced on
  trading paths; `monitor`/`alerts` emit and persist alerts for order errors,
  stale data, stuck locks, drawdown/failure breaches and reconciliation
  mismatches; `init --tiny` starts with $100 capital and tight risk caps.

## Quickstart

Run from this `kestrel/` directory (core is stdlib-only; live Hyperliquid
trading needs `pip install -r requirements.txt`):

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

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on pushes to `main` and on
pull requests:

- Python 3.12
- Ruff `0.15.13` (`python -m ruff check .`)
- Unit tests (`python -m unittest discover -s tests -v`)

The workflow has read-only contents permission and cancels superseded runs.
Branch protection may be unavailable on private/free plans, so green checks
are advisory until required checks are enabled.

## Commands

- `init [--data CSV] [--bars N] [--seed S] [--capital C] [--force] [--state DIR] [--tiny] [--ip-allowlist CIDRS] [--api-key-source env|keychain] [--source synthetic|file|binance|coinbase|hyperliquid] [--venue retail_conservative|binance_spot|coinbase_spot|kraken_spot|binance_usdm|retail_futures|hyperliquid] [--hyperliquid-network mainnet|testnet] [--allow-short] [--symbol S] [--interval I] [--refresh] [--max-staleness-bars N]` — `--allow-short` is rejected on spot venues; futures/margin venues enable it plus funded shorting; `--tiny` sets $100 capital and tight caps
- `fetch [SYMBOL] [--interval 1d] [--limit 1000] [--out data/x.csv] [--source auto|binance|coinbase|hyperliquid]` — fetch closed bars only; Binance pages backwards via `endTime` past 1000 bars, Hyperliquid uses `candleSnapshot` (Coinbase fallback single-page)
- `refresh [--source binance|coinbase|hyperliquid] [--symbol S] [--interval I] [--max-staleness-bars N] [--json]` — fetch closed bars into the state CSV, dedupe/gap-check, and fail closed if stale
- `backtest [--window all|train|validation|test] [--json]`
- `edge-register [--challenger state-challenger] [--name NAME] [--horizon 20] [--multiple 2] [--data PATH] [--symbol SYM]` — freeze a paper challenger: copies the champion config (paper broker, gate on, frozen edge model fit on all bars so far), snapshots the bars, and writes `PREREG.json` with the data hash and decision rules. Never overwrites an existing registration. `--data`/`--symbol` register a challenger on another market (e.g. `--data data/hl_eth.csv --symbol ETH --challenger state-challenger-eth`).
- `edge [--horizon 10] [--folds 4] [--json]` — walk-forward test of the cost gate: gate off vs gap-as-edge vs fitted edge model, each fold fit on the past and tested on the next block
- `drift [--data PATH] [--window 120] [--json]` — read-only regime-drift check of the frozen `edge_model` in the state config. Splits bars into blocks, compares the frozen prediction with realized signed forward returns (residual, overlap-adjusted t, refit slope), and reports `ok` / `watch` (t ≤ -1) / `alert` (t ≤ -2) from the latest out-of-sample block. Reports `no_oos_data` until bars exist past the freeze. Never writes state.
- `research [--dataset NAME=PATH ...] [--horizon 20] [--folds 4] [--cost-multiples 1,1.5,2] [--bootstrap-iters 1000] [--seed 42] [--json]` — read-only parallel research pipeline (walk-forward, multi-asset pooling, cost stress, and horizon-matched block bootstrap). Never writes to `state/` or `state-challenger/`.
- `regime [--dataset NAME=PATH ...] [--vol-window 20] [--folds 4] [--cost-multiples 1,1.5,2] [--bootstrap-iters 1000] [--seed 42] [--json]` — read-only regime-conditioned trend test: causal realized-vol terciles fit strictly on each walk-forward training window, bar-by-bar return attribution with block-bootstrap CIs, entry-gated trade arms, cost stress, and cross-asset pooling. Never writes state.
- `funding-fetch [--symbols BTC,ETH,SOL] [--start 2023-01-01] [--end YYYY-MM-DD] [--out-dir data]` — fetch Hyperliquid hourly funding history and aggregate to daily bps CSVs (`funding_<symbol>.csv`).
- `funding [--dataset NAME=BARS_CSV,FUNDING_CSV ...] [--lookback 7] [--folds 4] [--cost-multiples 1,1.5,2] [--funding-multiple 1.0] [--bootstrap-iters 1000] [--seed 42] [--json]` — read-only funding-carry test: trailing-funding signal, naked short vs delta-neutral (spot leg proxied by the perp close, both legs pay costs), walk-forward folds, block-bootstrap CIs, cost stress, and equal-weight cross-asset pooling. Never writes state.
- `paper [--window test]` — legacy historical window simulation: replay `backtest_window()` and append new closed trades to `state/ledger.csv` (idempotent: trades already recorded are skipped). The live loop (`serve`/`run`/`live`) uses the position state machine and continuous account ledger instead.
- `live [--bootstrap latest|all] [--refresh] [--source S] [--symbol S] [--interval I] [--json]` — advance the persistent live position state machine through newly closed bars once; its fills feed the continuous account ledger
- `position [--json]` — show persisted live position, entry price, open orders, cash and equity
- `account [--sync] [--json]` — show continuous fill-based account P&L/metrics (equity, net P&L, 30d return, Sharpe, max DD, positions); `--sync` ingests pending broker fills first
- `halt [--reason TEXT]` — set the manual kill-switch halt flag (`state/HALT`)
- `resume` — clear manual and automatic risk halts (`state/HALT` + `state/risk.json`)
- `risk [--json]` — evaluate and show risk limits, daily loss/orders, drawdown, failure floor and halt reasons
- `security-check [--require-keys] [--json]` — audit secret handling, trade-only/no-withdrawal policy, IP allowlist and launch capital/cap limits
- `monitor [--json]` — check stale data, stuck lock, drawdown/failure breach and order errors; emit alerts (exit 1 on issues)
- `alerts [--limit N] [--json]` — show persisted alerts from `state/alerts.jsonl`
- `order <buy|sell> --qty N [--symbol S] [--type market|limit] [--price P] [--stop-loss P] [--take-profit P] [--intent-key K] [--mark-price P] [--json]` — place a bracket order (entry + stop-loss + take-profit) through the execution layer
- `cancel <client-order-id> [--json]` — cancel a resting order idempotently
- `reconcile [--json]` — reconcile broker positions, balances, and open orders with local execution state
- `mode read_only|write` — single-shot manual gate: `write` lets the next review apply one change, then reverts to `read_only`
- `review [--llm] [--force-unlock]` — weekly reflection under a single-writer lock
- `run [--cycles N] [--window test] [--refresh] [--source S] [--symbol S] [--interval I] [--max-staleness-bars N]` — paper + review cycles (local demo)
- `serve [--interval-hours 24] [--once] [--refresh] [--source S] [--symbol S] [--interval I] [--max-staleness-bars N]` — 24/7 loop: data refresh/gate + reconcile + paper + review, then sleep
- `memory [--settle] [--llm] [--json]` — inspect decisions/outcomes/lessons, settle due decisions
- `advance [--bars 30] [--seed 7]` — demo helper: append synthetic future bars to the data CSV
- `status` — config, params, goals, baseline, ledger, lock
- `report [--last | --number N]` — print a review report
- `unlock [--force]` — clear a stale lock
- `wallet [ADDRESS] [--days N] [--max-fills N] [--network mainnet|testnet] [--refresh] [--out DIR] [--fee-bps B] [--no-twap] [--no-timing] [--timing-days N] [--no-latency] [--latency-days N] [--json]` — stdlib-only forensic analysis of any Hyperliquid wallet (no key needed)

## Wallet forensic analysis

`python -m kestrel wallet 0xWALLET` answers the same three questions as a
Polymarket wallet report, for Hyperliquid perps:

1. **What does it do?** — fills, volume, maker/taker, sizing, long/short bias,
   entry timing vs prior 15m/1h/4h/12h/24h moves, and seconds-level latency
   alignment vs Binance 1s klines.
2. **Skill or luck?** — reconstructed round-trip trades, win rate, profit
   factor, t-test p-value, coin-flip test, concentration, fee sensitivity.
3. **Does it still work?** — closedPnl − fees + funding, fee drag, recent 30d
   vs prior 30d, drawdown, daily Sharpe, BTC vol-regime dependence, live
   positions and account state.

Uses only the public Hyperliquid info API + Binance Vision 1s files; caches
under `data/wallet_cache/` and writes `reports/<address>/report.md`,
`metrics.json`, and dependency-free `charts.svg`. If `ADDRESS` is omitted it
falls back to `KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS`. Use `--days 0` for full
history; `--network testnet` for testnet wallets.

Verify:

```sh
python3 -m pytest tests/test_wallet.py -q -p no:cacheprovider
python3 -m kestrel wallet 0xWALLET --days 90 --quiet
# optional faster path (skips Binance 1s + HL candle timing):
python3 -m kestrel wallet 0xWALLET --no-latency --no-timing --json
```

Validation (2026-12-17, Python 3.14.4 / pytest 9.1.1):
- Unit/CLI coverage in `tests/test_wallet.py` (round-trips, flips, skill
  metrics, report/charts paths, CLI wiring) — included in full suite
  **183 passed / 0 failed**.
- Live smoke against public Hyperliquid wallet `0x5661…cbf5` (no key): report
  + `metrics.json` + `charts.svg` written under `reports/<address>/` using
  public info API fills/funding/account state and Binance Vision 1s latency
  alignment.

Baseline parameters remain frozen until promotion, but baseline validation and
test metrics are recomputed for the current data, window boundaries, costs, and
capital on each review. Stops crossed by an opening gap fill at the adverse open
before slippage. An interrupted settlement with an outcome but no lesson is
completed on the next settlement.

## Remaining risks / known limitations

- **Low — legacy `paper` ledger remains a backtest-window log.** Live
  account P&L/goals use the fill-based continuous account (`account.json` /
  `fills.csv`), but `paper --window` still appends closed backtest trades to
  `ledger.csv` for backward compatibility. Do not interpret `ledger.csv` totals
  as one account's live performance.
- **High — imported bars lack strict financial validation.** Existing CSV loading
  accepts and skips inputs that stricter validation would reject. Changing that
  contract needs an explicit compatibility decision; follow up with a versioned
  strict importer that rejects bad rows. (Timestamps are UTC-normalized and live
  freshness is enforced by the live data loop.)
- **Low — live refresh depends on public exchange endpoints.** Synthetic demo
  data (default) skips the live gate; live sources (`binance`/`coinbase` or
  `--refresh`) page Binance past 1000 rows, while Coinbase stays single-page
  (~350 bars). There is no API-key auth or explicit rate-limit backoff, and a
  fetch/gap/stale failure aborts the cycle (serve startup exits 1) instead of
  trading on old data.
- **Medium findings FIND-1 (no serving data refresh/staleness gate) and FIND-2
  (inconsistent shared-state locking / non-transactional promotion) are
  remediated** on branch `fix/medium-remediation`; see
  `docs/remediation-report.md` Round 2 for acceptance evidence and residual
  risks. Remaining Medium-severity residual risks are tracked there and in the
  Ops/Crash sections above.
- **Low — `wallet` forensics are research-only and not wired into execution.**
  Assumptions: public Hyperliquid info + Binance Vision only (no trading key);
  round-trips reconstructed from fills/`startPosition` (flips/scaling/API gaps
  are best-effort); skill t-test assumes independent trades; fills default-capped
  at 30k most recent; current UTC Binance 1s day may be missing until published;
  coins without a Binance USDT pair skip latency alignment. Deferred: Hyperdash
  PnL-cohort wallet ranking as a Kestrel signal, pair-lock (perp-irrelevant),
  and any live-execution coupling to wallet scores.

All state-using commands accept `--state DIR` (default `state`); `fetch` does not use state.

## What a review does

1. Acquires `state/.lock` (single writer; stale after 2h).
2. Loads config, data, frozen baseline, ledger.
3. Checks numeric goals on live continuous-account metrics (30d return, Sharpe,
   max drawdown, failure floor); validation backtest metrics are used only for
   candidate ranking.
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
  ledger.csv     legacy historical backtest-window trade log (`paper` compatibility)
  fills.csv      append-only broker/live fills journal (idempotent by fill_id)
  account.json   continuous single-account snapshot (cash, positions, P&L, equity curve)
  memory.jsonl   append-only decisions, outcomes, lessons
  history.jsonl  every review event
  reviews/       markdown reflection reports
  execution.json local execution state (orders, positions, balances, last reconcile)
  broker.json    paper broker state (orders, fills, positions, balances, mark prices)
  live_state.json live position state machine (position, entry, open orders, cash, equity, cadence marker)
  risk.json      risk state (auto-halt reasons, daily equity baseline, orders/day, last check)
  HALT           manual kill-switch flag file
  promotion_intent.json durable promotion intent (pending/committed artifacts for crash recovery)
  alerts.jsonl   append-only monitor/security/order/risk alert journal
  monitor.json   last monitor check report
  data_status.json last data refresh/freshness/gap report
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
`DEFAULT_COSTS`, `DEFAULT_EXECUTION`, `DEFAULT_RISK` in `kestrel/config.py` to
change targets, grid, friction, execution, or risk limits.
Costs default to a retail-conservative 25 bps fee + 10 bps slippage per side
(see venue fee schedules below; the old 10 bps assumption was optimistic for
retail tiers).

## Data

- Default: deterministic synthetic regime-switching daily bars (`data.source =
  synthetic`; skips the live fetch/staleness gate for demos).
- Real data: `python -m kestrel fetch BTCUSDT --interval 1d --limit 2000 --out
  data/btc.csv` fetches closed bars only (Binance paginates past its 1000-row
  page cap; Coinbase fallback caps at ~350 bars). CSV columns are
  `timestamp,open,high,low,close,volume`; timezone-aware timestamps are
  converted to UTC.
- `init --data your.csv` sets `data.source = file` (static CSV, freshness/gaps
  validated on live cycles). Use `--source binance|coinbase --refresh` (or
  config `data.refresh_enabled = true`) to enable scheduled exchange fetches.
- `init` stores `data_path` relative to the working directory when the data file
  lives under it (e.g. `data/demo.csv`), so a copied project and state keep
  working after being moved; data outside the working directory is stored as an
  absolute path. Run commands from the directory you initialized in.

## Live data loop

`kestrel/live_data.py` handles scheduled refreshes and the fail-closed data
gate:

- **Scheduled fetch (closed bars only):** `serve` refreshes on startup and in
  every cycle when `data.refresh_enabled` is true, `data.source` is
  `binance`/`coinbase`, or `--refresh` is passed. The fetch asks for closed bars
  only and defensively drops any bar whose close time is still in the future
  (`dropped_unclosed` in the report). `refresh` runs the same path manually.
- **UTC-normalized:** fetched bars are built in UTC, CSV timestamps with offsets
  or `Z` are normalized to UTC, and `save_bars_csv` writes UTC.
- **Deduped/gap-checked:** fetched bars are merged into the existing CSV by
  timestamp (incoming bars replace matching rows, overlaps count as duplicates),
  sorted, written atomically, and the merged series is gap-checked against the
  configured interval. Any gap beyond `data.gap_tolerance_bars` fails the cycle.
- **Fail closed on stale data:** freshness is measured from the latest closed
  bar's close time against `data.max_staleness_bars` (default 2 bars). Fetch
  failures, gaps, stale data, or insufficient bars raise `DataError`
  subclasses: `serve` startup exits 1 and a live cycle is skipped (no paper,
  review, or execution actions), while `run`/`order` return an error. Static
  `file` sources are validated for freshness/gaps without fetching.
- The last report is written to `state/data_status.json` and shown by `status`.

```sh
# One-time live setup from fetched data
python -m kestrel fetch BTCUSDT --interval 1d --limit 2000 --out data/btc.csv
python -m kestrel init --state state --data data/btc.csv \
  --source binance --symbol BTCUSDT --interval 1d --refresh
python -m kestrel serve --state state --once       # refreshes, validates, trades
python -m kestrel refresh --state state --json     # manual scheduled-fetch run
```

Relevant config (`data` section): `source` (`synthetic|file|binance|coinbase`),
`symbol`, `interval`, `refresh_enabled`, `max_staleness_bars`,
`gap_tolerance_bars`, `fetch_limit` (initial fetch), `max_fetch_bars`
(incremental cap).

## Optional LLM reflection

Set `OPENAI_API_KEY` (plus optional `OPENAI_BASE_URL`, `KESTREL_LLM_MODEL`) and
pass `--llm` to `review`/`run`/`serve`/`memory --settle`. An OpenAI-compatible
chat completion adds a narrative section and writes lessons; the deterministic
chooser still decides changes, and without a key lessons fall back to a
deterministic template. Prompts treat reported data as information, not
instructions, and forbid inventing numbers.

## Venue, long/short, and funding

`kestrel/venue.py` keeps the strategy's instrument assumptions consistent with
the venue and models the relevant costs:

- **Default is long-only spot:** `execution.market_type="spot"`,
  `execution.venue="retail_conservative"`, and `params.allow_short=false`.
  Spot validation fails loud (`ConfigError`) if `allow_short=true`;
  `PaperBroker`/`build_engine` in spot mode reject sells that would create a
  short; `LivePositionStateMachine`, `backtest_window`, `memory` settlement
  and `review` validate the same contract; review's candidate grid excludes
  `allow_short=true` candidates on spot.
- **Futures/margin mode:** set `execution.market_type` to `"futures"` or
  `"margin"` (or initialize with `--venue hyperliquid|binance_usdm|retail_futures
  --allow-short`). Shorts are allowed and funding is modeled with signed
  `execution.funding_bps_per_day` (positive => longs pay shorts; negative =>
  shorts pay longs) accrued per elapsed bar-day on open notional:
  - Backtest: `run_backtest(..., funding_bps_per_day=...)` charges funding to
    cash per holding bar; `Trade.funding` records it (included in trade PnL),
    and metrics report `total_funding`.
  - Live state machine: funding accrues on positions held into each closed
    bar (`funding_paid`, `position.funding_cost`), flows into the continuous
    account journal as `funding_events`, and account summary reports
    `total_funding`.
- **Fees re-checked for retail:** `DEFAULT_COSTS` is now 25 bps fee + 10 bps
  slippage per side. Named venue profiles live in `VENUE_FEE_SCHEDULES` and can
  be applied with `init --venue ...`:

  | venue | market | fee/side | slippage | funding |
  |:--|:--|--:|--:|--:|
  | `retail_conservative` (default) | spot | 25 bps | 10 bps | n/a |
  | `binance_spot` (VIP0 example) | spot | 10 bps | 5 bps | n/a |
  | `coinbase_spot` (retail tier) | spot | 60 bps | 10 bps | n/a |
  | `kraken_spot` | spot | 26 bps | 10 bps | n/a |
  | `binance_usdm` | futures | 5 bps | 5 bps | 3 bps/day |
  | `retail_futures` | futures | 10 bps | 10 bps | 3 bps/day |
  | `hyperliquid` | futures | 4.5 bps | 5 bps | 3 bps/day |

  Actual account tiers differ (VIP level, maker/taker, BNB/staking discounts);
  edit `costs.fee_bps`/`costs.slippage_bps` or add a schedule to match your venue.
- **Hyperliquid live adapter:** `--venue hyperliquid` sets
  `execution.broker="hyperliquid"`, `market_type="futures"`,
  `quote_currency="USDC"`, and defaults to `testnet` unless
  `--hyperliquid-network mainnet` is passed. Credentials come from
  `KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS` (main/owner address) and
  `KESTREL_HYPERLIQUID_API_PRIVATE_KEY` (approved agent/API wallet private
  key; trade-only, no withdrawal). The adapter signs orders with the
  `hyperliquid-python-sdk`, maps Kestrel client ids to deterministic cloids,
  routes protective stop/take-profit trigger orders, and persists
  oid/cloid metadata in `state/hyperliquid.json`. In Hyperliquid broker mode
  the live state machine submits real bracket orders and cancels the resting
  sibling when an exchange-side stop/take-profit fills.

## Ops and security

- **Secrets only in env / Keychain:** `security.api_key_source` is `env` or
  `keychain` (`KESTREL_API_KEY` / `KESTREL_API_SECRET`, or macOS
  `security find-generic-password -s kestrel -a <env-name> -w`). Inline secret
  fields in config (`api_key`, `api_secret`, `secret`, `password`, etc.) are
  rejected, credentials are never printed (status is presence/redacted only),
  and `security-check --require-keys` verifies they exist without exposing
  values. For Hyperliquid, require-keys checks `KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS`
  and `KESTREL_HYPERLIQUID_API_PRIVATE_KEY` (or the configured env names) from
  the same env/keychain source.
- **Trade-only permissions, no withdrawal:** `security.trade_only=true` and
  `security.withdrawal_enabled=false` are enforced; env permission metadata
  containing withdraw/transfer/payout scopes is rejected.
  `validate_key_safety(...)` is a hard fail-closed gate on `order`/execution,
  live state machine and review paths.
- **IP allowlist:** `security.ip_allowlist` accepts IPv4/IPv6 CIDRs, is parsed
  and validated (`parse_ip_allowlist`, `is_ip_allowed`), and is required by
  default (`require_ip_allowlist=true`) in `security-check`. Exchange-side key
  IP restriction must also be set in the venue account settings.
- **Monitoring/alerts:** `kestrel/monitor.py` writes append-only JSON alerts to
  `state/alerts.jsonl` (optional best-effort webhook via
  `ops.alert_webhook_url`). `monitor` checks stale/gapped data, stuck locks
  (age > `ops.lock_stuck_seconds` or dead holder pid), drawdown/daily/failure
  breaches, and rejected order errors. Alerts are also emitted at the source:
  stale/fetch-failed data, order rejects/risk blocks/retry exhaustion,
  drawdown/failure-floor breaches, reconciliation mismatches, stuck-lock
  errors, and failed security checks. `alerts` shows the journal and `status`
  includes `security` audit plus `ops.alerts_count`.
- **Start tiny with a tight cap:** `init --tiny` sets $100 capital,
  `max_position_notional=25`, `max_daily_loss_pct=2`, `max_orders_per_day=3`,
  `max_drawdown_pct=5`, `failure_floor_pct=-5`. Launch-limit checks in
  `security-check` require capital ≤ `ops.max_launch_capital` (250), position
  notional ≤ `ops.max_launch_position_notional` (50), and orders/day ≤
  `ops.max_launch_orders_per_day` (5) until you explicitly relax them.

## Crash and concurrency safety

- **Whole-cycle lock:** the `state/.lock` single-writer lock now wraps the full
  order/live cycle rather than only review: `order`, `cancel`, `reconcile`,
  `live`, `paper`, `mode`, `refresh`, `halt`/`resume`/`risk`, `account --sync`,
  `memory --settle`, `serve` startup and each serve/run cycle (which calls
  `run_review(..., under_lock=True)` instead of nested locking). A concurrent
  command fails cleanly with `LockError: state is locked ...` instead of racing
  broker/account/config writes.
- **Durable promotion intent:** write-mode promotion builds a complete plan
  first (new config, recomputed baseline, decision journal entry, report
  content/path, history entry) and writes `state/promotion_intent.json` with
  `status="pending"`, then applies each artifact idempotently (config,
  baseline, memory decision deduped by id, report file overwrite, history
  deduped by `promotion_id`) and marks the intent `committed`. An interruption
  at any step leaves the intent pending; `reconcile_promotions(...)`—called on
  restart by `run_review`, `order`, `live`, `reconcile`, `serve` startup,
  `status` when pending, `paper`, `mode`, `refresh`, `memory --settle`—replays
  the stored plan to completion without duplicating journal/history entries.
- **Broker order/local state recovery:** order retries reuse deterministic
  client order IDs and look up an existing broker order before resubmitting, so
  a crash after broker acceptance adopts the existing entry/order instead of
  double-ordering; missing protection after a crash is completed on retry.
  `ExecutionEngine.reconcile()` recovers broker fills/terminal orders that are
  missing from local execution state (`recovered_order` discrepancy) and adopts
  open orders, so restart reconciliation reconstructs local state from broker
  truth.

## Hard risk controls / kill switch

`kestrel/risk.py` enforces hard pre-trade limits and a persistent kill switch
(`state/risk.json` + manual `state/HALT` flag):

- **Config (`risk`):** `max_position_notional` (projected signed position
  notional per symbol), `max_daily_loss_pct` (intraday equity loss vs prior
  close/initial baseline), `max_orders_per_day` (risk-increasing orders; reduce-
  only protective/exits are exempt), `max_drawdown_pct` (auto-stop when account
  max drawdown reaches limit), and `failure_floor_pct` (auto-stop when live
  total return is at/below the floor — no longer only a report check).
- **Pre-trade gate:** `check_order_allowed(...)` runs before every non-reduce-
  only order in `ExecutionEngine` and live position entries: blocks while
  halted, enforces max position notional and max orders/day. Reduce-only orders
  (stop-loss/take-profit/exits) remain allowed while halted or at the order cap
  so risk can always be reduced. `LivePositionStateMachine` also caps opening
  notional at `max_position_notional`.
- **Auto-stops:** `evaluate_risk(...)` updates daily baseline/orders and records
  automatic halts for `max_daily_loss`, `max_drawdown`, and `failure_floor`;
  `ExecutionEngine.reconcile()` records a `reconciliation_mismatch` auto-halt
  whenever reconciliation reports discrepancies/unprotected positions. Auto-
  halts persist across restarts until acknowledged with `resume`.
- **Manual halt:** `halt [--reason]` writes `state/HALT`; `resume` removes it
  and clears auto-halt reasons. `risk` and `status.risk` show halted state,
  reasons, daily loss/orders and limits. While halted, review write-mode
  promotions are blocked (`HALTED` decision/report line).
- **Sizing fix:** entry notional now reserves the entry fee
  (`notional = cash * size_pct / (1 + fee_rate)`) in both backtest and live
  state-machine sizing, so `position_size_pct=1.0` can no longer spend more
  cash than available or push the continuous account negative on entry.

## Real account ledger (fill-based, continuous)

`kestrel/account.py` replaces closed-trade aggregation with one continuous
account built from broker fills:

- **Fill journal:** `state/fills.csv` is append-only and deduplicated by
  `fill_id` (idempotent replays). Each row carries `fill_id`, `ts`,
  `order_id`, `client_order_id`, `symbol`, `side`, `quantity`, `price`, `fee`,
  `purpose`, `reduce_only` and `source`.
- **Broker fills:** `PaperBroker` emits a `Fill` for every execution (entry,
  exit, partial fill, stop-loss/take-profit trigger), exposed through
  `BrokerAdapter.get_fills()`. `order`, `reconcile`, `account --sync` and each
  `serve`/`run` cycle call `sync_account_from_broker(...)` to ingest them.
  `LivePositionStateMachine` fills (tagged `source=live_state`) and per-bar
  marks are batched via `record_account_events(...)`.
- **Continuous account:** `state/account.json` stores cash (buys pay notional +
  fee, sells receive notional - fee), signed positions with average cost and
  marks, realized P&L on reducing fills, fees, unrealized P&L, equity
  (`cash + sum(quantity * mark)`), closed-fill trade results and an equity
  curve. There is one account, so overlapping/unrealized P&L is never
  double-counted. For mark-to-market perp brokers, `cash` is available perp
  margin and `equity` is the broker's perp account value; position notional is
  **not** added to collateral. First sync of a new account adopts that value as
  `initial_capital` in both config and account. An explicit testnet reset can
  set `execution.account_fills_since` (UTC timestamp) to exclude pre-baseline
  broker fills; keep the old journal archived before starting a new epoch.
- **Metrics:** `account_summary(...)` derives net P&L (`equity - initial
  capital`), total return, 30d return, Sharpe (from equity-curve returns),
  max drawdown, win rate/profit factor and fees.
- **Live scoring in goals/review:** `goal_checks` in review receives the live
  `account_summary` metrics (not baseline validation backtest metrics). The
  review report has "Numeric goals vs live account" and "Live account ledger
  (fill-based, continuous)" sections; baseline validation/test metrics remain
  only as a reference for candidate selection. `run_review` returns
  `goal_checks` and `live_account` and records them in history.

Legacy `state/ledger.csv` remains for `paper --window` replay compatibility;
it is not the source of truth for live goals or review scoring.

## Live position state machine

`kestrel/live_state.py` replaces per-cycle `backtest_window()` replay in the
live loop with a persistent state machine stored in `state/live_state.json`.

- **Persisted across restarts:** current `position` (`side`, `units`,
  `entry_price`, `entry_time`, `stop_loss`, `take_profit`), top-level
  `entry_price`, resting `open_orders` (stop-loss and take-profit orders with
  deterministic `client_order_id`s), `closed_orders` history, `cash`, `equity`,
  `mark_price`, `realized_pnl`, `unrealized_pnl`, `fees_paid`,
  `last_processed_bar_ts` / `last_processed_bar_close_ts`, `bars_processed`,
  `closed_trades` and `last_action`/`last_decision`. Writes are atomic.
- **Daily-close cadence:** only closed bars are eligible (`now >= bar open +
  interval`). Each bar is processed at most once, keyed by its UTC open
  timestamp, so repeated `serve` cycles after the same daily close are no-ops
  (and an unclosed current candle is ignored until it closes). If several
  closed bars arrived while offline they are processed sequentially once each.
- **Bootstrap:** `serve`/`run` use `bootstrap=latest` so a fresh state evaluates
  the latest closed bar once (history is used for indicator warm-up) rather
  than replaying thousands of historical trades. `live --bootstrap all` replays
  all closed history; `live` defaults to `latest`.
- **Strategy/orders:** uses the current strategy params (fast/slow SMA,
  momentum gate, short allowance, fixed or volatility-targeted sizing) at the
  bar close; entries/exits fill at the close with configured fees/slippage;
  resting stop-loss/take-profit orders trigger on later bars' OHLC with the
  conservative stop-loss-wins-ties and adverse gap-open rules; exits append
  closed trades to `ledger.csv` idempotently.
- **Inspection:** `position` prints the persisted state; `status` includes a
  `live` summary; a corrupt state file fails loudly (`LiveStateError`).
- The state machine is a simulated portfolio (close-based fills); the execution
  layer's `PaperBroker` in `broker.json` remains the separate order-routing
  account for `order`/`cancel`/`reconcile`.

## Execution layer

`kestrel/broker.py` defines the `BrokerAdapter` interface
(`get_instrument`, `get_balances`, `get_positions`, `get_open_orders`,
`get_order`, `place_order`, `cancel_order`) and ships `PaperBroker`, a
persistent simulated broker storing its account state in `state/broker.json`.
`kestrel/hyperliquid.py` implements a live `HyperliquidBroker` (signed via
`hyperliquid-python-sdk`) wired into `build_engine` when
`execution.broker="hyperliquid"`; credentials are required only for the live
broker path, so paper/backtest/review remain usable offline.

```sh
# Place an entry with protective stop-loss and take-profit
python -m kestrel order buy --qty 0.5 --stop-loss 95 --take-profit 110 --intent-key btc-2026-01-01

# Inspect/cancel/retry
python -m kestrel reconcile --json
python -m kestrel cancel <client-order-id>
python -m kestrel order buy --qty 0.5 --stop-loss 95 --take-profit 110 --intent-key btc-2026-01-01 --json
```

- **Constraints:** each instrument declares `tick_size`, `lot_size`, and
  `min_notional` under `execution.instruments` (with top-level `tick_size`,
  `lot_size`, `min_notional` fallback for `execution.symbol`). Quantities are
  floored to the lot step, prices are rounded onto the tick grid, orders below
  min notional are rejected, and `PaperBroker` re-validates every order.
- **Idempotent client order IDs:** the execution layer derives deterministic
  `kst-<hash>` client IDs from `intent_key` + leg (`entry`, `stop_loss`,
  `take_profit`). Retries reuse the same ID, `PaperBroker` returns an existing
  order for a matching duplicate and rejects conflicting reuse, and the engine
  looks up an accepted order by client ID after a lost acknowledgement instead
  of placing a duplicate. Re-running `order` with the same `--intent-key`
  returns the existing bracket (or fills in missing protection after a crash).
- **Retries and rejects:** `TransientBrokerError` is retried with exponential
  backoff (`execution.max_retries`, `execution.retry_backoff_seconds`); a
  re-query by client ID runs before resubmitting an ambiguous place.
  `OrderRejectedError` / rejected order responses are recorded in
  `execution.json` and never retried.
- **Partial fills:** after submitting the entry the engine waits up to
  `execution.order_timeout_seconds`, cancels any unfilled remainder, and sizes
  the stop-loss and take-profit orders to the actual filled quantity. If a
  protective order is rejected, the resting sibling is canceled and the result
  reports `protection_status: failed` (and the CLI exits non-zero).
- **Reconciliation:** Hyperliquid balances use spot USDC for unified accounts
  (`userAbstraction == "unifiedAccount"`, where all collateral sits in spot
  and perp `clearinghouseState.marginSummary` is only a perp sub-bucket), and
  perp `clearinghouseState.marginSummary.accountValue` for default accounts.
  Missing/invalid balances fail closed. `ExecutionEngine.reconcile()` compares broker balances,
  positions, and open orders against `state/execution.json`, updates local
  state to broker truth, adopts unknown open orders, syncs terminal order
  states, and flags unprotected positions (missing/undersized stop-loss). It
  runs on startup and in every `run`/`serve` cycle; `reconcile` exposes the
  report (`ok`, `discrepancies`, `unprotected_positions`, etc.).
- **Paper broker matching:** market/limit/stop-loss/take-profit orders match
  against the configured mark price; `set_market_price` fills triggered orders.
  `execution.paper_partial_fill_ratio` below 1 simulates partial liquidity.
  Fees/slippage come from `execution.fee_bps`/`slippage_bps` or `costs`.

## 24/7 hosting

`Dockerfile` + `railway.json` are included for Railway-style deployment:

```sh
docker build -t kestrel .
docker run -v "$PWD/state:/app/state" -v "$PWD/data:/app/data" kestrel
```

On first boot (no `state/config.json`) the entrypoint fetches closed
Hyperliquid daily candles into `data/hl_btc.csv`, runs `init --tiny --source
hyperliquid --venue hyperliquid --hyperliquid-network testnet` (read-only
strategy mode), then starts `serve --interval-hours 24`. Set
`KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS` and `KESTREL_HYPERLIQUID_API_PRIVATE_KEY`
in the service environment; switch `KESTREL_HYPERLIQUID_NETWORK=mainnet` only
after testnet verification. Mount `state/` always and `data/` to keep the CSV
across container recreation. Override `KESTREL_SYMBOL`, `KESTREL_INTERVAL`,
`KESTREL_SOURCE`, `KESTREL_VENUE`, `KESTREL_HYPERLIQUID_NETWORK`,
`KESTREL_FETCH_LIMIT`, `KESTREL_IP_ALLOWLIST` (current public IP/CIDR) and
`KESTREL_SERVE_INTERVAL_HOURS` as needed. `serve` runs the live cycle once per interval (read-only until you
set `write`). `.dockerignore` keeps `.git/`, local `state/`, CSV data and caches
out of the image build context.

### Local macOS watchdog

A bare `nohup serve` has no supervisor. `ops/serve-watchdog.sh` restarts the
champion `serve --state state` daemon only when no such python process
exists; a running daemon is never touched. If `state/serve.log` is silent for
over 26h while the process is alive, it warns and does not restart (a hung
process is not killed automatically). `ops/com.kestrel.serve-watchdog.plist`
is a LaunchAgent that runs it at login and hourly, writing problem output to
`state/watchdog.log`. Install with `cp` into `~/Library/LaunchAgents/` and
`launchctl bootstrap gui/$(id -u) <plist>`. A LaunchAgent starts at user
login, not boot, so serve returns only after login.

## Limits

- The execution layer ships `PaperBroker` and `HyperliquidBroker` (perps).
  The paper broker models quote-currency balances and signed positions (no
  margin or multi-asset settlement), and resting stop-loss/take-profit orders
  are not linked as OCO on either venue when placed manually (one triggering
  does not automatically cancel the other; the live broker-mode loop cancels
  the sibling after detecting a protective fill, and placement cancels a
  sibling if it triggers immediately).
- Live data refresh covers Binance pagination, Hyperliquid `candleSnapshot`,
  and Coinbase's single page (~350 bars); exchange auth/rate-limit backoff is
  not implemented, and synthetic
  demo data intentionally skips the live freshness gate. Historical `paper`/
  `backtest` CSV runs are not staleness-gated; `serve`/`run`/`order` are.
- In paper mode the live position state machine is a simulated portfolio with
  close-based fills and OHLC-triggered resting protective orders in
  `live_state.json`; in Hyperliquid broker mode it submits real bracket orders
  through `ExecutionEngine` and syncs position/open orders from broker truth.
  Hyperliquid account funding is not yet ingested from `userFunding` into the
  continuous fill ledger (backtest/live-state models use fixed
  `funding_bps_per_day`); exchange-side funding is included in the broker's
  reported equity but not realized-fill P&L. Live broker mode catches up by
  trading only the newest closed bar after downtime.
- Both `PaperBroker` fills (`source=broker`) and live state machine fills
  (`source=live_state`) can feed the same account journal; if an operator runs
  manual `order` CLI trades concurrently with the live strategy, their P&L is
  combined in one account with shared initial capital.
- `paper` remains a historical `backtest_window()` replay command; it does not
  advance the live state machine, the continuous live account, or risk state.
- The state lock is a single-host O_EXCL lock file with a 2h stale TTL; it is
  not a distributed/multi-host lease. Promotion recovery stores the report
  path from the original run, and a `recovered_order` reconciliation finding is
  an auto-halt mismatch, so operators should inspect and `resume` after a
  crash-recovered broker order.
- IP allowlisting is validated/matched client-side and required by
  `security-check`; exchange-side API key IP restrictions must still be set at
  the venue. Webhook alerts are best-effort, the monitor intentionally does not
  take the state lock (so it can report stuck locks), Keychain reading is
  macOS-only, and launch capital/cap limits are enforced by `security-check`
  rather than blocking every command.
- Funding is a linear per-day approximation using one configured
  `funding_bps_per_day` rate (not an 8-hour funding schedule with live venue
  rate history), and `PaperBroker` manual order routing does not accrue funding
  over time (funding is modeled in backtest and live state-machine account
  events).
- Risk controls are enforced at the execution/live layer; raw `PaperBroker`
  calls and legacy `paper` backtests bypass the kill switch. Halting blocks
  new/increasing orders and strategy promotions but does not automatically
  cancel resting protective orders or flatten an existing position (reduce-only
  exits remain allowed).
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

The execution layer adds `kestrel/broker.py`, `kestrel/execution.py`, the
`order`/`cancel`/`reconcile` CLI commands, startup/cycle reconciliation in
`serve`/`run`, and 21 tests in `tests/test_execution.py` covering tick/lot/
min-notional constraints, bracket placement, partial fills, rejects, retries,
lost acknowledgements, idempotent client order IDs and restarts, cancellation,
and reconciliation drift/unprotected positions.

The live data loop adds `kestrel/live_data.py`, `refresh`/init data flags,
closed-only paginated fetching, UTC normalization, merge/dedupe/gap checking,
freshness gating in `serve`/`run`/`order`, and 28 tests in
`tests/test_live_data.py` covering closed-bar filtering, Binance pagination,
UTC normalization, dedupe/gap/freshness checks, refresh status, and CLI
fail-closed behavior on stale CSVs.

The live position state machine adds `kestrel/live_state.py`, `live`/`position`
commands, serve/run wiring, `live_state.json` persistence, and 12 tests in
`tests/test_live_state.py` covering position/entry/open-order/equity tracking
across restarts, mark-to-market equity, costs/slippage, stop-loss/take-profit
exits with order cancellation, short flips, daily-close cadence/no-op cycles,
unclosed-bar filtering, bootstrap modes, CLI live/position/status, corrupt
state and `init --force` cleanup.

The real account ledger adds `kestrel/account.py`, broker `Fill` events,
`fills.csv`/`account.json`, the `account` command, live-account goal/review
scoring, and 10 tests in `tests/test_account.py` covering fill-based
continuous P&L, dedupe/idempotency, average cost and short flips, equity-curve
metrics, broker fill syncing with partial fills/TP fills, live-state fill
journaling, review goal scoring from live results, and CLI account/status
output.

The risk controls add `kestrel/risk.py`, `state/risk.json`/`state/HALT`,
`halt`/`resume`/`risk` commands, pre-trade gates in execution/live state,
auto-halts for daily loss/drawdown/failure floor/reconciliation mismatch, the
fee-reserved sizing fix, and 14 tests in `tests/test_risk.py` covering fee
reservation, max position notional, max orders/day, daily loss, failure floor,
drawdown recovery halt, manual halt/resume, reconciliation mismatch auto-halt,
live-state halt behavior, review write blocking while halted, and force-reset
cleanup.

The venue/instrument layer adds `kestrel/venue.py`, long-only spot defaults
(`allow_short=false`), spot short rejection in broker/live/review, futures
funding modeling in backtest/live/account, venue fee schedules, `init --venue`
/ `--allow-short`, updated 25/10 bps retail fee defaults, and 11 tests in
`tests/test_venue.py` covering defaults, venue schedules, spot mismatch
validation, spot/futures broker short behavior, CLI venue flags/order
rejection, review candidate filtering, funding sign math, backtest/live
funding and persistence, and execution fee wiring.

Crash/concurrency safety adds `kestrel/promotion.py`,
`state/promotion_intent.json`, whole-cycle state locking, idempotent promotion
recovery, broker fill/order recovery in reconcile, and 9 tests in
`tests/test_safety.py` covering lock-blocked order/cancel/reconcile/live/paper/
serve cycles, concurrent identical order idempotency, promotion recovery after
crashes before config/journal/history writes, restart-through-review recovery,
crash-after-broker-accept no-double-order recovery, and broker-fill local state
recovery.

Ops & security adds `kestrel/security.py`, `kestrel/monitor.py`,
`state/alerts.jsonl`/`monitor.json`, `security-check`/`monitor`/`alerts`
commands, `init --tiny`/`--ip-allowlist`/`--api-key-source`, source-level alert
emission, and 11 tests in `tests/test_ops_security.py` covering default policy
and launch-cap flags, tiny init plus secret/allowlist checks, inline-secret/
withdrawal/permission rejection, IP allowlist matching, env/keychain secret
loading without leakage, alert emission/CLI output, order-error alerts and
monitor checks, stale-data alerts, stuck-lock alerts, drawdown breach alerts,
and clean-state monitor pass.

Remediation Round 2 (`docs/remediation-report.md`, branch
`fix/medium-remediation`) closes the two baseline Medium findings: **FIND-1**
scheduled closed-bar refresh/UTC/dedupe/gap/staleness fail-closed data loop
(`tests/test_live_data.py`, 28 tests) and **FIND-2** whole-cycle single-writer
locking plus durable promotion-intent/restart reconciliation and broker-order
crash recovery (`tests/test_safety.py`, 9 tests). Targeted command:
`python3 -m pytest tests/test_live_data.py tests/test_safety.py -q
-p no:cacheprovider` -> 37 passed. Current full suite:
`python3 -m unittest discover -s tests -q` -> **183 tests, OK**
(baseline `main` 9ff7f23: 31 passed; prior ops/security baseline: 147 passed).

The Hyperliquid wallet forensic analyzer adds `kestrel/wallet.py`, the
`wallet` CLI command, and `tests/test_wallet.py`. It mirrors Polymarket-style
behavior / skill / decay reports for perps, including Binance 1s latency
alignment, with stdlib-only deps. See **Wallet forensic analysis** above for
verify commands and the 2026-12-17 live smoke on `0x5661…cbf5`.

Verify locally:

```sh
python3 -m unittest discover -s tests -v           # 183 tests
python3 -m ruff check .                            # matches CI
python3 -m pytest tests/test_wallet.py -q -p no:cacheprovider
python3 -m kestrel paper --state state             # run twice: second prints new_trades=0
python3 -m kestrel mode write --state state
python3 -m kestrel review --state state            # APPLIED, then config mode returns to read_only
python3 -m kestrel init --force --state state      # clears memory.jsonl and reviews/*.md
python3 -m kestrel serve --state missing --once    # fails fast: error + exit 1
```

Validation results (Python 3.14.4, pytest 9.1.1): baseline on `main` was
14 passed; after `fix/medium-findings` 18 passed; after `fix/low-findings`
23 passed / 0 failed / 0 skipped / 0 blocked (9 new tests in total, each
failing before its fix and passing after); after the execution layer
52 passed / 0 failed / 0 skipped; after the live data loop 80 passed / 0 failed
/ 0 skipped; after the live position state machine 92 passed / 0 failed /
0 skipped; after the real account ledger 102 passed / 0 failed / 0 skipped;
after the risk controls 116 passed / 0 failed / 0 skipped; after the venue/
instrument/funding/fee update 127 passed / 0 failed / 0 skipped; after the
crash/concurrency safety update 136 passed / 0 failed / 0 skipped; after the
ops/security update 147 passed / 0 failed / 0 skipped; after the Hyperliquid
wallet forensic analyzer (**WALLET-HL-1** parity with Polymarket wallet reports,
including 1s/2s/5s/10s/30s/60s latency alignment) **177 passed** / 0 failed /
0 skipped; after Hyperliquid live trading and perp-equity fixes **183 passed**
/ 0 failed / 0 skipped. End-to-end CLI checks confirmed: a
second `paper` reports `new_trades=0` with `ledger_trades` unchanged; repeated
`serve --once` leaves ledger totals unchanged; an applied review leaves
`mode=read_only` and the next review only proposes; `init --force` leaves only
`config.json`, `baseline.json` and an empty `reviews/`, and the next review is
`#1`; a held lock gives a clean `error: state is locked ...`; `init` with a
short CSV leaves no state directory and a valid retry succeeds; `report
--number 99` and `serve --state missing --once` fail fast with exit code 1;
`wallet` live smoke on `0x5661…cbf5` writes `report.md` / `metrics.json` /
`charts.svg` without requiring a trading key. The Docker image builds on
`python:3.12-slim` and the container completes `init` + one `serve` cycle on
first boot; a second fresh container with the same state volume regenerates the
data, reports `new_trades=0` and creates review #2 (verified against Docker
Desktop 29.10.2).
