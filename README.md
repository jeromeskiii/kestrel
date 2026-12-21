# Kestrel

Kestrel is a dependency-free Python trading and strategy-optimization engine built around a closed operational loop: strategy configuration, live execution ledger, periodic performance review, single-variable parameter updates, and out-of-sample baseline gating.

## Strategy Governance & Optimization

- **Read-only by default with a single-shot write gate:** Reviews evaluate performance and propose candidate updates without mutating live configuration. Applying a change requires explicitly setting `mode` to `write`; each write-mode review promotes at most one parameter change and immediately reverts `mode` to `read_only`.
- **Single-variable attribution:** Every candidate configuration differs from the active parameter set in exactly one field, keeping performance attribution clean.
- **Leakage-free selection:** Candidates are ranked on a validation window and must clear an independent out-of-sample test gate against a frozen baseline before promotion.
- **Pre-promotion stress checks:** Before any candidate is promoted, Kestrel evaluates sample-size shrinkage, multiple-comparisons risk, margin over the runner-up, and holdout reuse.
- **Objective tracking & decision memory:** Every review scores 30-day return, Sharpe ratio, max drawdown, and failure-floor compliance. Applied changes are recorded in `state/memory.jsonl` prior to observation with an explicit thesis and falsifier, settled after a fixed window against the prior configuration and buy-and-hold, distilled into a 2–4 sentence post-mortem, and surfaced as context in future reviews.

## Execution Cost Modeling & Risk Analytics

- **Conservative transaction costs:** Fees and slippage are charged on every entry and exit, defaulting to 25 bps fee + 10 bps slippage with per-venue schedules selectable at `init`.
- **Backtest fill rules:** signals compute at the bar close and execute at the next bar's open; entries, exits, stops, and take-profits all pay the configured fees and slippage. Stop-loss and take-profit levels are anchored to the actual fill price, stop-loss wins when a bar touches both, and gap opens fill at the bar open—adverse for stop-losses, favorable for take-profits.
- **Execution cost gate (`kestrel/cost_engine.py`):** Configurable via `costs.min_edge_cost_multiple` (disabled at `0` by default). When enabled, new entries and position flips are blocked unless signal edge exceeds the specified multiple of expected round-trip cost (two-sided fees, slippage, and one day of funding). Enforced identically across backtests and live cycles.
- **Edge & P&L attribution:** Backtests report `gross_pnl_total`, `net_pnl_total`, and per-trade `avg_gross_bps`, `avg_cost_bps`, and `avg_net_bps`. By default, signal edge uses the moving-average gap as a trend-strength proxy; `kestrel/edge_model.py` fits a training-window-only calibrated gap-to-forward-return model for the `edge` report and remains decoupled from live execution.
- **Paper challenger registration:** `edge-register` refuses nonpositive/nonfinite model slopes and cost gates unreachable within the fitted historical gap range, before creating challenger files. This is an operational check, not proof of edge. See [ETH challenger retirement](docs/eth-challenger-retirement.md) for the retired registration and verification commands.
- **Risk metrics:** Sharpe, Sortino, and Calmar ratios; annualized volatility and volatility drag (annualized arithmetic minus geometric return); max drawdown with peak/trough dates and recovery duration; and historical 1-bar VaR95 and expected shortfall.

## Live Data, Execution & Accounting

- **Fail-closed market data loop:** `serve` and `run` schedule closed-bar refreshes with paginated exchange ingestion (including Binance pagination beyond 1,000 bars), UTC normalization, deduplication, and gap detection. A fail-closed staleness gate prevents trading on outdated data. Standalone `refresh` and closed-bar-only `fetch` commands are also provided.
- **Broker execution layer:** A `BrokerAdapter` interface paired with a persistent `PaperBroker` supports entry/stop-loss/take-profit bracket orders, partial fills, order rejections, idempotent retries via deterministic client order IDs, tick/lot/min-notional validation, and position/balance reconciliation at startup and on every cycle.
- **Venue & instrument consistency:** Long-only spot is enforced by default (`allow_short=false`), rejecting short orders across broker, execution, live, and review paths. Futures and margin venues can be configured to enable shorts and model daily funding.
- **Persistent position state machine:** `serve`, `run`, and `live` maintain `state/live_state.json` (active position, entry price, resting stop-loss/take-profit orders, cash, and equity) across restarts. Execution runs at most once per newly closed daily bar—repeat cycles on the same close are no-ops rather than replayed backtests.
- **Continuous account ledger:** Append-only broker fills (`state/fills.csv`) drive a single-account snapshot (`state/account.json`) tracking cash, positions, average cost, realized and unrealized P&L, fees, equity, and equity curve. Weekly reviews and objective checks evaluate this live ledger directly.

## Risk Controls, Resilience & Operations

- **Hard risk limits & kill switch:** Enforces max position notional, max daily loss, max orders per day, failure-floor halts, max-drawdown auto-stops, reconciliation-mismatch auto-halts, and manual `halt`/`resume`/`risk` controls persisted in `state/HALT` and `state/risk.json`. Position sizing reserves entry fees so `position_size_pct=1.0` never exceeds available cash.
- **Concurrency & crash safety:** A single-writer lock spans the full order, live, and review lifecycle. Promotions write a durable `state/promotion_intent.json` for idempotent recovery on restart, while deterministic client order IDs, duplicate-order lookup on retry, and fill recovery during reconciliation keep local state aligned with the broker.
- **Security & monitoring:** API credentials are read exclusively from environment variables or macOS Keychain (never configuration files), with trade-only/no-withdrawal policy and IP allowlist checks enforced on trading paths. `monitor` and `alerts` persist alerts for order failures, stale data, stuck locks, risk breaches, and reconciliation mismatches. `init --tiny` bootstraps a $100 profile with tight risk caps for live validation.

## Development

- Tests and lint: `python3 -m unittest discover -s tests -v` and `python3 -m ruff check .`.
- Optional fault-injection harness (dev-only; toxiproxy is a Go binary, not a `requirements.txt` entry): `brew install toxiproxy` (or set `TOXIPROXY_BIN` / drop the binary in `.toxiproxy/toxiproxy-server`), then `python3 -m unittest discover -s tests -p "test_faults.py" -v`. It runs a real toxiproxy in front of a fake venue and asserts resets, hangs, and truncated bodies fail closed, stay bounded by `attempts`/`timeout`, and recover; the tests skip cleanly when the binary is absent.
- `data.base_url` points ingestion at any host (a proxy, a mirror, a mock) without patching code.
- Optional backtest parity harness (dev-only; backtrader is not in `requirements.txt`): `python3 -m venv .venv-cross && .venv-cross/bin/pip install backtrader==1.9.78.123`, then `.venv-cross/bin/python tools/backtrader_crosscheck.py --bars data/btc.csv --strategy-config state/config.json --out /tmp/kestrel-cross`. The harness cross-checks `kestrel/backtest.py` against backtrader on identical fixed-window bars; the parity tests skip cleanly when backtrader is absent.
- CI (`.github/workflows/ci.yml`) runs on pushes to `main` and on pull requests with Python 3.12, Ruff 0.15.13, the full unittest suite, the toxiproxy fault-injection job, and the backtrader parity tests in a throwaway venv. `main` is branch-protected: changes land through a pull request with the required `test` check green (strict, up to date with `main`), enforced for administrators, with force-pushes and deletions blocked. Required approvals are 0 while the repository has a single collaborator; raise the approval count if a second collaborator is added.
