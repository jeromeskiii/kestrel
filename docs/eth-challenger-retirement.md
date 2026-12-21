# ETH challenger operational retirement

On 2026-12-21, the owner approved retiring `state-challenger-eth` and adding
an `edge-register` viability guard. This is an operational-invalidity stop,
not a statistical futility decision at a pre-registered trade checkpoint.

## Evidence and action

The frozen `edge-h20-2x-eth` model in
`state-challenger-eth/PREREG.json` has:

- Intercept: `0.00428375081609327` (42.8375 bps).
- Slope: `-0.0020199529801280176`.
- Horizon: 20 bars; 1,932 fitted samples.
- Cost gate: `2 * (2 * (4.5 + 5.0) + 3.0) = 44.0` bps.

For every nonnegative gap, the prediction is at most 42.8375 bps,
strictly below the gate. The registration cannot generate entries under
these frozen settings. At retirement, local live state was flat, with no
open orders and zero closed trades.

The following ETH-only Cloudroom loops were paused (not deleted), with
`enabled=false` and no next run:

- `auto_1bokxrfaxrs`: daily ETH forward run.
- `auto_fkjxjhpt9nm`: weekly ETH heartbeat.

A manual halt was applied to `state-challenger-eth` through `kestrel halt`
to block accidental manual trading. Original registration, model/config,
bar data, and live results were preserved. BTC challenger loops and the
champion configuration were not changed.

Operational verification (requires this computer's state and Cloudroom):

```bash
room-cli loop show auto_1bokxrfaxrs --project proj_r5ykbkiebv --json
room-cli loop show auto_fkjxjhpt9nm --project proj_r5ykbkiebv --json
python3 -m kestrel risk --state state-challenger-eth --json
```

The checked-in registration alone reproduces the dead-gate calculation:

```bash
python3 - <<'PY'
import json
from pathlib import Path
p = json.loads(Path('state-challenger-eth/PREREG.json').read_text())
c = p['costs']
m = c['edge_model']
threshold_bps = c['min_edge_cost_multiple'] * (
    2 * (c['fee_bps'] + c['slippage_bps']) + 3.0
)
assert m['slope'] <= 0
assert m['intercept'] * 10000 < threshold_bps
print('maximum predicted edge bps:', m['intercept'] * 10000)
print('gate bps:', threshold_bps)
PY
```

## Registration guard

New registrations reject nonfinite coefficients, nonpositive slopes, invalid
cost multiples, and gates that cannot be reached anywhere in the fitted
historical gap range. The threshold uses the same two-sided fees/slippage
and conservative one-day funding as live entries (zero funding for spot).
Equality passes, matching the execution gate. A positive-slope model that
would only clear the gate at an extrapolated future gap is refused.

Validation happens against a temporary byte-for-byte snapshot, before any
challenger directory or registration files are created. Rejection does not
change the champion or leave a partial challenger. Existing registrations
are never overwritten. The fitter and walk-forward research remain
unchanged: negative slopes are valid research results, not values to fix.

This guard does **not** establish profitability, significance, or future
trade activity. It does not reactivate or repair old registrations.

```bash
python3 -m unittest discover -s tests -p test_edge_model.py -v
python3 -m unittest discover -s tests -v
python3 -m ruff check .
```
