# Fault injection (toxiproxy)

Dev-only harness that puts a real [toxiproxy](https://github.com/Shopify/toxiproxy)
between the engine and a fake venue, so transport failures are exercised over
real sockets instead of `mock.patch`.

## Run

```sh
brew install toxiproxy          # or set TOXIPROXY_BIN, or drop it in .toxiproxy/
python3 -m unittest discover -s tests -p "test_faults.py" -v
```

Tests skip cleanly when the binary is missing. CI runs them in the `faults` job
with the pinned `v2.12.0` binary.

## Covered

- `kestrel/http.py` — connection resets, hung upstreams, truncated status lines,
  and truncated bodies stay bounded by `attempts`/`timeout`, raise
  `TransientError`, and succeed once the toxic clears.
- `refresh_market_data` — a broken fetch fails closed (no trade), leaves the CSV
  byte-identical, records `data_status.error`, emits a `data_error` alert, and
  recovers on the next healthy cycle.
- `HyperliquidBroker` — info reads raise `TransientBrokerError` instead of
  returning junk; a failed order send is retryable with the same client order
  id and records exactly one order; a duplicate send does not post twice.

`data.base_url` exists so ingestion can be aimed at the proxy (or a mirror)
without patching code.

## Found and fixed

`get_json` did not catch `http.client.HTTPException` or `json.JSONDecodeError`,
so a reset mid-status-line or a truncated body escaped as an unhandled crash
instead of a bounded retry. Both are now transient.

## Not covered

File-level transactionality (interrupted `promotion_intent` / config+journal
writes) still needs a fault-injecting filesystem or an injected write failure;
toxiproxy only sees sockets.
