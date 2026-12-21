"""Retry and pace public, read-only exchange requests."""

import json
import random
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http import client as http_client
from urllib.parse import urlsplit


class TransientError(RuntimeError):
    """A temporary exchange or transport failure exhausted its retries."""


class RateLimitError(TransientError):
    """An exchange rate limit exhausted its retries."""


# Conservative per-process pacing; exchange-wide limits may also depend on IP
# and endpoint weights. Each request, including retries, reserves a slot.
_INTERVALS = {"api.binance.com": 0.2, "api.hyperliquid.xyz": 0.1,
              "api.exchange.coinbase.com": 0.2}
_next_request = {}
_lock = threading.Lock()


def _pace(url):
    host = urlsplit(url).hostname
    interval = _INTERVALS.get(host, 0.2)
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_request.get(host, now))
        _next_request[host] = slot + interval
    if slot > now:
        time.sleep(slot - now)


def _retry_after(headers):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def get_json(request, *, timeout=20, attempts=4, max_backoff=8.0):
    """Fetch JSON with bounded retries. Only use POST for read-only endpoints."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    url = request.full_url if isinstance(request, urllib.request.Request) else request
    for attempt in range(attempts):
        _pace(url)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code <= 599:
                raise
            error_type = RateLimitError if exc.code == 429 else TransientError
            retry_after = _retry_after(exc.headers)
            exc.close()
            failure = exc
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http_client.HTTPException,
            json.JSONDecodeError,
        ) as exc:
            # Resets, hangs, truncated status lines/bodies, and unparsable
            # payloads are all worth one more bounded attempt.
            error_type = TransientError
            retry_after = 0.0
            failure = exc
        if attempt == attempts - 1:
            raise error_type(f"request failed after {attempts} attempts: {failure}") from failure
        delay = random.uniform(0, min(max_backoff, 0.5 * 2 ** attempt))
        time.sleep(max(delay, retry_after))
