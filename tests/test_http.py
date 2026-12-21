import io
import json
import unittest
import urllib.error
from unittest import mock

from kestrel import http


class Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return json.dumps({"ok": True}).encode()


def error(code, headers=None):
    return urllib.error.HTTPError("https://example.com", code, "error", headers or {}, io.BytesIO())


class HttpTests(unittest.TestCase):
    def test_retries_rate_limit_and_honors_retry_after(self):
        with mock.patch.object(http, "_pace"), \
             mock.patch.object(http.urllib.request, "urlopen", side_effect=[error(429, {"Retry-After": "3"}), Response()]) as urlopen, \
             mock.patch.object(http.time, "sleep") as sleep:
            self.assertEqual(http.get_json("https://example.com"), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(3.0)

    def test_retries_server_errors_and_caps_backoff(self):
        with mock.patch.object(http, "_pace"), \
             mock.patch.object(http.urllib.request, "urlopen", side_effect=[error(503), error(503), error(503), Response()]), \
             mock.patch.object(http.random, "uniform", side_effect=lambda a, b: b), \
             mock.patch.object(http.time, "sleep") as sleep:
            http.get_json("https://example.com", max_backoff=0.75)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.5, 0.75, 0.75])

    def test_timeout_exhausts_and_permanent_error_is_not_retried(self):
        with mock.patch.object(http, "_pace"), mock.patch.object(http.time, "sleep"), \
             mock.patch.object(http.urllib.request, "urlopen", side_effect=TimeoutError("timeout")) as urlopen:
            with self.assertRaises(http.TransientError):
                http.get_json("https://example.com")
            self.assertEqual(urlopen.call_count, 4)
        with mock.patch.object(http, "_pace"), \
             mock.patch.object(http.urllib.request, "urlopen", side_effect=error(400)) as urlopen:
            with self.assertRaises(urllib.error.HTTPError):
                http.get_json("https://example.com")
            self.assertEqual(urlopen.call_count, 1)

    def test_pacing_reserves_separate_host_slots(self):
        with mock.patch.object(http, "_next_request", {}), \
             mock.patch.object(http.time, "monotonic", return_value=10), \
             mock.patch.object(http.time, "sleep") as sleep:
            http._pace("https://api.binance.com/a")
            http._pace("https://api.binance.com/b")
            http._pace("https://api.hyperliquid.xyz/info")
        self.assertAlmostEqual(sleep.call_args.args[0], 0.2)
        self.assertEqual(sleep.call_count, 1)

    def test_rate_limit_exhaustion_is_typed(self):
        with mock.patch.object(http, "_pace"), mock.patch.object(http.time, "sleep"), \
             mock.patch.object(http.urllib.request, "urlopen", side_effect=[error(429), error(429)]):
            with self.assertRaises(http.RateLimitError):
                http.get_json("https://example.com", attempts=2)
