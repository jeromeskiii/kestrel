"""Fault-injection harness: a real toxiproxy server in front of a fake venue.

Toxiproxy is a dev-only Go binary (no Python dependency). Tests skip cleanly
when it is absent, matching the backtrader parity pattern. Resolution order:
``TOXIPROXY_BIN``, ``toxiproxy-server`` on PATH, ``<repo>/.toxiproxy/toxiproxy-server``.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_READY_TIMEOUT = 10.0


def binary() -> str | None:
    explicit = os.environ.get("TOXIPROXY_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("toxiproxy-server")
    if found:
        return found
    bundled = REPO_ROOT / ".toxiproxy" / "toxiproxy-server"
    if bundled.is_file():
        return str(bundled)
    return None


TOXIPROXY = binary()
available = TOXIPROXY is not None
requires_toxiproxy = unittest.skipUnless(
    available, "toxiproxy-server not installed (brew install toxiproxy)"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Toxiproxy:
    """Owns one toxiproxy-server process and the proxies created against it."""

    def __init__(self) -> None:
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "Toxiproxy":
        self._proc = subprocess.Popen(
            [TOXIPROXY, "-host", "127.0.0.1", "-port", str(self.port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + _READY_TIMEOUT
        while time.monotonic() < deadline:
            try:
                self._call("GET", "/version")
                return self
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.05)
        self.__exit__(None, None, None)
        raise RuntimeError("toxiproxy-server did not become ready")

    def __exit__(self, *exc) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - slow host
            proc.kill()
            proc.wait(timeout=5)

    def _call(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = resp.read()
        return json.loads(body) if body else {}

    def proxy(self, upstream_port: int, *, name: str = "venue") -> "Proxy":
        created = self._call(
            "POST",
            "/proxies",
            {
                "name": name,
                "listen": "127.0.0.1:0",
                "upstream": f"127.0.0.1:{upstream_port}",
                "enabled": True,
            },
        )
        port = int(str(created["listen"]).rsplit(":", 1)[1])
        return Proxy(self, name, port)


class Proxy:
    def __init__(self, server: Toxiproxy, name: str, port: int) -> None:
        self._server = server
        self.name = name
        self.port = port
        self.url = f"http://127.0.0.1:{port}"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Proxy({self.name!r} -> {self.url})"

    def add_toxic(
        self,
        kind: str,
        *,
        stream: str = "downstream",
        toxicity: float = 1.0,
        attributes: dict | None = None,
        name: str | None = None,
    ) -> str:
        """Attach a toxic; returns its name so a test can remove it later."""
        toxic_name = name or f"{kind}-{time.monotonic_ns()}"
        self._server._call(
            "POST",
            f"/proxies/{self.name}/toxics",
            {
                "name": toxic_name,
                "type": kind,
                "stream": stream,
                "toxicity": toxicity,
                "attributes": attributes or {},
            },
        )
        return toxic_name

    def remove_toxic(self, toxic_name: str) -> None:
        self._server._call(
            "DELETE", f"/proxies/{self.name}/toxics/{toxic_name}"
        )


class _QuietServer(ThreadingHTTPServer):
    """HTTP server that ignores the resets the toxics cause by design."""

    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class FakeVenue:
    """Threaded HTTP server acting as the upstream exchange.

    ``respond(method, path, body) -> (status, headers, body_bytes)`` decides the
    reply, so a test can script successes, exchanges errors, and malformed JSON.
    Every request is logged in ``self.calls``.
    """

    def __init__(self, respond) -> None:
        self.calls: list[tuple[str, str]] = []
        self._respond = respond
        venue = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                venue.calls.append((self.command, self.path))
                status, headers, payload = venue._respond(
                    self.command, self.path, body
                )
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = _serve
            do_POST = _serve

            def log_message(self, *args):
                pass

        self._httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeVenue":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def paths(self) -> list[str]:
        return [path for _, path in self.calls]


def json_reply(payload, status: int = 200) -> tuple[int, dict, bytes]:
    return status, {"Content-Type": "application/json"}, json.dumps(payload).encode()
