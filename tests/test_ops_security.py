from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kestrel.account import mark_account, record_fills  # noqa: E402
from kestrel.config import (  # noqa: E402
    init_state,
    load_config,
    save_config,
    state_paths,
)
from kestrel.data import generate_synthetic, save_bars_csv  # noqa: E402
from kestrel.live_data import prepare_data_for_cycle  # noqa: E402
from kestrel.monitor import (  # noqa: E402
    check_lock_stuck,
    emit_alert,
    load_alerts,
    run_monitor,
)
from kestrel.security import (  # noqa: E402
    SecurityError,
    credentials_status,
    is_ip_allowed,
    load_api_credentials,
    load_secret,
    parse_ip_allowlist,
    redact,
    security_audit,
    security_issues,
    validate_key_safety,
    validate_security_config,
)


def make_state(tmp: str, *, tiny: bool = True, allowlist=None):
    csv_path = Path(tmp) / "bars.csv"
    save_bars_csv(generate_synthetic(120, seed=42), csv_path)
    state_dir = Path(tmp) / "state"
    cfg = init_state(state_dir, csv_path, initial_capital=100.0 if tiny else 10000.0)
    cfg["security"]["ip_allowlist"] = list(
        allowlist if allowlist is not None else ["203.0.113.0/24"]
    )
    if tiny:
        cfg["risk"].update(
            {
                "max_position_notional": 25.0,
                "max_daily_loss_pct": 2.0,
                "max_orders_per_day": 3,
                "max_drawdown_pct": 5.0,
                "failure_floor_pct": -5.0,
            }
        )
    save_config(state_dir, cfg)
    return state_dir, cfg, csv_path


class SecurityPolicyTests(unittest.TestCase):
    def test_default_policy_and_launch_limits_are_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(generate_synthetic(120, seed=42), csv_path)
            state_dir = Path(tmp) / "state"
            init_state(state_dir, csv_path)
            cfg = load_config(state_dir)
            audit = security_audit(cfg)
            self.assertFalse(audit["ok"])
            joined = " ".join(audit["issues"])
            self.assertIn("IP allowlist", joined)
            self.assertIn("initial_capital", joined)
            self.assertIn("max_position_notional", joined)
            self.assertIn("max_orders_per_day", joined)
            self.assertTrue(audit["security"]["trade_only"])
            self.assertFalse(audit["security"]["withdrawal_enabled"])
            self.assertEqual(audit["security"]["inline_secrets"], [])
            with self.assertRaises(SecurityError):
                validate_security_config(cfg)

    def test_tiny_init_with_allowlist_passes_and_keys_stay_in_secrets(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bars.csv"
            save_bars_csv(generate_synthetic(120, seed=42), csv_path)
            state_dir = Path(tmp) / "state"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "init",
                        "--state",
                        str(state_dir),
                        "--data",
                        str(csv_path),
                        "--source",
                        "synthetic",
                        "--tiny",
                        "--ip-allowlist",
                        "203.0.113.0/24,127.0.0.1",
                    ]
                )
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("security:", out.getvalue())
            cfg = load_config(state_dir)
            self.assertEqual(cfg["initial_capital"], 100.0)
            self.assertEqual(cfg["risk"]["max_position_notional"], 25.0)
            self.assertEqual(cfg["risk"]["max_orders_per_day"], 3)
            self.assertEqual(cfg["risk"]["max_daily_loss_pct"], 2.0)
            self.assertEqual(
                cfg["security"]["ip_allowlist"], ["203.0.113.0/24", "127.0.0.1"]
            )
            self.assertTrue(cfg["security"]["trade_only"])
            self.assertFalse(cfg["security"]["withdrawal_enabled"])

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["security-check", "--state", str(state_dir)])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("ok=True", out.getvalue())

            # Requiring credentials fails without secrets, passes with env
            # secrets, and never prints secret values.
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    ["security-check", "--state", str(state_dir), "--require-keys"]
                )
            self.assertEqual(rc, 1)
            self.assertIn("missing API credentials", out.getvalue())

            api_key = "test-key-9f8e7d6c5b4a"
            api_secret = "test-secret-1a2b3c4d5e6f"
            env = {
                "KESTREL_API_KEY": api_key,
                "KESTREL_API_SECRET": api_secret,
            }
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=False):
                with redirect_stdout(out):
                    rc = cli_main(
                        [
                            "security-check",
                            "--state",
                            str(state_dir),
                            "--require-keys",
                            "--json",
                        ]
                    )
            self.assertEqual(rc, 0, out.getvalue())
            text = out.getvalue()
            self.assertNotIn(api_key, text)
            self.assertNotIn(api_secret, text)
            audit = json.loads(text)
            self.assertTrue(audit["credentials"]["present"])
            self.assertNotIn("api_key", audit["credentials"])
            # Config on disk never receives the secret values.
            config_text = state_paths(state_dir)["config"].read_text()
            self.assertNotIn(api_key, config_text)
            self.assertNotIn(api_secret, config_text)

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["status", "--state", str(state_dir)])
            self.assertEqual(rc, 0)
            status = json.loads(out.getvalue())
            self.assertTrue(status["security"]["ok"])
            self.assertIn("ops", status)
            self.assertNotIn(api_key, out.getvalue())
            self.assertNotIn(api_secret, out.getvalue())

    def test_inline_secrets_withdrawal_and_bad_permissions_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cfg, _ = make_state(tmp)
            self.assertEqual(security_issues(cfg), [])
            cfg["security"]["api_key"] = "plaintext-in-config"
            issues = security_issues(cfg)
            self.assertTrue(any("inline secrets" in i for i in issues), issues)
            with self.assertRaises(SecurityError):
                validate_key_safety(cfg)

            valid = json.loads(json.dumps(cfg))
            valid["security"]["api_key"] = None
            self.assertEqual(security_issues(valid), [])
            bad = json.loads(json.dumps(valid))
            bad["security"]["trade_only"] = False
            bad["security"]["withdrawal_enabled"] = True
            issues = security_issues(bad)
            self.assertTrue(any("trade_only" in i for i in issues))
            self.assertTrue(any("withdrawal" in i for i in issues))

            env = {"KESTREL_API_KEY_PERMISSIONS": "trade,withdraw"}
            issues = security_issues(valid, env=env)
            self.assertTrue(any("non-trade scopes" in i for i in issues), issues)
            self.assertEqual(
                security_issues(valid, env={"KESTREL_API_KEY_PERMISSIONS": "trade"}),
                [],
            )
            with self.assertRaises(SecurityError):
                validate_security_config(valid, env=env)

    def test_ip_allowlist_parsing_and_matching(self):
        entries = ["203.0.113.0/24", "2001:db8::/32"]
        self.assertTrue(is_ip_allowed("203.0.113.42", entries))
        self.assertFalse(is_ip_allowed("198.51.100.1", entries))
        self.assertTrue(is_ip_allowed("2001:db8::1", entries))
        self.assertFalse(is_ip_allowed("not-an-ip", entries))
        self.assertFalse(is_ip_allowed("203.0.113.42", []))
        self.assertEqual(len(parse_ip_allowlist("203.0.113.0/24, 127.0.0.1")), 2)
        with self.assertRaises(SecurityError):
            parse_ip_allowlist(["not-a-cidr"])
        with tempfile.TemporaryDirectory() as tmp:
            _, cfg, _ = make_state(tmp)
            cfg["security"]["ip_allowlist"] = ["bad-cidr"]
            issues = security_issues(cfg)
            self.assertTrue(any("invalid IP allowlist" in i for i in issues))

    def test_secret_loading_env_and_keychain_without_config_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cfg, _ = make_state(tmp)
            env = {
                "KESTREL_API_KEY": "env-key-123456",
                "KESTREL_API_SECRET": "env-secret-654321",
            }
            creds = load_api_credentials(cfg, env=env)
            self.assertEqual(creds["api_key"], "env-key-123456")
            self.assertEqual(creds["api_secret"], "env-secret-654321")
            status_json = json.dumps(credentials_status(cfg, env=env))
            self.assertNotIn("env-key-123456", status_json)
            self.assertNotIn("env-secret-654321", status_json)
            self.assertNotIn("api_key", json.loads(status_json))
            self.assertTrue(credentials_status(cfg, env={})["present"] is False)
            self.assertEqual(
                redact("token env-key-123456 leaked", ["env-key-123456"]),
                "token *** leaked",
            )

            cfg["security"]["api_key_source"] = "keychain"
            fake_proc = mock.Mock(returncode=0, stdout="keychain-key-abc\n", stderr="")
            with mock.patch("kestrel.security.sys.platform", "darwin"):
                with mock.patch(
                    "kestrel.security.subprocess.run", return_value=fake_proc
                ) as runner:
                    value = load_secret(cfg, "api_key", env={})
            self.assertEqual(value, "keychain-key-abc")
            args = runner.call_args.args[0]
            self.assertEqual(args[:3], ["security", "find-generic-password", "-s"])
            self.assertIn("kestrel", args)
            self.assertIn("KESTREL_API_KEY", args)
            with mock.patch("kestrel.security.sys.platform", "linux"):
                with self.assertRaises(SecurityError):
                    load_secret(cfg, "api_key", env={})


class MonitorAlertTests(unittest.TestCase):
    def test_emit_alert_and_cli_alerts(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            entry = emit_alert(
                state_dir,
                cfg,
                "order_error",
                "test alert",
                severity="warning",
                details={"client_order_id": "cid-1"},
            )
            self.assertEqual(entry["type"], "order_error")
            alerts = load_alerts(state_dir)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["details"]["client_order_id"], "cid-1")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["alerts", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(out.getvalue())
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["message"], "test alert")

    def test_emit_alert_datadog_webhook_payload_and_key(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            cfg["ops"] = {
                "alert_webhook_url": "https://api.datadoghq.com/api/v2/events",
            }
            with mock.patch.dict("os.environ", {"DD_API_KEY": "dd-key-123"}), mock.patch(
                "kestrel.monitor.urllib.request.urlopen"
            ) as opened:
                emit_alert(
                    state_dir,
                    cfg,
                    "drawdown_breach",
                    "drawdown hit",
                    severity="critical",
                    details={"pct": 6.2},
                )
            self.assertEqual(opened.call_count, 1)
            req = opened.call_args.args[0]
            self.assertEqual(req.get_header("Dd-api-key"), "dd-key-123")
            body = json.loads(req.data.decode())
            attrs = body["data"]["attributes"]
            self.assertEqual(attrs["title"], "kestrel drawdown_breach")
            self.assertEqual(attrs["alert_type"], "error")
            self.assertIn("drawdown hit", attrs["text"])
            self.assertIn("alert_type:drawdown_breach", attrs["tags"])

    def test_emit_alert_generic_webhook_posts_raw_entry(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            cfg["ops"] = {
                "alert_webhook_url": "https://example.com/hook",
                "alert_webhook_headers": {"X-Token": "abc"},
            }
            with mock.patch("kestrel.monitor.urllib.request.urlopen") as opened:
                emit_alert(state_dir, cfg, "stale_data", "data is stale")
            req = opened.call_args.args[0]
            self.assertEqual(req.get_header("X-token"), "abc")
            body = json.loads(req.data.decode())
            self.assertEqual(body["type"], "stale_data")
            self.assertEqual(body["message"], "data is stale")

    def test_order_error_alert_and_monitor_order_check(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "order",
                        "sell",
                        "--state",
                        str(state_dir),
                        "--qty",
                        "0.1",
                        "--mark-price",
                        "100",
                        "--stop-loss",
                        "105",
                        "--take-profit",
                        "90",
                        "--intent-key",
                        "spot-short-alert",
                    ]
                )
            self.assertEqual(rc, 1)
            alerts = load_alerts(state_dir)
            order_alerts = [a for a in alerts if a["type"] == "order_error"]
            self.assertTrue(order_alerts, alerts)
            self.assertIn("spot market cannot short", order_alerts[-1]["message"])
            self.assertTrue(order_alerts[-1]["details"].get("client_order_id"))

            report = run_monitor(state_dir, cfg)
            check = next(c for c in report["checks"] if c["name"] == "order_errors")
            self.assertFalse(check["ok"])
            self.assertGreaterEqual(check["rejected_orders"], 1)
            # Running monitor again does not duplicate an already-alerted order error.
            count_before = len(
                [a for a in load_alerts(state_dir) if a["type"] == "order_error"]
            )
            run_monitor(state_dir, cfg)
            count_after = len(
                [a for a in load_alerts(state_dir) if a["type"] == "order_error"]
            )
            self.assertEqual(count_before, count_after)

    def test_stale_data_alert_and_monitor(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            cfg["data"]["source"] = "file"
            save_config(state_dir, cfg)
            with self.assertRaises(Exception):
                prepare_data_for_cycle(
                    state_dir, cfg, now=datetime(2026, 12, 18, 0, 0)
                )
            alerts = load_alerts(state_dir)
            self.assertTrue(any(a["type"] == "stale_data" for a in alerts), alerts)

            # Monitor also flags stale data for a non-synthetic source.
            cfg2 = load_config(state_dir)
            report = run_monitor(state_dir, cfg2)
            stale = next(
                c for c in report["checks"] if c["name"] == "stale_data"
            )
            self.assertFalse(stale["ok"])
            self.assertFalse(report["ok"])
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["monitor", "--state", str(state_dir), "--json"])
            self.assertEqual(rc, 1)
            parsed = json.loads(out.getvalue())
            self.assertFalse(parsed["ok"])

    def test_lock_stuck_alert_and_lock_error_monitoring(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            cfg["ops"]["lock_stuck_seconds"] = 60.0
            save_config(state_dir, cfg)
            lock_path = state_paths(state_dir)["lock"]
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path.write_text(
                json.dumps({"pid": 999999999, "acquired_at": "2020-01-01T00:00:00Z"})
            )
            old = time.time() - 3600
            os.utime(lock_path, (old, old))
            check = check_lock_stuck(state_dir, cfg)
            self.assertFalse(check["ok"])
            self.assertTrue(check["stuck"])
            self.assertIn(
                "lock_stuck", {a["type"] for a in load_alerts(state_dir)}
            )

            # A command blocked by the stuck lock also emits a lock alert.
            lock_path.unlink(missing_ok=True)
            lock_path.write_text(
                json.dumps({"pid": 999999999, "acquired_at": "2020-01-01T00:00:00Z"})
            )
            os.utime(lock_path, (old, old))
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "order",
                        "buy",
                        "--state",
                        str(state_dir),
                        "--qty",
                        "0.01",
                        "--mark-price",
                        "100",
                        "--intent-key",
                        "blocked-lock",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("locked", out.getvalue().lower())
            self.assertIn("lock_stuck", {a["type"] for a in load_alerts(state_dir)})

    def test_drawdown_breach_alert_from_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            # Allow drawdown in this test while keeping the account loss below
            # the failure floor so the max_drawdown reason triggers.
            cfg["risk"]["max_drawdown_pct"] = 5.0
            cfg["risk"]["failure_floor_pct"] = -50.0
            cfg["risk"]["max_daily_loss_pct"] = 50.0
            record_fills(
                state_dir,
                [
                    {
                        "fill_id": "ops-fill-1",
                        "ts": "2026-01-01 00:00:00",
                        "symbol": "BTCUSDT",
                        "side": "buy",
                        "quantity": 1.0,
                        "price": 100.0,
                        "fee": 0.0,
                    }
                ],
                initial_capital=100.0,
            )
            mark_account(
                state_dir,
                {"BTCUSDT": 80.0},
                ts="2026-01-02 00:00:00",
                initial_capital=100.0,
            )
            report = run_monitor(state_dir, cfg, now=datetime(2026, 1, 2, 1, 0))
            drawdown = next(
                c for c in report["checks"] if c["name"] == "drawdown_breach"
            )
            self.assertFalse(drawdown["ok"])
            self.assertIn("max_drawdown", drawdown["breach_types"])
            self.assertFalse(report["ok"])
            alerts = load_alerts(state_dir)
            breach = [a for a in alerts if a["type"] == "drawdown_breach"]
            self.assertTrue(breach, alerts)
            self.assertEqual(breach[-1]["details"]["reason"], "max_drawdown")

    def test_clean_tiny_state_monitor_passes(self):
        from kestrel.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            state_dir, cfg, _ = make_state(tmp)
            report = run_monitor(state_dir, cfg)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["alerts_count"], 0)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(["monitor", "--state", str(state_dir)])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("ok=True", out.getvalue())
            self.assertTrue(state_paths(state_dir)["monitor"].exists())


if __name__ == "__main__":
    unittest.main()
