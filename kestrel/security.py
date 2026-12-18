from __future__ import annotations

import ipaddress
import os
import re
import subprocess
import sys

from .config import (
    ConfigError,
    DEFAULT_OPS,
    DEFAULT_RISK,
    DEFAULT_SECURITY,
    utc_now,
)

SECRET_FIELD_NAMES = {
    "api_key",
    "api_secret",
    "secret",
    "secret_key",
    "password",
    "passphrase",
    "withdrawal_key",
    "private_key",
    "hyperliquid_private_key",
    "hyperliquid_api_private_key",
}


class SecurityError(ConfigError):
    """Raised when secret handling / permissions / allowlist policy fails."""


def security_cfg(cfg: dict | None) -> dict:
    merged = dict(DEFAULT_SECURITY)
    raw = (cfg or {}).get("security")
    if isinstance(raw, dict):
        merged.update(raw)
    return merged


def ops_cfg(cfg: dict | None) -> dict:
    merged = dict(DEFAULT_OPS)
    raw = (cfg or {}).get("ops")
    if isinstance(raw, dict):
        merged.update(raw)
    return merged


def find_inline_secrets(cfg: dict | None) -> list[str]:
    found: list[str] = []

    def walk(node, path: str):
        if isinstance(node, dict):
            for key, value in node.items():
                name = str(key).lower()
                next_path = f"{path}.{key}" if path else str(key)
                if name in SECRET_FIELD_NAMES and value not in (None, "", False):
                    found.append(next_path)
                elif isinstance(value, (dict, list)):
                    walk(value, next_path)
        elif isinstance(node, list):
            for idx, value in enumerate(node):
                if isinstance(value, (dict, list)):
                    walk(value, f"{path}[{idx}]")

    walk(cfg or {}, "")
    return found


def parse_ip_allowlist(entries) -> list:
    if entries is None:
        return []
    if isinstance(entries, str):
        entries = [part.strip() for part in entries.split(",") if part.strip()]
    networks = []
    for raw in entries:
        try:
            networks.append(
                ipaddress.ip_network(str(raw).strip(), strict=False)
            )
        except ValueError as exc:
            raise SecurityError(
                f"invalid IP allowlist entry {raw!r}: {exc}"
            ) from exc
    return networks


def is_ip_allowed(ip, entries) -> bool:
    try:
        address = ipaddress.ip_address(str(ip).strip())
    except ValueError:
        return False
    try:
        networks = parse_ip_allowlist(entries)
    except SecurityError:
        return False
    return any(
        address.version == network.version and address in network
        for network in networks
    )


def _secret_env_var(sec: dict, name: str, cfg: dict | None = None) -> str:
    key = name.lower()
    if key in ("api_key", "key"):
        return str(sec.get("api_key_env", "KESTREL_API_KEY"))
    if key in ("api_secret", "secret"):
        return str(sec.get("api_secret_env", "KESTREL_API_SECRET"))
    if key in ("hyperliquid_private_key", "hyperliquid_api_private_key"):
        exec_cfg = (cfg or {}).get("execution", {}) or {}
        return str(
            exec_cfg.get(
                "hyperliquid_private_key_env",
                "KESTREL_HYPERLIQUID_API_PRIVATE_KEY",
            )
        )
    if key in ("hyperliquid_account_address", "hyperliquid_account"):
        return hyperliquid_account_env(cfg)
    return str(sec.get(name.upper(), name.upper()))


def hyperliquid_account_env(cfg: dict | None = None) -> str:
    exec_cfg = (cfg or {}).get("execution", {}) or {}
    return str(
        exec_cfg.get(
            "hyperliquid_account_env", "KESTREL_HYPERLIQUID_ACCOUNT_ADDRESS"
        )
    )


def is_hyperliquid_configured(cfg: dict | None) -> bool:
    exec_cfg = (cfg or {}).get("execution", {}) or {}
    return (
        str(exec_cfg.get("broker", "")).strip().lower() == "hyperliquid"
        or str(exec_cfg.get("venue", "")).strip().lower() == "hyperliquid"
    )


def _load_from_source(
    cfg: dict | None,
    name: str,
    env_var: str,
    *,
    env=None,
    run=None,
) -> str | None:
    sec = security_cfg(cfg)
    source = str(sec.get("api_key_source", "env")).strip().lower()
    if source == "env":
        source_env = env if env is not None else os.environ
        value = source_env.get(env_var)
        if value is None:
            return None
        value = str(value).strip()
        return value or None
    if source == "keychain":
        if sys.platform != "darwin":
            raise SecurityError(
                "keychain secret source requires macOS; set security.api_key_source=env"
            )
        runner = run or subprocess.run
        service = str(sec.get("keychain_service", "kestrel"))
        try:
            proc = runner(
                [
                    "security",
                    "find-generic-password",
                    "-s",
                    service,
                    "-a",
                    env_var,
                    "-w",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise SecurityError(
                f"failed to read secret {name!r} from keychain: {exc}"
            ) from exc
        if getattr(proc, "returncode", 1) == 0:
            value = str(getattr(proc, "stdout", "") or "").strip()
            return value or None
        return None
    raise SecurityError(
        f"security.api_key_source must be 'env' or 'keychain', got {source!r}"
    )


def load_secret(cfg: dict | None, name: str, *, env=None, run=None) -> str | None:
    """Load one API secret from env or macOS Keychain; never from config."""
    sec = security_cfg(cfg)
    env_var = _secret_env_var(sec, name, cfg)
    return _load_from_source(cfg, name, env_var, env=env, run=run)


def load_api_credentials(cfg: dict | None, *, env=None, run=None) -> dict:
    return {
        "api_key": load_secret(cfg, "api_key", env=env, run=run),
        "api_secret": load_secret(cfg, "api_secret", env=env, run=run),
    }


def load_hyperliquid_credentials(cfg: dict | None, *, env=None, run=None) -> dict:
    return {
        "account_address": load_secret(
            cfg, "hyperliquid_account_address", env=env, run=run
        ),
        "private_key": load_secret(
            cfg, "hyperliquid_private_key", env=env, run=run
        ),
    }


def redact(text: str, secrets) -> str:
    out = str(text)
    for secret in secrets or []:
        if secret:
            out = out.replace(str(secret), "***")
    return out


def credentials_status(cfg: dict | None, *, env=None) -> dict:
    sec = security_cfg(cfg)
    try:
        creds = load_api_credentials(cfg, env=env)
        hl_creds = load_hyperliquid_credentials(cfg, env=env)
        present = bool(creds.get("api_key")) and bool(creds.get("api_secret"))
        hl_present = bool(hl_creds.get("account_address")) and bool(
            hl_creds.get("private_key")
        )
    except SecurityError as exc:
        return {
            "source": sec.get("api_key_source"),
            "api_key_env": sec.get("api_key_env"),
            "api_secret_env": sec.get("api_secret_env"),
            "present": False,
            "hyperliquid_present": False,
            "error": str(exc),
        }
    return {
        "source": sec.get("api_key_source"),
        "api_key_env": sec.get("api_key_env"),
        "api_secret_env": sec.get("api_secret_env"),
        "present": present,
        "api_key_present": bool(creds.get("api_key")),
        "api_secret_present": bool(creds.get("api_secret")),
        "hyperliquid_present": hl_present,
        "hyperliquid_account_present": bool(hl_creds.get("account_address")),
        "hyperliquid_private_key_present": bool(hl_creds.get("private_key")),
    }


def _key_permission_issues(env=None) -> list[str]:
    source_env = env if env is not None else os.environ
    raw = source_env.get("KESTREL_API_KEY_PERMISSIONS") or source_env.get(
        "KESTREL_API_KEY_SCOPES"
    )
    if not raw:
        return []
    tokens = [t.lower() for t in re.split(r"[,;\s]+", str(raw)) if t.strip()]
    forbidden = [
        t
        for t in tokens
        if "withdraw" in t or "transfer" in t or "payout" in t
    ]
    if forbidden:
        return [
            "API key permissions include non-trade scopes: "
            + ", ".join(forbidden)
        ]
    return []


def security_issues(
    cfg: dict | None,
    *,
    env=None,
    require_credentials: bool = False,
    check_launch: bool = True,
) -> list[str]:
    cfg = cfg or {}
    sec = security_cfg(cfg)
    ops = ops_cfg(cfg)
    risk = {**DEFAULT_RISK, **((cfg.get("risk") or {}))}
    issues: list[str] = []

    inline = find_inline_secrets(cfg)
    if inline:
        issues.append(
            "inline secrets found in config ("
            + ", ".join(inline)
            + "); store API keys in env or keychain only"
        )
    if not bool(sec.get("trade_only", True)):
        issues.append("security.trade_only must be true (API keys must be trade-only)")
    if bool(sec.get("withdrawal_enabled", False)):
        issues.append(
            "security.withdrawal_enabled must be false (no withdrawal permission)"
        )
    source = str(sec.get("api_key_source", "")).strip().lower()
    if source not in ("env", "keychain"):
        issues.append(
            f"security.api_key_source must be 'env' or 'keychain', got {source!r}"
        )
    issues.extend(_key_permission_issues(env=env))

    try:
        networks = parse_ip_allowlist(sec.get("ip_allowlist") or [])
    except SecurityError as exc:
        issues.append(str(exc))
        networks = []
    if bool(sec.get("require_ip_allowlist", True)) and not networks:
        issues.append(
            "IP allowlist is required; set security.ip_allowlist to allowed CIDRs"
        )

    if check_launch and bool(ops.get("require_launch_limits", True)):
        capital = float(cfg.get("initial_capital", 10000.0))
        max_capital = float(ops.get("max_launch_capital", 250.0))
        if capital > max_capital + 1e-9:
            issues.append(
                f"initial_capital {capital} exceeds launch cap {max_capital}; "
                "start with tiny capital (e.g. `init --tiny`)"
            )
        max_position = float(ops.get("max_launch_position_notional", 50.0))
        position_cap = float(risk.get("max_position_notional", 0.0) or 0.0)
        if position_cap <= 0 or position_cap > max_position + 1e-9:
            issues.append(
                f"risk.max_position_notional {position_cap} exceeds launch cap "
                f"{max_position}; use a tight cap"
            )
        max_orders = int(ops.get("max_launch_orders_per_day", 5))
        orders = int(risk.get("max_orders_per_day", 0) or 0)
        if orders <= 0 or orders > max_orders:
            issues.append(
                f"risk.max_orders_per_day {orders} exceeds launch cap {max_orders}"
            )

    if require_credentials:
        if is_hyperliquid_configured(cfg):
            creds = load_hyperliquid_credentials(cfg, env=env)
            if not creds.get("account_address") or not creds.get("private_key"):
                issues.append(
                    "missing Hyperliquid API credentials in configured secret "
                    f"source ({source}): set {hyperliquid_account_env(cfg)} and "
                    f"{_secret_env_var(sec, 'hyperliquid_private_key', cfg)}"
                )
        else:
            creds = load_api_credentials(cfg, env=env)
            if not creds.get("api_key") or not creds.get("api_secret"):
                issues.append(
                    f"missing API credentials in configured secret source ({source})"
                )
    return issues


def validate_security_config(
    cfg: dict | None,
    *,
    env=None,
    require_credentials: bool = False,
    check_launch: bool = True,
) -> None:
    issues = security_issues(
        cfg,
        env=env,
        require_credentials=require_credentials,
        check_launch=check_launch,
    )
    if issues:
        raise SecurityError("; ".join(issues))


def validate_key_safety(cfg: dict | None, *, env=None) -> None:
    """Hard fail-closed gate for trading paths: no inline keys, trade-only."""
    cfg = cfg or {}
    sec = security_cfg(cfg)
    issues: list[str] = []
    inline = find_inline_secrets(cfg)
    if inline:
        issues.append(
            "inline secrets found in config ("
            + ", ".join(inline)
            + "); store API keys in env or keychain only"
        )
    if not bool(sec.get("trade_only", True)):
        issues.append("security.trade_only must be true (API keys must be trade-only)")
    if bool(sec.get("withdrawal_enabled", False)):
        issues.append(
            "security.withdrawal_enabled must be false (no withdrawal permission)"
        )
    source = str(sec.get("api_key_source", "")).strip().lower()
    if source not in ("env", "keychain"):
        issues.append(
            f"security.api_key_source must be 'env' or 'keychain', got {source!r}"
        )
    try:
        parse_ip_allowlist(sec.get("ip_allowlist") or [])
    except SecurityError as exc:
        issues.append(str(exc))
    issues.extend(_key_permission_issues(env=env))
    if issues:
        raise SecurityError("; ".join(issues))


def security_audit(
    cfg: dict | None,
    *,
    env=None,
    require_credentials: bool = False,
    check_launch: bool = True,
) -> dict:
    cfg = cfg or {}
    sec = security_cfg(cfg)
    ops = ops_cfg(cfg)
    risk = {**DEFAULT_RISK, **((cfg.get("risk") or {}))}
    try:
        networks = parse_ip_allowlist(sec.get("ip_allowlist") or [])
        allowlist_valid = True
    except SecurityError:
        networks = []
        allowlist_valid = False
    issues = security_issues(
        cfg,
        env=env,
        require_credentials=require_credentials,
        check_launch=check_launch,
    )
    return {
        "ok": not issues,
        "issues": issues,
        "checked_at": utc_now(),
        "security": {
            "trade_only": bool(sec.get("trade_only", True)),
            "withdrawal_enabled": bool(sec.get("withdrawal_enabled", False)),
            "api_key_source": sec.get("api_key_source"),
            "ip_allowlist": list(sec.get("ip_allowlist") or []),
            "ip_allowlist_valid": allowlist_valid,
            "ip_allowlist_entries": len(networks),
            "require_ip_allowlist": bool(sec.get("require_ip_allowlist", True)),
            "inline_secrets": find_inline_secrets(cfg),
        },
        "credentials": credentials_status(cfg, env=env),
        "launch_limits": {
            "initial_capital": float(cfg.get("initial_capital", 0.0)),
            "max_launch_capital": float(ops.get("max_launch_capital", 250.0)),
            "max_position_notional": float(risk.get("max_position_notional", 0.0)),
            "max_launch_position_notional": float(
                ops.get("max_launch_position_notional", 50.0)
            ),
            "max_orders_per_day": int(risk.get("max_orders_per_day", 0)),
            "max_launch_orders_per_day": int(
                ops.get("max_launch_orders_per_day", 5)
            ),
        },
    }
