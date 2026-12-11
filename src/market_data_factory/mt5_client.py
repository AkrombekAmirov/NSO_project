"""Read-only MetaTrader 5 connection manager with strict safety guards.

Safety rules enforced:
1. Connects only to an already-running / installed MT5 terminal (no credentials in code).
2. Verifies account trade_mode is DEMO; aborts immediately otherwise.
3. Verifies connected server belongs to Exness; aborts immediately otherwise.
4. Verifies terminal is connected to the network/broker.
5. Never logs account login/number or passwords.
6. Strictly read-only: no trading, order, or position functions exist here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import MetaTrader5 as mt5


class MT5SafetyError(RuntimeError):
    """Raised when any MT5 safety invariant is violated."""


@dataclass(frozen=True)
class MT5SafeContext:
    """Sanitized MT5 connection metadata (no account number or credentials)."""

    terminal_build: int
    terminal_name: str
    terminal_connected: bool
    server: str
    currency: str
    trade_mode_str: str
    leverage: int
    mt5_package_version: str


def _trade_mode_label(mode: int) -> str:
    mapping = {
        mt5.ACCOUNT_TRADE_MODE_DEMO: "DEMO",
        mt5.ACCOUNT_TRADE_MODE_CONTEST: "CONTEST",
        mt5.ACCOUNT_TRADE_MODE_REAL: "REAL",
    }
    return mapping.get(mode, f"UNKNOWN({mode})")


def connect_mt5_readonly() -> MT5SafeContext:
    """Initialize MT5 in read-only mode and enforce all safety checks."""
    if not mt5.initialize():
        err = mt5.last_error()
        raise MT5SafetyError(f"Failed to initialize MetaTrader 5 terminal: {err}")

    try:
        term = mt5.terminal_info()
        if term is None:
            raise MT5SafetyError("Unable to retrieve MT5 terminal_info().")

        if not term.connected:
            raise MT5SafetyError(
                "MT5 terminal is NOT connected to the broker server. "
                "Please check internet/terminal connection."
            )

        acct = mt5.account_info()
        if acct is None:
            raise MT5SafetyError("Unable to retrieve MT5 account_info().")

        mode_str = _trade_mode_label(acct.trade_mode)
        if acct.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise MT5SafetyError(
                f"SAFETY ABORT: Account trade_mode is {mode_str}, NOT DEMO. "
                "Real or non-demo accounts are strictly forbidden."
            )

        server = str(acct.server or "")
        if "exness" not in server.lower():
            raise MT5SafetyError(
                f"SAFETY ABORT: Connected server '{server}' is not an Exness server."
            )

        ver = mt5.version()
        build = int(ver[1]) if ver and len(ver) > 1 else int(getattr(term, "build", 0))

        return MT5SafeContext(
            terminal_build=build,
            terminal_name=str(getattr(term, "name", "MetaTrader 5")),
            terminal_connected=bool(term.connected),
            server=server,
            currency=str(acct.currency),
            trade_mode_str=mode_str,
            leverage=int(getattr(acct, "leverage", 0)),
            mt5_package_version=str(getattr(mt5, "__version__", "unknown")),
        )
    except Exception:
        mt5.shutdown()
        raise


def disconnect_mt5() -> None:
    """Cleanly shut down MT5 connection."""
    mt5.shutdown()


def get_mt5_timeframe(tf_name: str) -> Any:
    """Map timeframe string to MT5 constant."""
    mapping = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    if tf_name not in mapping:
        raise ValueError(f"Unsupported timeframe: {tf_name}")
    return mapping[tf_name]
