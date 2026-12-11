"""Broker Connectivity, Strict DEMO Lock, Heartbeat Auto-Reconnect & Closed-Bar Market Data Gateway."""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "data" / "metadata" / "instrument_registry.json"


class SecurityViolationError(RuntimeError):
    """Hard security block raised immediately if MT5 terminal is logged into a REAL or non-DEMO account."""


@dataclass(frozen=True)
class SymbolBrokerSpec:
    canonical_name: str
    mt5_symbol: str
    digits: int
    point: float
    trade_tick_size: float
    trade_tick_value: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    filling_mode: int
    median_spread_pts: float

    @property
    def dollar_per_price_unit(self) -> float:
        """Exact USD PnL for a 1.00 price unit move on 1.00 standard lot (`trade_tick_value / trade_tick_size`)."""
        if self.trade_tick_size > 0.0 and self.trade_tick_value > 0.0:
            return float(self.trade_tick_value / self.trade_tick_size)
        return float(self.contract_size)


@dataclass(frozen=True)
class HeartbeatTelemetry:
    connected: bool
    trade_allowed: bool
    is_demo: bool
    server: str
    account_login_masked: str
    currency: str
    balance_usd: float
    equity_usd: float
    margin_free_usd: float
    ping_ms: float
    spreads_pts: dict[str, float]
    checked_at_utc: str
    status_message: str


LIVE_CANONICAL_UNIVERSE = ("XAUUSD", "SPX500", "NAS100")

DEFAULT_MEDIAN_SPREADS_PTS = {
    "XAUUSDr": 90.0,
    "US500r": 3.0,
    "USTECr": 6.0,
}


class MT5Gateway:
    """Institutional passwordless MT5 Gateway with mandatory DEMO account lock and exponential reconnect."""

    def __init__(
        self,
        mt5_module: Any | None = None,
        registry_path: Path | None = None,
        heartbeat_interval_sec: float = 5.0,
        stale_quote_max_age_sec: float = 60.0,
    ) -> None:
        self._mt5 = mt5_module
        self.registry_path = registry_path or REGISTRY_PATH
        self.heartbeat_interval_sec = float(heartbeat_interval_sec)
        self.stale_quote_max_age_sec = float(stale_quote_max_age_sec)
        self._connected: bool = False
        self._specs_by_canonical: dict[str, SymbolBrokerSpec] = {}
        self._specs_by_mt5: dict[str, SymbolBrokerSpec] = {}
        self._last_heartbeat: HeartbeatTelemetry | None = None
        self._load_registry_specs()

    def _get_mt5(self) -> Any:
        if self._mt5 is None:
            import MetaTrader5 as mt5

            self._mt5 = mt5
        return self._mt5

    def _load_registry_specs(self) -> None:
        if not self.registry_path.exists():
            return
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        for canonical in LIVE_CANONICAL_UNIVERSE:
            item = raw.get("instruments", {}).get(canonical)
            if not item or not item.get("specifications"):
                continue
            sp = item["specifications"]
            mt5_sym = str(item["selected_symbol"])
            spec = SymbolBrokerSpec(
                canonical_name=canonical,
                mt5_symbol=mt5_sym,
                digits=int(sp["digits"]),
                point=float(sp["point"]),
                trade_tick_size=float(sp["trade_tick_size"]),
                trade_tick_value=float(sp["trade_tick_value"]),
                contract_size=float(sp["contract_size"]),
                volume_min=float(sp["volume_min"]),
                volume_max=float(sp["volume_max"]),
                volume_step=float(sp["volume_step"]),
                filling_mode=int(sp.get("filling_mode", 3)),
                median_spread_pts=DEFAULT_MEDIAN_SPREADS_PTS.get(mt5_sym, max(float(sp.get("spread", 10)), 1.0)),
            )
            self._specs_by_canonical[canonical] = spec
            self._specs_by_mt5[mt5_sym] = spec

    def get_spec(self, symbol_or_canonical: str) -> SymbolBrokerSpec:
        if symbol_or_canonical in self._specs_by_canonical:
            return self._specs_by_canonical[symbol_or_canonical]
        if symbol_or_canonical in self._specs_by_mt5:
            return self._specs_by_mt5[symbol_or_canonical]
        raise KeyError(f"Unknown live symbol '{symbol_or_canonical}'")

    def verify_demo_lock_or_raise(self) -> Any:
        """Enforce mandatory DEMO lock. Raises SecurityViolationError immediately on REAL/CONTEST accounts."""
        mt5 = self._get_mt5()
        acct = mt5.account_info()
        if acct is None:
            raise ConnectionError("MT5 account_info() returned None.")
        demo_const = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        if int(acct.trade_mode) != int(demo_const):
            raise SecurityViolationError(
                f"SECURITY BLOCK: Active MT5 account trade_mode={acct.trade_mode} is NOT DEMO! "
                "Live/Real order routing is strictly prohibited in Stage 4."
            )
        return acct

    def connect(self) -> HeartbeatTelemetry:
        """Attach to running MT5 terminal without embedded passwords and validate DEMO lock."""
        mt5 = self._get_mt5()
        t0 = time.perf_counter()
        if not mt5.initialize():
            err = mt5.last_error()
            self._connected = False
            raise ConnectionError(f"MT5 initialize() failed: {err}")

        try:
            acct = self.verify_demo_lock_or_raise()
            term = mt5.terminal_info()
            if term is None or not bool(term.connected):
                self._connected = False
                raise ConnectionError("MT5 terminal is open but disconnected from broker server.")

            # Select and refresh live symbol specs
            for canonical, old_spec in list(self._specs_by_canonical.items()):
                mt5.symbol_select(old_spec.mt5_symbol, True)
                info = mt5.symbol_info(old_spec.mt5_symbol)
                if info is not None:
                    updated = SymbolBrokerSpec(
                        canonical_name=canonical,
                        mt5_symbol=old_spec.mt5_symbol,
                        digits=int(info.digits),
                        point=float(info.point),
                        trade_tick_size=float(info.trade_tick_size),
                        trade_tick_value=float(info.trade_tick_value),
                        contract_size=float(info.trade_contract_size),
                        volume_min=float(info.volume_min),
                        volume_max=float(info.volume_max),
                        volume_step=float(info.volume_step),
                        filling_mode=int(getattr(info, "filling_mode", old_spec.filling_mode)),
                        median_spread_pts=old_spec.median_spread_pts,
                    )
                    self._specs_by_canonical[canonical] = updated
                    self._specs_by_mt5[old_spec.mt5_symbol] = updated

            self._connected = True
            ipc_ms = (time.perf_counter() - t0) * 1000.0
            return self.heartbeat(fallback_ping_ms=ipc_ms)
        except SecurityViolationError:
            self._connected = False
            mt5.shutdown()
            raise
        except Exception:
            self._connected = False
            raise

    def disconnect(self) -> None:
        if self._mt5 is not None:
            try:
                self._mt5.shutdown()
            except Exception:
                pass
        self._connected = False

    def ensure_connected_with_backoff(self, max_attempts: int = 4, base_delay_sec: float = 1.0) -> HeartbeatTelemetry:
        """Reconnect with exponential backoff (1s, 2s, 4s, 8s); never retries SecurityViolationError."""
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                if self._connected:
                    hb = self.heartbeat()
                    if hb.connected:
                        return hb
                return self.connect()
            except SecurityViolationError:
                raise
            except Exception as exc:
                last_exc = exc
                self._connected = False
                if attempt < max_attempts - 1:
                    time.sleep(base_delay_sec * (2**attempt))
        raise ConnectionError(f"MT5 reconnect failed after {max_attempts} attempts: {last_exc}")

    def heartbeat(self, fallback_ping_ms: float = 0.0) -> HeartbeatTelemetry:
        """Poll terminal connectivity, trade_allowed, DEMO lock, ping, and live Bid/Ask spreads."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        mt5 = self._get_mt5()
        t0 = time.perf_counter()
        term = mt5.terminal_info()
        if term is None or not bool(term.connected):
            self._connected = False
            hb = HeartbeatTelemetry(
                connected=False,
                trade_allowed=False,
                is_demo=False,
                server="DISCONNECTED",
                account_login_masked="N/A",
                currency="USD",
                balance_usd=0.0,
                equity_usd=0.0,
                margin_free_usd=0.0,
                ping_ms=0.0,
                spreads_pts={},
                checked_at_utc=now_iso,
                status_message="UZILGAN",
            )
            self._last_heartbeat = hb
            return hb

        acct = self.verify_demo_lock_or_raise()
        ipc_ms = (time.perf_counter() - t0) * 1000.0
        raw_ping_us = float(getattr(term, "ping_last", 0) or 0)
        ping_ms = (raw_ping_us / 1000.0) if raw_ping_us > 0 else max(fallback_ping_ms, ipc_ms)

        now_unix = time.time()
        spreads: dict[str, float] = {}
        for mt5_sym, spec in self._specs_by_mt5.items():
            mt5.symbol_select(mt5_sym, True)
            info = mt5.symbol_info(mt5_sym)
            pt = float(info.point) if (info is not None and float(getattr(info, "point", 0.0)) > 0.0) else spec.point
            tk = mt5.symbol_info_tick(mt5_sym)
            if tk is not None and float(tk.bid) > 0.0 and float(tk.ask) >= float(tk.bid):
                tk_time = getattr(tk, "time", None)
                is_stale = tk_time is not None and (float(tk_time) <= 0.0 or (now_unix - float(tk_time)) > self.stale_quote_max_age_sec)
                spreads[mt5_sym] = -1.0 if is_stale else round((float(tk.ask) - float(tk.bid)) / pt, 2)
            else:
                spreads[mt5_sym] = -1.0

        login_str = str(getattr(acct, "login", ""))
        masked = f"***{login_str[-4:]}" if len(login_str) >= 4 else "DEMO"
        trade_ok = bool(getattr(term, "trade_allowed", False)) and bool(getattr(acct, "trade_allowed", True))
        server = str(getattr(acct, "server", "Exness-Demo"))

        hb = HeartbeatTelemetry(
            connected=True,
            trade_allowed=trade_ok,
            is_demo=True,
            server=server,
            account_login_masked=masked,
            currency=str(getattr(acct, "currency", "USD")),
            balance_usd=float(getattr(acct, "balance", 0.0)),
            equity_usd=float(getattr(acct, "equity", 0.0)),
            margin_free_usd=float(getattr(acct, "margin_free", 0.0)),
            ping_ms=round(ping_ms, 2),
            spreads_pts=spreads,
            checked_at_utc=now_iso,
            status_message=f"ULANGAN: {server} ({masked}) | Ping: {ping_ms:.1f}ms",
        )
        self._connected = True
        self._last_heartbeat = hb
        return hb

    def get_live_quote(self, symbol_or_canonical: str, now_unix: float | None = None) -> dict[str, Any]:
        """Fetch real-time Bid, Ask, Mid, live `(ask - bid) / point` Spread, and 60s `STALE_QUOTE` validation."""
        spec = self.get_spec(symbol_or_canonical)
        mt5 = self._get_mt5()
        # Mandatory Market Watch subscription before polling live tick
        mt5.symbol_select(spec.mt5_symbol, True)
        info = mt5.symbol_info(spec.mt5_symbol)
        point = float(info.point) if (info is not None and float(getattr(info, "point", 0.0)) > 0.0) else spec.point

        tk = mt5.symbol_info_tick(spec.mt5_symbol)
        now_ts = float(now_unix if now_unix is not None else time.time())

        bid = float(getattr(tk, "bid", 0.0)) if tk is not None else 0.0
        ask = float(getattr(tk, "ask", 0.0)) if tk is not None else 0.0
        tk_time = getattr(tk, "time", None) if tk is not None else None
        age_sec = (now_ts - float(tk_time)) if tk_time is not None else 0.0

        invalid_prices = (tk is None) or (bid <= 0.0) or (ask <= 0.0) or (ask < bid)
        expired_tick = (tk_time is not None) and (float(tk_time) <= 0.0 or age_sec > self.stale_quote_max_age_sec)

        if invalid_prices or expired_tick:
            return {
                "bid": max(0.0, bid),
                "ask": max(0.0, ask),
                "mid": 0.5 * (bid + ask) if (bid > 0.0 and ask > 0.0) else 0.0,
                "spread_pts": -1.0,
                "spread_status": "STALE_QUOTE",
                "is_stale": True,
                "quote_age_sec": round(age_sec, 2),
                "time_msc": float(getattr(tk, "time_msc", now_ts * 1000.0)) if tk is not None else now_ts * 1000.0,
            }

        spread_pts = round((ask - bid) / point, 2)
        return {
            "bid": bid,
            "ask": ask,
            "mid": 0.5 * (bid + ask),
            "spread_pts": spread_pts,
            "spread_status": f"{spread_pts:.1f}",
            "is_stale": False,
            "quote_age_sec": round(max(0.0, age_sec), 2),
            "time_msc": float(getattr(tk, "time_msc", now_ts * 1000.0)),
        }

    def fetch_closed_bars(self, symbol_or_canonical: str, timeframe: str, count: int = 350) -> pd.DataFrame:
        """Fetch strictly CLOSED candles (`pos=1`, excluding forming candle `pos=0`) in UTC."""
        spec = self.get_spec(symbol_or_canonical)
        mt5 = self._get_mt5()
        tf_map = {
            "M1": getattr(mt5, "TIMEFRAME_M1", 1),
            "M5": getattr(mt5, "TIMEFRAME_M5", 5),
            "M15": getattr(mt5, "TIMEFRAME_M15", 15),
            "M30": getattr(mt5, "TIMEFRAME_M30", 30),
            "H1": getattr(mt5, "TIMEFRAME_H1", 16385),
            "H4": getattr(mt5, "TIMEFRAME_H4", 16388),
            "D1": getattr(mt5, "TIMEFRAME_D1", 16408),
        }
        if timeframe not in tf_map:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        # start_pos = 1 guarantees index 0 (the unclosed live forming bar) is NEVER included!
        rates = mt5.copy_rates_from_pos(spec.mt5_symbol, tf_map[timeframe], 1, int(count))
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No closed bars returned for {spec.mt5_symbol} {timeframe}")

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.sort_values("time", kind="mergesort").reset_index(drop=True)
        if "real_volume" not in df.columns:
            df["real_volume"] = 0.0
        df["is_bar_only"] = False
        return df

    def detect_supported_filling_mode(self, symbol_or_canonical: str) -> int:
        """Detect broker-supported MT5 order filling mode (FOK -> IOC -> RETURN)."""
        spec = self.get_spec(symbol_or_canonical)
        mt5 = self._get_mt5()
        fm = spec.filling_mode
        fok_flag = 1  # SYMBOL_FILLING_FOK bitmask
        ioc_flag = 2  # SYMBOL_FILLING_IOC bitmask
        if fm & ioc_flag:
            return int(getattr(mt5, "ORDER_FILLING_IOC", 1))
        if fm & fok_flag:
            return int(getattr(mt5, "ORDER_FILLING_FOK", 0))
        return int(getattr(mt5, "ORDER_FILLING_RETURN", 2))
