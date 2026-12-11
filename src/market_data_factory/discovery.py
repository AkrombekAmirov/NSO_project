"""Phase 4: Automatic Instrument Discovery & Specification Registry."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5

from .config import (
    METADATA_DIR,
    RAW_SOURCE_ID,
    SYMBOL_SEARCH_PATTERNS,
    TARGET_CANONICAL_INSTRUMENTS,
    ensure_directories,
)
from .mt5_client import connect_mt5_readonly, disconnect_mt5


def _symbol_info_to_dict(info: Any) -> dict[str, Any]:
    """Convert MT5 SymbolInfo named tuple to a JSON-serializable dict with all fields."""
    raw = info._asdict()
    # Explicit structured core fields + full raw broker specs
    return {
        "symbol_name": raw.get("name"),
        "description": raw.get("description"),
        "path": raw.get("path"),
        "visible": raw.get("visible"),
        "select": raw.get("select"),
        "digits": raw.get("digits"),
        "point": raw.get("point"),
        "trade_tick_size": raw.get("trade_tick_size"),
        "trade_tick_value": raw.get("trade_tick_value"),
        "trade_tick_value_profit": raw.get("trade_tick_value_profit"),
        "trade_tick_value_loss": raw.get("trade_tick_value_loss"),
        "contract_size": raw.get("trade_contract_size"),
        "volume_min": raw.get("volume_min"),
        "volume_max": raw.get("volume_max"),
        "volume_step": raw.get("volume_step"),
        "volume_limit": raw.get("volume_limit"),
        "currency_base": raw.get("currency_base"),
        "currency_profit": raw.get("currency_profit"),
        "currency_margin": raw.get("currency_margin"),
        "trade_calc_mode": raw.get("trade_calc_mode"),
        "trade_mode": raw.get("trade_mode"),
        "swap_mode": raw.get("swap_mode"),
        "swap_long": raw.get("swap_long"),
        "swap_short": raw.get("swap_short"),
        "swap_rollover3days": raw.get("swap_rollover3days"),
        "spread": raw.get("spread"),
        "spread_float": raw.get("spread_float"),
        "trade_stops_level": raw.get("trade_stops_level"),
        "trade_freeze_level": raw.get("trade_freeze_level"),
        "filling_mode": raw.get("filling_mode"),
        "expiration_mode": raw.get("expiration_mode"),
        "order_mode": raw.get("order_mode"),
        "margin_initial": raw.get("margin_initial"),
        "margin_maintenance": raw.get("margin_maintenance"),
        "margin_hedged": raw.get("margin_hedged"),
        "session_deals": raw.get("session_deals"),
        "all_broker_fields": {
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in raw.items()
        },
    }


def _match_candidates(all_symbols: list[Any], canonical: str) -> list[dict[str, Any]]:
    """Find all MT5 symbols matching a canonical instrument's known patterns."""
    patterns = [p.upper() for p in SYMBOL_SEARCH_PATTERNS.get(canonical, [canonical])]
    matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sym in all_symbols:
        name_upper = sym.name.upper()
        # Match if symbol starts with one of the patterns (handles suffixes like m, c, r, .a, etc.)
        if any(name_upper.startswith(p) for p in patterns):
            if sym.name not in seen:
                seen.add(sym.name)
                matches.append(_symbol_info_to_dict(sym))
    return matches


def discover_instruments(manual_selection: dict[str, str] | None = None) -> dict[str, Any]:
    """Discover all MT5 symbols, match target instruments, and write instrument_registry.json."""
    ensure_directories()
    ctx = connect_mt5_readonly()
    try:
        all_symbols = mt5.symbols_get()
        if all_symbols is None:
            raise RuntimeError(f"mt5.symbols_get() returned None: {mt5.last_error()}")

        all_symbols_list = list(all_symbols)
        instruments: dict[str, Any] = {}
        ambiguous: dict[str, list[str]] = {}
        missing: list[str] = []

        for canonical in TARGET_CANONICAL_INSTRUMENTS:
            candidates = _match_candidates(all_symbols_list, canonical)
            candidate_names = [c["symbol_name"] for c in candidates]

            selected_spec: dict[str, Any] | None = None
            selection_status = "UNRESOLVED"

            if manual_selection and canonical in manual_selection:
                chosen = manual_selection[canonical]
                for c in candidates:
                    if c["symbol_name"] == chosen:
                        selected_spec = c
                        selection_status = "MANUAL_VERIFIED"
                        break
            elif len(candidates) == 1:
                selected_spec = candidates[0]
                selection_status = "UNIQUE_MATCH"
            elif len(candidates) == 0:
                missing.append(canonical)
                selection_status = "NOT_FOUND"
            else:
                ambiguous[canonical] = candidate_names
                selection_status = "AMBIGUOUS_MULTIPLE_CANDIDATES"

            if selected_spec is not None:
                # Ensure symbol is selected in Market Watch for history access
                mt5.symbol_select(selected_spec["symbol_name"], True)
                refreshed = mt5.symbol_info(selected_spec["symbol_name"])
                if refreshed is not None:
                    selected_spec = _symbol_info_to_dict(refreshed)

            instruments[canonical] = {
                "canonical_name": canonical,
                "selection_status": selection_status,
                "selected_symbol": selected_spec["symbol_name"] if selected_spec else None,
                "candidate_symbols": candidate_names,
                "specifications": selected_spec,
                "all_candidates_summary": [
                    {
                        "symbol_name": c["symbol_name"],
                        "description": c["description"],
                        "path": c["path"],
                        "digits": c["digits"],
                        "spread": c["spread"],
                        "contract_size": c["contract_size"],
                        "trade_mode": c["trade_mode"],
                    }
                    for c in candidates
                ],
            }

        registry = {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_id": RAW_SOURCE_ID,
            "server": ctx.server,
            "account_currency": ctx.currency,
            "account_trade_mode": ctx.trade_mode_str,
            "total_terminal_symbols": len(all_symbols_list),
            "target_instruments_count": len(TARGET_CANONICAL_INSTRUMENTS),
            "ambiguous_instruments": ambiguous,
            "missing_instruments": missing,
            "instruments": instruments,
        }

        out_path = METADATA_DIR / "instrument_registry.json"
        out_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        return registry
    finally:
        disconnect_mt5()
