"""Phase 9: Historical Spread Analytics, Commission Metadata & Slippage Stress-Test Config.

Strict rules:
- Spread computed from cleaned historical tick Bid/Ask (median, avg, p90, p95, max, by session).
- Never hardcode $3.50 commission across instruments; if broker API does not expose exact
  per-lot commission, store NULL and flag MANUAL_VERIFICATION_REQUIRED.
- Never claim real slippage from demo quotes; store separate estimated stress-test parameters.
"""

from __future__ import annotations

import csv
import json
from typing import Any

import numpy as np
import pandas as pd

from .config import CLEANED_TICKS_DIR, METADATA_DIR, ensure_directories


def _session_label(hours: np.ndarray) -> np.ndarray:
    """Classify UTC hour into Asia (00-07), London (07-13), NY (13-21), Rollover (21-24)."""
    return np.where(
        hours < 7,
        "ASIA",
        np.where(hours < 13, "LONDON", np.where(hours < 21, "NEW_YORK", "ROLLOVER")),
    )


def compute_cost_schedule() -> list[dict[str, Any]]:
    """Compute spread statistics from cleaned ticks and write data/metadata/cost_schedule.csv."""
    ensure_directories()
    reg = json.loads((METADATA_DIR / "instrument_registry.json").read_text(encoding="utf-8"))
    acct_currency = reg.get("account_currency", "USD")

    rows: list[dict[str, Any]] = []

    for canonical, entry in reg["instruments"].items():
        spec = entry["specifications"]
        mt5_symbol = entry["selected_symbol"]
        point = float(spec["point"])
        digits = int(spec["digits"])

        t_dir = CLEANED_TICKS_DIR / canonical
        files = sorted(t_dir.glob("*.parquet"))

        # Streaming / bounded sample accumulation of spreads in points
        spread_chunks: list[np.ndarray] = []
        session_spreads: dict[str, list[np.ndarray]] = {
            "ASIA": [],
            "LONDON": [],
            "NEW_YORK": [],
            "ROLLOVER": [],
        }
        total_ticks = 0

        for f in files:
            df = pd.read_parquet(f, columns=["time", "bid", "ask"])
            if len(df) == 0:
                continue
            total_ticks += len(df)
            sp_pts = np.round((df["ask"].to_numpy(dtype=np.float64) - df["bid"].to_numpy(dtype=np.float64)) / point, 4)
            # Downsample only if single chunk is huge, otherwise keep exact
            spread_chunks.append(sp_pts)
            hours = pd.to_datetime(df["time"], utc=True).dt.hour.to_numpy()
            sess = _session_label(hours)
            for sname in session_spreads:
                m = sess == sname
                if m.any():
                    session_spreads[sname].append(sp_pts[m])

        if spread_chunks:
            all_sp = np.concatenate(spread_chunks)
            sp_median = round(float(np.median(all_sp)), 4)
            sp_avg = round(float(np.mean(all_sp)), 4)
            sp_p90 = round(float(np.percentile(all_sp, 90)), 4)
            sp_p95 = round(float(np.percentile(all_sp, 95)), 4)
            sp_max = round(float(np.max(all_sp)), 4)
            sess_med = {
                s: round(float(np.median(np.concatenate(v))), 4) if v else None
                for s, v in session_spreads.items()
            }
            spread_source = "HISTORICAL_TICKS"
        else:
            sp_median = sp_avg = sp_p90 = sp_p95 = sp_max = None
            sess_med = {s: None for s in session_spreads}
            spread_source = "NO_TICKS_AVAILABLE"

        rows.append(
            {
                "canonical_instrument": canonical,
                "mt5_symbol": mt5_symbol,
                "digits": digits,
                "point": point,
                "contract_size": spec["contract_size"],
                "account_currency": acct_currency,
                "currency_profit": spec["currency_profit"],
                "spread_source": spread_source,
                "ticks_analyzed": total_ticks,
                "spread_median_pts": sp_median,
                "spread_avg_pts": sp_avg,
                "spread_p90_pts": sp_p90,
                "spread_p95_pts": sp_p95,
                "spread_max_pts": sp_max,
                "spread_asia_median_pts": sess_med["ASIA"],
                "spread_london_median_pts": sess_med["LONDON"],
                "spread_ny_median_pts": sess_med["NEW_YORK"],
                "spread_rollover_median_pts": sess_med["ROLLOVER"],
                # MT5 Python symbol_info() does not expose Exness Raw Spread exact per-lot commission
                "commission_per_lot_per_side": None,
                "commission_per_lot_round_turn": None,
                "commission_currency": acct_currency,
                "commission_verification_status": "MANUAL_VERIFICATION_REQUIRED",
                # Estimated slippage stress-test parameters (explicitly marked ESTIMATED)
                "slippage_stress_base_pts": 1.0,
                "slippage_stress_high_pts": 3.0,
                "slippage_status": "ESTIMATED_STRESS_TEST_ONLY",
            }
        )

    out_path = METADATA_DIR / "cost_schedule.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows
