"""Phase 6.2 & 10: Canonical Bar Aggregation from Cleaned M1 Source.

Builds M1, M5, M15, M30, H1, H4, D1 from the single cleaned M1 source
with strict UTC alignment and excludes any incomplete trailing candle.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import (
    CANONICAL_BARS_DIR,
    CLEANED_BARS_DIR,
    METADATA_DIR,
    RAW_SOURCE_ID,
    TIMEFRAME_MINUTES,
    TIMEFRAMES,
    ensure_directories,
)

PANDAS_RESAMPLE_RULES = {
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
}


def build_canonical_bars_for_instrument(canonical: str, mt5_symbol: str) -> dict[str, int]:
    """Aggregate cleaned M1 bars into all canonical timeframes."""
    ensure_directories()
    m1_path = CLEANED_BARS_DIR / f"{canonical}_M1_clean.parquet"
    if not m1_path.exists():
        return {}

    m1 = pd.read_parquet(m1_path)
    if len(m1) == 0:
        return {}

    m1["time"] = pd.to_datetime(m1["time"], utc=True)
    m1 = m1.sort_values("time").reset_index(drop=True)
    now_utc = pd.Timestamp(dt.datetime.now(dt.timezone.utc))

    counts: dict[str, int] = {}

    # Save canonical M1 directly from cleaned M1
    m1_out = CANONICAL_BARS_DIR / "M1" / f"{canonical}_M1_canonical.parquet"
    pq.write_table(pa.Table.from_pandas(m1, preserve_index=False), m1_out, compression="snappy")
    counts["M1"] = len(m1)

    m1_idx = m1.set_index("time")

    for tf in TIMEFRAMES:
        if tf == "M1":
            continue
        rule = PANDAS_RESAMPLE_RULES[tf]
        agg = m1_idx.resample(rule, label="left", closed="left").agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            tick_volume=("tick_volume", "sum"),
            spread=("spread", "mean"),
            real_volume=("real_volume", "sum"),
            flag_extreme_move=("flag_extreme_move", "any"),
        )
        agg = agg.dropna(subset=["open", "high", "low", "close"]).reset_index()

        # Exclude current incomplete candle for this timeframe
        tf_delta = pd.Timedelta(minutes=TIMEFRAME_MINUTES[tf])
        agg = agg.loc[(agg["time"] + tf_delta) <= now_utc].reset_index(drop=True)

        agg["source"] = f"{RAW_SOURCE_ID}_canonical_from_m1"
        agg["symbol"] = mt5_symbol
        agg["canonical_instrument"] = canonical

        out_path = CANONICAL_BARS_DIR / tf / f"{canonical}_{tf}_canonical.parquet"
        pq.write_table(pa.Table.from_pandas(agg, preserve_index=False), out_path, compression="snappy")
        counts[tf] = len(agg)

    return counts


def build_all_canonical_bars() -> dict[str, dict[str, int]]:
    """Build canonical bars for all registered instruments."""
    reg = json.loads((METADATA_DIR / "instrument_registry.json").read_text(encoding="utf-8"))
    summary: dict[str, dict[str, int]] = {}
    for canonical, entry in reg["instruments"].items():
        summary[canonical] = build_canonical_bars_for_instrument(canonical, entry["selected_symbol"])
    return summary
