"""Phase 8: Institutional Data Quality Engine & Quarantine Layer.

Validates raw bars and ticks without modifying raw files:
- Separates invalid rows into data/interim/quarantine/
- Writes cleaned bars to data/interim/cleaned_bars/
- Writes cleaned ticks to data/interim/cleaned_ticks/
- Flags (never deletes) extreme market moves (outliers)
- Excludes incomplete current candle from cleaned dataset
- Distinguishes market-closed weekends from missing data
- Produces PASS / WARNING / FAIL status per check
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import (
    CLEANED_BARS_DIR,
    CLEANED_TICKS_DIR,
    METADATA_DIR,
    QUARANTINE_DIR,
    RAW_BARS_DIR,
    RAW_TICKS_DIR,
    ensure_directories,
)


def _floor_to_minute_utc(ts: dt.datetime) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert("UTC").floor("min")


def clean_and_validate_m1_bars(canonical: str, digits: int, tag: str = "full") -> dict[str, Any]:
    """Validate and clean raw M1 bars for one instrument."""
    ensure_directories()
    m1_dir = RAW_BARS_DIR / "M1"
    files = sorted(m1_dir.glob(f"{canonical}_M1_{tag}_*.parquet"))
    if not files:
        return {
            "canonical_instrument": canonical,
            "data_type": "M1_BARS",
            "status": "FAIL",
            "reason": "No raw M1 files found",
            "raw_rows": 0,
            "clean_rows": 0,
            "quarantined_rows": 0,
        }

    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    raw_rows = len(df)

    # Ensure UTC
    df["time"] = pd.to_datetime(df["time"], utc=True)

    # Sort chronologically
    df = df.sort_values("time", kind="mergesort").reset_index(drop=True)

    # Identify incomplete current candle (last bar >= current UTC minute)
    now_min = _floor_to_minute_utc(dt.datetime.now(dt.timezone.utc))
    incomplete_mask = df["time"] >= now_min
    incomplete_count = int(incomplete_mask.sum())

    # Exact duplicate timestamps (chunk boundary overlaps)
    dup_mask = df.duplicated(subset=["time"], keep="first")
    dup_count = int(dup_mask.sum())

    # OHLC validity rules
    ohlc_bad = (
        (df["open"] <= 0)
        | (df["high"] <= 0)
        | (df["low"] <= 0)
        | (df["close"] <= 0)
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
        | (df["high"] < df["low"])
        | df[["open", "high", "low", "close"]].isna().any(axis=1)
    )
    ohlc_bad_count = int(ohlc_bad.sum())

    # Volume validity (tick_volume >= 0; real_volume kept separate)
    vol_bad = (df["tick_volume"] < 0) | df["tick_volume"].isna()
    vol_bad_count = int(vol_bad.sum())

    # Combine quarantine mask
    quarantine_mask = incomplete_mask | dup_mask | ohlc_bad | vol_bad
    q_df = df.loc[quarantine_mask].copy()
    if len(q_df) > 0:
        reasons = np.where(
            ohlc_bad[quarantine_mask],
            "OHLC_INVALID",
            np.where(
                vol_bad[quarantine_mask],
                "VOLUME_INVALID",
                np.where(incomplete_mask[quarantine_mask], "INCOMPLETE_CANDLE", "DUPLICATE_TIMESTAMP"),
            ),
        )
        q_df["quarantine_reason"] = reasons
        q_path = QUARANTINE_DIR / f"{canonical}_M1_quarantine.parquet"
        pq.write_table(pa.Table.from_pandas(q_df, preserve_index=False), q_path, compression="snappy")

    clean_df = df.loc[~quarantine_mask].copy().reset_index(drop=True)

    # Outlier detection (flag only, NEVER delete)
    ret = clean_df["close"].pct_change().abs()
    med_ret = float(ret.median()) if len(ret.dropna()) > 0 else 0.0
    mad_ret = float((ret - med_ret).abs().median()) if len(ret.dropna()) > 0 else 0.0
    threshold = max(0.05, med_ret + 15.0 * max(mad_ret, 1e-6))
    clean_df["flag_extreme_move"] = (ret > threshold).fillna(False)
    outlier_flag_count = int(clean_df["flag_extreme_move"].sum())

    # Gap analysis (excluding weekends: Fri >=21:00 UTC to Sun <=22:00 UTC)
    diffs = clean_df["time"].diff().dt.total_seconds().fillna(60.0)
    gap_mask = diffs > 60.0
    # Exclude weekend gaps (> 24 hours crossing Saturday)
    non_weekend_gaps = gap_mask & (diffs <= 36 * 3600) & (clean_df["time"].dt.dayofweek < 5)
    missing_minutes_est = int(((diffs[non_weekend_gaps] / 60.0) - 1.0).sum()) if non_weekend_gaps.any() else 0
    total_expected = len(clean_df) + missing_minutes_est
    missing_pct = round(100.0 * missing_minutes_est / max(total_expected, 1), 4)

    # Save cleaned M1 bars
    out_path = CLEANED_BARS_DIR / f"{canonical}_M1_clean.parquet"
    pq.write_table(pa.Table.from_pandas(clean_df, preserve_index=False), out_path, compression="snappy")

    # Determine status
    if ohlc_bad_count > 0 or vol_bad_count > 0 or len(clean_df) == 0:
        status = "WARNING" if len(clean_df) > 0 and ohlc_bad_count / max(raw_rows, 1) < 0.001 else "FAIL"
    elif missing_pct > 5.0 or outlier_flag_count > 0:
        status = "WARNING"
    else:
        status = "PASS"

    return {
        "canonical_instrument": canonical,
        "data_type": "M1_BARS",
        "status": status,
        "raw_rows": raw_rows,
        "clean_rows": len(clean_df),
        "quarantined_rows": int(len(q_df)),
        "duplicate_rows": dup_count,
        "incomplete_candles_removed": incomplete_count,
        "ohlc_invalid_rows": ohlc_bad_count,
        "volume_invalid_rows": vol_bad_count,
        "outlier_flagged_rows": outlier_flag_count,
        "missing_data_pct": missing_pct,
        "start_utc": clean_df["time"].iloc[0].isoformat() if len(clean_df) else "",
        "end_utc": clean_df["time"].iloc[-1].isoformat() if len(clean_df) else "",
    }


def clean_and_validate_ticks(canonical: str, tag: str = "full") -> dict[str, Any]:
    """Validate and clean raw ticks chunk-by-chunk to keep RAM usage low."""
    ensure_directories()
    t_dir = RAW_TICKS_DIR / canonical
    files = sorted(t_dir.glob(f"{canonical}_ticks_{tag}_*.parquet"))
    if not files:
        return {
            "canonical_instrument": canonical,
            "data_type": "TICKS",
            "status": "WARNING",
            "reason": "No raw tick files found (BAR_ONLY)",
            "raw_rows": 0,
            "clean_rows": 0,
            "quarantined_rows": 0,
            "duplicate_rows": 0,
            "bid_ask_invalid_rows": 0,
            "start_utc": "",
            "end_utc": "",
        }

    raw_rows = 0
    clean_rows = 0
    quarantined_rows = 0
    dup_rows = 0
    bid_ask_bad_rows = 0
    first_ts = None
    last_ts = None
    prev_last_row: tuple[int, float, float, float, int] | None = None

    out_dir = CLEANED_TICKS_DIR / canonical
    out_dir.mkdir(parents=True, exist_ok=True)
    q_dir = QUARANTINE_DIR / "ticks" / canonical
    q_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        df = pd.read_parquet(f)
        if len(df) == 0:
            continue
        raw_rows += len(df)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time_msc", kind="mergesort").reset_index(drop=True)

        # Bid/Ask validity: bid > 0, ask > 0, ask >= bid
        ba_bad = (df["bid"] <= 0) | (df["ask"] <= 0) | (df["ask"] < df["bid"]) | df["bid"].isna() | df["ask"].isna()
        ba_bad_cnt = int(ba_bad.sum())
        bid_ask_bad_rows += ba_bad_cnt

        # Only remove exact boundary duplicate (same time_msc, bid, ask, last, flags as previous chunk's last row)
        boundary_dup = pd.Series(False, index=df.index)
        if prev_last_row is not None and len(df) > 0:
            first_key = (
                int(df["time_msc"].iloc[0]),
                float(df["bid"].iloc[0]),
                float(df["ask"].iloc[0]),
                float(df["last"].iloc[0]),
                int(df["flags"].iloc[0]),
            )
            if first_key == prev_last_row:
                boundary_dup.iloc[0] = True
                dup_rows += 1

        q_mask = ba_bad | boundary_dup
        if q_mask.any():
            q_df = df.loc[q_mask].copy()
            q_df["quarantine_reason"] = np.where(ba_bad[q_mask], "BID_ASK_INVALID", "CHUNK_BOUNDARY_DUPLICATE")
            pq.write_table(
                pa.Table.from_pandas(q_df, preserve_index=False),
                q_dir / f.name,
                compression="snappy",
            )
            quarantined_rows += len(q_df)

        c_df = df.loc[~q_mask].reset_index(drop=True)
        if len(c_df) > 0:
            pq.write_table(
                pa.Table.from_pandas(c_df, preserve_index=False),
                out_dir / f.name,
                compression="snappy",
            )
            clean_rows += len(c_df)
            ts0 = c_df["time"].iloc[0].isoformat()
            ts1 = c_df["time"].iloc[-1].isoformat()
            if first_ts is None or ts0 < first_ts:
                first_ts = ts0
            if last_ts is None or ts1 > last_ts:
                last_ts = ts1
            prev_last_row = (
                int(c_df["time_msc"].iloc[-1]),
                float(c_df["bid"].iloc[-1]),
                float(c_df["ask"].iloc[-1]),
                float(c_df["last"].iloc[-1]),
                int(c_df["flags"].iloc[-1]),
            )

    status = "PASS" if bid_ask_bad_rows == 0 and clean_rows > 0 else ("WARNING" if clean_rows > 0 else "FAIL")
    return {
        "canonical_instrument": canonical,
        "data_type": "TICKS",
        "status": status,
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "quarantined_rows": quarantined_rows,
        "duplicate_rows": dup_rows,
        "bid_ask_invalid_rows": bid_ask_bad_rows,
        "start_utc": first_ts or "",
        "end_utc": last_ts or "",
    }


def run_quality_engine(tag: str = "full") -> list[dict[str, Any]]:
    """Run quality checks for all registered instruments."""
    reg = json.loads((METADATA_DIR / "instrument_registry.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for canonical, entry in reg["instruments"].items():
        digits = int(entry["specifications"]["digits"])
        results.append(clean_and_validate_m1_bars(canonical, digits, tag=tag))
        results.append(clean_and_validate_ticks(canonical, tag=tag))
    return results
