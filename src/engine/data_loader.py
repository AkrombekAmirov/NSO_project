"""Chunked Parquet Data Loader with SHA-256 Verification, UTC Enforcement & Adaptive IS/Val/OOS Splits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
METADATA_DIR = DATA_DIR / "metadata"
CANONICAL_BARS_DIR = DATA_DIR / "processed" / "canonical_bars"
CLEANED_TICKS_DIR = DATA_DIR / "interim" / "cleaned_ticks"

TICK_START_CUTOFF_TS = pd.Timestamp("2026-01-13T00:00:00+00:00")
VALID_TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")


class DataIntegrityGateError(RuntimeError):
    """Raised when an instrument fails BACKTEST_READY or SHA-256 manifest verification."""


@dataclass(frozen=True)
class SplitIndices:
    """Disjoint chronological indices for 60% IS / 20% Val / 20% OOS with purge/embargo gaps."""

    sample_regime: str
    total_bars: int
    purge_bars: int
    embargo_bars: int
    is_start: int
    is_end: int  # exclusive
    val_start: int
    val_end: int  # exclusive
    oos_start: int
    oos_end: int  # exclusive


@dataclass(frozen=True)
class LoadedDataset:
    canonical_instrument: str
    mt5_symbol: str
    timeframe: str
    sample_regime: str
    sha256: str
    bar_only_cutoff_utc: pd.Timestamp
    bars: pd.DataFrame
    split: SplitIndices
    contract_specs: dict[str, float | int]
    cost_specs: dict[str, float | str]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_preflight_gate() -> dict:
    gate_path = METADATA_DIR / "preflight_gate_status.json"
    if not gate_path.exists():
        raise DataIntegrityGateError(
            f"Pre-flight gate file missing at {gate_path}. Run Phase A audit first."
        )
    return json.loads(gate_path.read_text(encoding="utf-8"))


def compute_adaptive_split(
    n_bars: int,
    sample_regime: str = "FULL_SAMPLE",
    is_ratio: float = 0.60,
    val_ratio: float = 0.20,
    oos_ratio: float = 0.20,
    purge_bars: int = 1,
    embargo_bars: int | None = None,
) -> SplitIndices:
    """Compute chronological 60/20/20 IS/Val/OOS indices with purge + embargo separation.

    Adapts embargo automatically in LOW_SAMPLE mode (US500r / USTECr) so short histories
    preserve clean non-overlapping Val and OOS windows without starving test samples.
    """
    if not np.isclose(is_ratio + val_ratio + oos_ratio, 1.0, atol=1e-6):
        raise ValueError("IS + Val + OOS ratios must sum to 1.0")
    if n_bars < 50:
        raise ValueError(f"Insufficient bars ({n_bars}) for institutional 60/20/20 split.")

    if embargo_bars is None:
        if sample_regime == "LOW_SAMPLE":
            embargo_bars = max(1, min(10, n_bars // 200))
        else:
            embargo_bars = max(2, min(50, n_bars // 500))

    gap = int(purge_bars) + int(embargo_bars)
    if 2 * gap >= n_bars // 3:
        raise ValueError(f"Purge+embargo gap ({gap}) too large for n_bars={n_bars}")

    raw_is_end = int(np.floor(n_bars * is_ratio))
    raw_val_end = int(np.floor(n_bars * (is_ratio + val_ratio)))

    is_start = 0
    is_end = raw_is_end
    val_start = is_end + gap
    val_end = raw_val_end
    oos_start = val_end + gap
    oos_end = n_bars

    if not (is_start < is_end < val_start < val_end < oos_start < oos_end):
        raise ValueError(f"Invalid split boundaries computed for n_bars={n_bars}, gap={gap}")

    return SplitIndices(
        sample_regime=sample_regime,
        total_bars=n_bars,
        purge_bars=int(purge_bars),
        embargo_bars=int(embargo_bars),
        is_start=is_start,
        is_end=is_end,
        val_start=val_start,
        val_end=val_end,
        oos_start=oos_start,
        oos_end=oos_end,
    )


def iter_canonical_bar_chunks(
    canonical_instrument: str,
    timeframe: str = "M1",
    batch_size: int = 250_000,
    verify_hash: bool = True,
) -> Iterator[pd.DataFrame]:
    """Stream canonical bars in bounded PyArrow batches without loading entire dataset at once."""
    if timeframe not in VALID_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Valid: {VALID_TIMEFRAMES}")

    gate = load_preflight_gate()
    inst = gate.get("instruments", {}).get(canonical_instrument)
    if inst is None:
        raise DataIntegrityGateError(f"Unknown canonical instrument: {canonical_instrument}")
    if inst.get("backtest_readiness") != "BACKTEST_READY":
        raise DataIntegrityGateError(
            f"Instrument {canonical_instrument} is NOT BACKTEST_READY (status={inst.get('backtest_readiness')})"
        )

    bar_path = CANONICAL_BARS_DIR / timeframe / f"{canonical_instrument}_{timeframe}_canonical.parquet"
    if not bar_path.exists():
        raise FileNotFoundError(f"Canonical Parquet file not found: {bar_path}")

    if verify_hash:
        expected_sha = inst["manifest_sha256"][timeframe]
        actual_sha = _sha256_file(bar_path)
        if actual_sha != expected_sha:
            raise DataIntegrityGateError(
                f"SHA-256 mismatch for {bar_path}: expected {expected_sha}, got {actual_sha}"
            )

    pf = pq.ParquetFile(bar_path)
    for batch in pf.iter_batches(batch_size=batch_size):
        df = batch.to_pandas()
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df["is_bar_only"] = df["time"] < TICK_START_CUTOFF_TS
        yield df


def load_canonical_dataset(
    canonical_instrument: str,
    timeframe: str = "H1",
    start_utc: str | pd.Timestamp | None = None,
    end_utc: str | pd.Timestamp | None = None,
    purge_bars: int = 1,
    embargo_bars: int | None = None,
    verify_hash: bool = True,
) -> LoadedDataset:
    """Load verified canonical bars in UTC and attach adaptive 60/20/20 IS/Val/OOS metadata."""
    gate = load_preflight_gate()
    inst = gate.get("instruments", {}).get(canonical_instrument)
    if inst is None:
        raise DataIntegrityGateError(f"Unknown canonical instrument: {canonical_instrument}")
    if inst.get("backtest_readiness") != "BACKTEST_READY":
        raise DataIntegrityGateError(
            f"GATE BLOCKED: {canonical_instrument} status is {inst.get('backtest_readiness')}"
        )

    t0 = pd.Timestamp(start_utc).tz_convert("UTC") if start_utc is not None else None
    t1 = pd.Timestamp(end_utc).tz_convert("UTC") if end_utc is not None else None

    chunks: list[pd.DataFrame] = []
    for chunk in iter_canonical_bar_chunks(
        canonical_instrument, timeframe=timeframe, verify_hash=verify_hash
    ):
        if t0 is not None:
            chunk = chunk.loc[chunk["time"] >= t0]
        if t1 is not None:
            chunk = chunk.loc[chunk["time"] <= t1]
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"No bars found for {canonical_instrument} {timeframe} in requested window.")

    bars = pd.concat(chunks, ignore_index=True)
    bars = bars.sort_values("time", kind="mergesort").reset_index(drop=True)

    # Strict monotonic UTC enforcement
    if bars["time"].dt.tz is None or str(bars["time"].dt.tz) != "UTC":
        raise DataIntegrityGateError("Timestamps are not strictly UTC!")
    if not bars["time"].is_monotonic_increasing or bars["time"].duplicated().any():
        raise DataIntegrityGateError("Timestamps are not strictly increasing without duplicates!")

    sample_regime = str(inst["sample_regime"])
    split = compute_adaptive_split(
        len(bars),
        sample_regime=sample_regime,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
    )

    return LoadedDataset(
        canonical_instrument=canonical_instrument,
        mt5_symbol=str(inst["mt5_symbol"]),
        timeframe=timeframe,
        sample_regime=sample_regime,
        sha256=str(inst["manifest_sha256"][timeframe]),
        bar_only_cutoff_utc=TICK_START_CUTOFF_TS,
        bars=bars,
        split=split,
        contract_specs=dict(inst["contract_specs"]),
        cost_specs=dict(inst["costs"]),
    )


def iter_cleaned_tick_chunks(
    canonical_instrument: str,
    start_utc: str | pd.Timestamp | None = None,
    end_utc: str | pd.Timestamp | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream real historical ticks (2026-01-13+) chunk-by-chunk; never generates synthetic ticks."""
    tick_dir = CLEANED_TICKS_DIR / canonical_instrument
    if not tick_dir.exists():
        return

    t0 = pd.Timestamp(start_utc).tz_convert("UTC") if start_utc is not None else TICK_START_CUTOFF_TS
    t1 = pd.Timestamp(end_utc).tz_convert("UTC") if end_utc is not None else None

    if t1 is not None and t1 < TICK_START_CUTOFF_TS:
        # Period is strictly BAR_ONLY — yield nothing, never synthesize ticks
        return

    for p in sorted(tick_dir.glob("*.parquet")):
        pf = pq.ParquetFile(p)
        first_ts = pd.to_datetime(pf.read_row_group(0, columns=["time"]).to_pandas()["time"].iloc[0], utc=True)
        last_ts = pd.to_datetime(
            pf.read_row_group(pf.num_row_groups - 1, columns=["time"]).to_pandas()["time"].iloc[-1],
            utc=True,
        )
        if t1 is not None and first_ts > t1:
            continue
        if t0 is not None and last_ts < t0:
            continue

        df = pd.read_parquet(p)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        if t0 is not None:
            df = df.loc[df["time"] >= t0]
        if t1 is not None:
            df = df.loc[df["time"] <= t1]
        if len(df) > 0:
            yield df.reset_index(drop=True)
