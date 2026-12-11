"""Phase 6 & 7: Resumable Chunked Market Data Collector (Bars & Ticks).

Enforces:
- Immutable raw Parquet files (never overwrites existing verified chunks).
- SHA-256 hashing of every written file.
- Resumable checkpointing per instrument/timeframe/chunk.
- Strict UTC timestamps.
- CPU & RAM telemetry logging.
- Preserves tick millisecond ordering without dropping legitimate same-millisecond quotes.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from .config import (
    CHECKPOINT_DIR,
    LOGS_DIR,
    METADATA_DIR,
    RAW_BARS_DIR,
    RAW_SOURCE_ID,
    RAW_TICKS_DIR,
    REPORTS_DIR,
    TICK_CHUNK_DAYS,
    TIMEFRAMES,
    ensure_directories,
)
from .mt5_client import connect_mt5_readonly, disconnect_mt5, get_mt5_timeframe

logger = logging.getLogger("market_data_factory.collector")


def _setup_logging() -> None:
    ensure_directories()
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / "collector.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_checkpoint(name: str) -> dict[str, Any]:
    p = CHECKPOINT_DIR / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"completed_chunks": {}}


def _save_checkpoint(name: str, data: dict[str, Any]) -> None:
    p = CHECKPOINT_DIR / f"{name}.json"
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _iter_monthly_windows(start_utc: dt.datetime, end_utc: dt.datetime):
    """Yield (chunk_id, chunk_start, chunk_end) monthly UTC windows."""
    cur = dt.datetime(start_utc.year, start_utc.month, 1, tzinfo=dt.timezone.utc)
    while cur < end_utc:
        if cur.month == 12:
            nxt = dt.datetime(cur.year + 1, 1, 1, tzinfo=dt.timezone.utc)
        else:
            nxt = dt.datetime(cur.year, cur.month + 1, 1, tzinfo=dt.timezone.utc)
        w_start = max(cur, start_utc)
        w_end = min(nxt, end_utc)
        chunk_id = f"{cur.year:04d}-{cur.month:02d}"
        yield chunk_id, w_start, w_end
        cur = nxt


def _iter_day_windows(start_utc: dt.datetime, end_utc: dt.datetime, step_days: int = TICK_CHUNK_DAYS):
    """Yield (chunk_id, chunk_start, chunk_end) multi-day UTC windows for ticks."""
    cur = start_utc
    delta = dt.timedelta(days=step_days)
    while cur < end_utc:
        nxt = min(cur + delta, end_utc)
        chunk_id = f"{cur.strftime('%Y%m%d')}_{nxt.strftime('%Y%m%d')}"
        yield chunk_id, cur, nxt
        cur = nxt


def _write_parquet_immutable(df: pd.DataFrame, out_path: Path) -> tuple[str, int]:
    """Write Parquet file only if it does not already exist; return (sha256, file_size)."""
    if out_path.exists():
        return sha256_file(out_path), out_path.stat().st_size

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    return sha256_file(out_path), out_path.stat().st_size


def _collect_bars_for_symbol(
    canonical: str,
    mt5_symbol: str,
    tf_name: str,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
    tag: str,
) -> dict[str, Any]:
    """Collect OHLC bars in monthly chunks with checkpointing."""
    mt5_tf = get_mt5_timeframe(tf_name)
    ckpt_name = f"bars_{tag}_{canonical}_{tf_name}"
    ckpt = _load_checkpoint(ckpt_name)
    completed = ckpt["completed_chunks"]

    total_rows = 0
    files_written = 0
    files_skipped = 0

    for chunk_id, w_start, w_end in _iter_monthly_windows(start_utc, end_utc):
        out_path = RAW_BARS_DIR / tf_name / f"{canonical}_{tf_name}_{tag}_{chunk_id}.parquet"
        if chunk_id in completed and out_path.exists():
            total_rows += completed[chunk_id].get("rows", 0)
            files_skipped += 1
            continue

        rates = mt5.copy_rates_range(mt5_symbol, mt5_tf, w_start, w_end)
        if rates is None or len(rates) == 0:
            completed[chunk_id] = {"rows": 0, "file": None, "sha256": None}
            _save_checkpoint(ckpt_name, ckpt)
            continue

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df["source"] = RAW_SOURCE_ID
        df["symbol"] = mt5_symbol
        df["canonical_instrument"] = canonical

        digest, size_bytes = _write_parquet_immutable(df, out_path)
        completed[chunk_id] = {
            "rows": int(len(df)),
            "file": str(out_path),
            "sha256": digest,
            "size_bytes": size_bytes,
            "start_utc": df["time"].iloc[0].isoformat(),
            "end_utc": df["time"].iloc[-1].isoformat(),
            "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        _save_checkpoint(ckpt_name, ckpt)
        total_rows += len(df)
        files_written += 1

    return {
        "canonical": canonical,
        "timeframe": tf_name,
        "total_rows": total_rows,
        "files_written": files_written,
        "files_skipped": files_skipped,
    }


def _collect_ticks_for_symbol(
    canonical: str,
    mt5_symbol: str,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
    tag: str,
) -> dict[str, Any]:
    """Collect historical ticks in bounded day chunks with checkpointing."""
    ckpt_name = f"ticks_{tag}_{canonical}"
    ckpt = _load_checkpoint(ckpt_name)
    completed = ckpt["completed_chunks"]

    total_rows = 0
    files_written = 0
    files_skipped = 0

    for chunk_id, w_start, w_end in _iter_day_windows(start_utc, end_utc):
        out_path = RAW_TICKS_DIR / canonical / f"{canonical}_ticks_{tag}_{chunk_id}.parquet"
        if chunk_id in completed and out_path.exists():
            total_rows += completed[chunk_id].get("rows", 0)
            files_skipped += 1
            continue

        ticks = mt5.copy_ticks_range(mt5_symbol, w_start, w_end, mt5.COPY_TICKS_ALL)
        if ticks is None or len(ticks) == 0:
            completed[chunk_id] = {"rows": 0, "file": None, "sha256": None}
            _save_checkpoint(ckpt_name, ckpt)
            continue

        df = pd.DataFrame(ticks)
        # Ensure required tick columns
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df["time_msc"] = df["time_msc"].astype(np.int64)
        df["source"] = RAW_SOURCE_ID
        df["symbol"] = mt5_symbol
        keep_cols = ["time", "time_msc", "bid", "ask", "last", "volume", "flags", "source", "symbol"]
        df = df[keep_cols]
        # Stable sort by millisecond timestamp (preserves legitimate same-ms quote order)
        df = df.sort_values("time_msc", kind="mergesort").reset_index(drop=True)

        digest, size_bytes = _write_parquet_immutable(df, out_path)
        completed[chunk_id] = {
            "rows": int(len(df)),
            "file": str(out_path),
            "sha256": digest,
            "size_bytes": size_bytes,
            "start_utc": df["time"].iloc[0].isoformat(),
            "end_utc": df["time"].iloc[-1].isoformat(),
            "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        _save_checkpoint(ckpt_name, ckpt)
        total_rows += len(df)
        files_written += 1

    return {
        "canonical": canonical,
        "total_ticks": total_rows,
        "files_written": files_written,
        "files_skipped": files_skipped,
    }


def run_collection(mode: str = "pilot") -> dict[str, Any]:
    """Run 'pilot' (last 30 days) or 'full' (max available history) data extraction."""
    _setup_logging()
    ensure_directories()

    reg = json.loads((METADATA_DIR / "instrument_registry.json").read_text(encoding="utf-8"))
    inv_path = REPORTS_DIR / "history_inventory.csv"
    inv_map: dict[str, dict[str, str]] = {}
    if inv_path.exists():
        with inv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                inv_map[row["canonical_instrument"]] = row

    ctx = connect_mt5_readonly()
    now_utc = dt.datetime.now(dt.timezone.utc)
    summary: dict[str, Any] = {
        "mode": mode,
        "server": ctx.server,
        "started_at_utc": now_utc.isoformat(),
        "bars": [],
        "ticks": [],
    }

    try:
        for canonical, entry in reg["instruments"].items():
            mt5_symbol = entry["selected_symbol"]
            mt5.symbol_select(mt5_symbol, True)

            if mode == "pilot":
                bar_start = now_utc - dt.timedelta(days=30)
                bar_end = now_utc
                tick_start = now_utc - dt.timedelta(days=30)
                tick_end = now_utc
            elif mode == "full":
                inv = inv_map.get(canonical, {})
                bar_start = (
                    dt.datetime.fromisoformat(inv["m1_earliest_utc"])
                    if inv.get("m1_earliest_utc")
                    else now_utc - dt.timedelta(days=365)
                )
                bar_end = now_utc
                tick_start = (
                    dt.datetime.fromisoformat(inv["tick_earliest_utc"])
                    if inv.get("tick_earliest_utc")
                    else None
                )
                tick_end = now_utc
            else:
                raise ValueError(f"Unknown collection mode: {mode}")

            cpu_pct = psutil.cpu_percent(interval=0.1)
            ram_pct = psutil.virtual_memory().percent
            logger.info(
                "[%s] Starting %s (%s) | CPU=%.1f%% RAM=%.1f%%",
                mode,
                canonical,
                mt5_symbol,
                cpu_pct,
                ram_pct,
            )

            for tf in TIMEFRAMES:
                res = _collect_bars_for_symbol(canonical, mt5_symbol, tf, bar_start, bar_end, mode)
                summary["bars"].append(res)

            if tick_start is not None:
                tres = _collect_ticks_for_symbol(canonical, mt5_symbol, tick_start, tick_end, mode)
                summary["ticks"].append(tres)

            cpu_pct = psutil.cpu_percent(interval=0.1)
            ram_pct = psutil.virtual_memory().percent
            logger.info(
                "[%s] Finished %s | CPU=%.1f%% RAM=%.1f%%",
                mode,
                canonical,
                cpu_pct,
                ram_pct,
            )
    finally:
        disconnect_mt5()

    summary["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return summary
