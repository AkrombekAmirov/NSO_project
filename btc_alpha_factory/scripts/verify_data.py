"""Data integrity, gap detection, speed benchmark & GPU readiness check (`scripts/verify_data.py`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict

import polars as pl
from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DEFAULT_CONFIG
from src.dataloader import iter_sliding_windows_gpu, load_orderflow_df, to_gpu_tensors
from src.features import FEATURE_COLUMNS

console = Console()

TF_STEP_SECONDS: Dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def verify_dataset(timeframe: str = "1m", symbol: str = DEFAULT_CONFIG.symbol, with_features: bool = True) -> int:
    console.rule(f"[bold cyan]Verifying {symbol} ({timeframe}) Order Flow Dataset[/bold cyan]")

    t0 = time.perf_counter()
    df = load_orderflow_df(timeframe=timeframe, with_features=with_features, symbol=symbol)
    load_ms = (time.perf_counter() - t0) * 1000.0

    if df.is_empty():
        console.print("[bold red]FAIL:[/bold red] Dataset is empty!")
        return 1

    # 1. Timestamp monotonicity & duplicates
    ts_diff = df.select(pl.col("timestamp").diff().dt.total_seconds().alias("dt_sec"))["dt_sec"].drop_nulls()
    expected_step = TF_STEP_SECONDS.get(timeframe, 60)
    non_monotonic = int((ts_diff <= 0).sum())
    gap_count = int((ts_diff > expected_step).sum())

    # 2. OHLC invariants
    ohlc_bad = df.filter(
        (pl.col("open") <= 0)
        | (pl.col("high") < pl.col("open"))
        | (pl.col("high") < pl.col("close"))
        | (pl.col("low") > pl.col("open"))
        | (pl.col("low") > pl.col("close"))
        | (pl.col("high") < pl.col("low"))
    ).height

    # 3. NaN / Null check across numeric columns
    num_cols = [c for c in df.columns if df[c].dtype in (pl.Float32, pl.Float64, pl.Int64, pl.UInt32)]
    null_count = sum(int(df[c].null_count()) for c in num_cols)
    nan_count = sum(
        int(df[c].is_nan().sum()) for c in num_cols if df[c].dtype in (pl.Float32, pl.Float64)
    )

    # 4. GPU Tensor transfer & sliding window benchmark
    t_gpu0 = time.perf_counter()
    tensors = to_gpu_tensors(df, device="auto", prefer_cuda=DEFAULT_CONFIG.prefer_cuda)
    gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0
    feat_t = tensors.get("features")
    win_batches = 0
    if feat_t is not None and feat_t.shape[0] > 60:
        for _w, _idx in iter_sliding_windows_gpu(feat_t, window_size=60, batch_size=2048):
            win_batches += 1

    # Summary Table
    tbl = Table(title=f"Integrity & Performance Audit — {symbol} {timeframe}")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", style="green")

    tbl.add_row("Rows (Bars)", f"{df.height:,}")
    tbl.add_row("Start UTC", str(df["timestamp"].min()))
    tbl.add_row("End UTC", str(df["timestamp"].max()))
    tbl.add_row("Parquet Load Time", f"{load_ms:.2f} ms")
    tbl.add_row("Non-Monotonic / Dup Timestamps", str(non_monotonic))
    tbl.add_row(f"Gaps (> {expected_step}s)", str(gap_count))
    tbl.add_row("OHLC Violations", str(ohlc_bad))
    tbl.add_row("Nulls / NaNs", f"{null_count} / {nan_count}")
    tbl.add_row("Total Volume (BTC)", f"{df['volume'].sum():,.2f}")
    tbl.add_row("Net Delta (BTC)", f"{df['delta'].sum():+,.2f}")
    tbl.add_row("Whale Trades", f"{int(df['whale_trade_count'].sum()):,}")
    if feat_t is not None:
        tbl.add_row("GPU Tensor Shape & Device", f"{tuple(feat_t.shape)} @ {feat_t.device} ({feat_t.dtype})")
        tbl.add_row("GPU Transfer + Window Batches", f"{gpu_ms:.2f} ms ({win_batches} batches)")

    console.print(tbl)

    if non_monotonic > 0 or ohlc_bad > 0 or null_count > 0 or nan_count > 0:
        console.print("[bold red]AUDIT STATUS: FAILED[/bold red]")
        return 1

    console.print("[bold green]AUDIT STATUS: PASSED[/bold green]")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify btc_alpha_factory Parquet & GPU pipeline")
    parser.add_argument("--timeframe", default="1m")
    parser.add_argument("--symbol", default=DEFAULT_CONFIG.symbol)
    parser.add_argument("--no-features", action="store_true")
    args = parser.parse_args()
    return verify_dataset(timeframe=args.timeframe, symbol=args.symbol, with_features=not args.no_features)


if __name__ == "__main__":
    raise SystemExit(main())
