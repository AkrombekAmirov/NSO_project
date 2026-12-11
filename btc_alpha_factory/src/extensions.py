"""Phase 2.5 Free Derivatives Positioning Data Pipeline (`src/extensions.py`).

Resumable, zero-API-key Polars downloader & strictly causal `join_asof(strategy="backward")`
merger for `BTCUSDT` Perpetual Futures (`2025-12-01` -> `2026-12-09`):
  1. Binance Vision Daily Metrics (Open Interest, Top Trader L/S, Taker L/S Volume Ratio).
  2. Binance Vision Monthly Funding Rate + Binance Public REST `/fapi/v1/fundingRate` tail.
  3. Binance Vision Spot `BTCUSDT` Klines (`15m`, `1h`, `4h`) for exact `perp_spot_basis_bps`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import zipfile

import numpy as np
import polars as pl

from config import DEFAULT_CONFIG, FactoryConfig

DERIVATIVES_FEATURE_COLUMNS: Tuple[str, ...] = (
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
    "funding_rate",
    "perp_spot_basis_bps",
    "oi_delta_pct",
    "oi_zscore_60",
    "funding_zscore_90",
    "basis_zscore_60",
    "crowding_index",
)


def _http_get_bytes(url: str, timeout: float = 25.0, retries: int = 3) -> Optional[bytes]:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; BTCAlphaFactory/2.5)"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
        except Exception:
            if attempt == retries - 1:
                return None
    return None


def _date_range(start: dt.date, end: dt.date) -> List[dt.date]:
    days: List[dt.date] = []
    cur = start
    while cur <= end:
        days.append(cur)
        cur += dt.timedelta(days=1)
    return days


def _month_range(start: dt.date, end: dt.date) -> List[Tuple[int, int]]:
    months: List[Tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _download_one_zip(url: str, dest: Path) -> Tuple[str, bool]:
    if dest.exists() and dest.stat().st_size > 100:
        return dest.name, True
    raw = _http_get_bytes(url)
    if raw is None:
        return dest.name, False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.tmp")
    tmp.write_bytes(raw)
    tmp.replace(dest)
    return dest.name, True


def download_and_build_metrics(
    start_date: dt.date,
    end_date: dt.date,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: str = "BTCUSDT",
    max_workers: int = 12,
) -> Path:
    """Download daily Binance UM metrics ZIPs and build consolidated `BTCUSDT-metrics.parquet`."""
    raw_dir = cfg.raw_dir / "derivatives" / "metrics" / symbol
    out_path = cfg.data_dir / "derivatives" / f"{symbol}-metrics.parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, Path]] = []
    for d in _date_range(start_date, end_date):
        ds = d.strftime("%Y-%m-%d")
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{ds}.zip"
        tasks.append((url, raw_dir / f"{symbol}-metrics-{ds}.zip"))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_one_zip, u, p) for u, p in tasks]
        for f in as_completed(futs):
            f.result()

    frames: List[pl.DataFrame] = []
    for _, zp in tasks:
        if not zp.exists():
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                csv_name = zf.namelist()[0]
                csv_bytes = zf.read(csv_name)
            df = pl.read_csv(
                io.BytesIO(csv_bytes),
                columns=[
                    "create_time",
                    "sum_open_interest",
                    "sum_open_interest_value",
                    "count_toptrader_long_short_ratio",
                    "sum_taker_long_short_vol_ratio",
                ],
                ignore_errors=True,
            )
            if df.height > 0:
                frames.append(df)
        except Exception:
            continue

    if not frames:
        empty = pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("ms", "UTC"),
                "sum_open_interest": pl.Float64,
                "sum_open_interest_value": pl.Float64,
                "count_toptrader_long_short_ratio": pl.Float64,
                "sum_taker_long_short_vol_ratio": pl.Float64,
            }
        )
        empty.write_parquet(out_path, compression=cfg.parquet_compression)
        return out_path

    combined = (
        pl.concat(frames, how="vertical_relaxed")
        .with_columns(
            pl.col("create_time")
            .str.strptime(pl.Datetime("ms"), format="%Y-%m-%d %H:%M:%S", strict=False)
            .dt.replace_time_zone("UTC")
            .alias("timestamp"),
            pl.col("sum_open_interest").cast(pl.Float64),
            pl.col("sum_open_interest_value").cast(pl.Float64),
            pl.col("count_toptrader_long_short_ratio").cast(pl.Float64),
            pl.col("sum_taker_long_short_vol_ratio").cast(pl.Float64),
        )
        .drop("create_time")
        .drop_nulls(subset=["timestamp"])
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )
    combined.write_parquet(out_path, compression=cfg.parquet_compression)
    return out_path


def download_and_build_funding(
    start_date: dt.date,
    end_date: dt.date,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: str = "BTCUSDT",
) -> Path:
    """Download monthly fundingRate ZIPs + REST tail for the latest partial month."""
    raw_dir = cfg.raw_dir / "derivatives" / "funding" / symbol
    out_path = cfg.data_dir / "derivatives" / f"{symbol}-funding.parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: List[pl.DataFrame] = []
    missing_months: List[Tuple[int, int]] = []
    for y, m in _month_range(start_date, end_date):
        ym = f"{y:04d}-{m:02d}"
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        zp = raw_dir / f"{symbol}-fundingRate-{ym}.zip"
        _, ok = _download_one_zip(url, zp)
        if not ok or not zp.exists():
            missing_months.append((y, m))
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                csv_bytes = zf.read(zf.namelist()[0])
            df = pl.read_csv(io.BytesIO(csv_bytes), ignore_errors=True)
            if "calc_time" in df.columns and "last_funding_rate" in df.columns:
                frames.append(
                    df.select(
                        pl.from_epoch(pl.col("calc_time").cast(pl.Int64), time_unit="ms")
                        .dt.replace_time_zone("UTC")
                        .alias("timestamp"),
                        pl.col("last_funding_rate").cast(pl.Float64).alias("funding_rate"),
                    )
                )
        except Exception:
            missing_months.append((y, m))

    # REST API fallback for latest partial month(s) not yet archived monthly
    for y, m in missing_months:
        m_start = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
        next_m = dt.datetime(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1, tzinfo=dt.timezone.utc)
        s_ms = int(m_start.timestamp() * 1000)
        e_ms = int(min(next_m, dt.datetime.combine(end_date + dt.timedelta(days=1), dt.time.min, tzinfo=dt.timezone.utc)).timestamp() * 1000)
        url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&startTime={s_ms}&endTime={e_ms}&limit=1000"
        raw = _http_get_bytes(url)
        if raw:
            try:
                rows = json.loads(raw.decode("utf-8"))
                if isinstance(rows, list) and rows:
                    frames.append(
                        pl.DataFrame(
                            {
                                "timestamp": [dt.datetime.fromtimestamp(int(r["fundingTime"]) / 1000.0, tz=dt.timezone.utc) for r in rows],
                                "funding_rate": [float(r["fundingRate"]) for r in rows],
                            }
                        ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
                    )
            except Exception:
                pass

    if not frames:
        empty = pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64})
        empty.write_parquet(out_path, compression=cfg.parquet_compression)
        return out_path

    combined = (
        pl.concat(frames, how="vertical_relaxed")
        .drop_nulls(subset=["timestamp"])
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )
    combined.write_parquet(out_path, compression=cfg.parquet_compression)
    return out_path


def _parse_spot_kline_zip(zp: Path) -> Optional[pl.DataFrame]:
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            csv_bytes = zf.read(zf.namelist()[0])
        df = pl.read_csv(
            io.BytesIO(csv_bytes),
            has_header=False,
            new_columns=[
                "open_time",
                "spot_open",
                "spot_high",
                "spot_low",
                "spot_close",
                "spot_vol",
                "close_time",
                "qvol",
                "n_tr",
                "tb_vol",
                "tb_qvol",
                "ignore",
            ],
            ignore_errors=True,
        )
        if df.height == 0:
            return None
        ot = df["open_time"].cast(pl.Int64)
        # Handle Binance Spot 2025+ microsecond timestamps (>= 1e14) vs millisecond timestamps
        ot_ms = pl.when(pl.col("open_time").cast(pl.Int64) >= 100_000_000_000_000).then(
            pl.col("open_time").cast(pl.Int64) // 1000
        ).otherwise(pl.col("open_time").cast(pl.Int64))
        return df.select(
            pl.from_epoch(ot_ms, time_unit="ms").dt.replace_time_zone("UTC").alias("timestamp"),
            pl.col("spot_close").cast(pl.Float64),
        )
    except Exception:
        return None


def download_and_build_spot_klines(
    timeframe: str,
    start_date: dt.date,
    end_date: dt.date,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: str = "BTCUSDT",
    max_workers: int = 8,
) -> Path:
    """Download Spot BTCUSDT klines (monthly archives + daily tail for current month)."""
    raw_dir = cfg.raw_dir / "derivatives" / "spot_klines" / symbol / timeframe
    out_path = cfg.data_dir / "derivatives" / f"{symbol}-spot-{timeframe}.parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: List[pl.DataFrame] = []
    missing_months: List[Tuple[int, int]] = []
    for y, m in _month_range(start_date, end_date):
        ym = f"{y:04d}-{m:02d}"
        url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{timeframe}/{symbol}-{timeframe}-{ym}.zip"
        zp = raw_dir / f"{symbol}-{timeframe}-{ym}.zip"
        _, ok = _download_one_zip(url, zp)
        if ok and zp.exists():
            parsed = _parse_spot_kline_zip(zp)
            if parsed is not None:
                frames.append(parsed)
                continue
        missing_months.append((y, m))

    # Daily fallback for missing/current partial month
    daily_tasks: List[Tuple[str, Path]] = []
    for y, m in missing_months:
        d0 = max(start_date, dt.date(y, m, 1))
        next_m = dt.date(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1) - dt.timedelta(days=1)
        d1 = min(end_date, next_m)
        for d in _date_range(d0, d1):
            ds = d.strftime("%Y-%m-%d")
            url = f"https://data.binance.vision/data/spot/daily/klines/{symbol}/{timeframe}/{symbol}-{timeframe}-{ds}.zip"
            daily_tasks.append((url, raw_dir / f"{symbol}-{timeframe}-{ds}.zip"))

    if daily_tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_download_one_zip, u, p) for u, p in daily_tasks]
            for f in as_completed(futs):
                f.result()
        for _, zp in daily_tasks:
            if zp.exists():
                parsed = _parse_spot_kline_zip(zp)
                if parsed is not None:
                    frames.append(parsed)

    if not frames:
        empty = pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC"), "spot_close": pl.Float64})
        empty.write_parquet(out_path, compression=cfg.parquet_compression)
        return out_path

    combined = (
        pl.concat(frames, how="vertical_relaxed")
        .drop_nulls(subset=["timestamp"])
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )
    combined.write_parquet(out_path, compression=cfg.parquet_compression)
    return out_path


def _causal_robust_zscore_expr(col_name: str, window: int, alias: str) -> pl.Expr:
    """Strictly causal rolling robust z-score using Polars backward rolling window."""
    med = pl.col(col_name).rolling_median(window_size=window, min_samples=max(5, window // 4))
    mad = (pl.col(col_name) - med).abs().rolling_median(window_size=window, min_samples=max(5, window // 4))
    std_fb = pl.col(col_name).rolling_std(window_size=window, min_samples=max(5, window // 4))
    scale = pl.when(mad > 1e-8).then(1.4826 * mad).otherwise(pl.when(std_fb > 1e-8).then(std_fb).otherwise(1.0))
    return ((pl.col(col_name) - med) / scale).clip(-5.0, 5.0).fill_nan(0.0).fill_null(0.0).alias(alias)


def merge_derivatives_causal(
    base_df: pl.DataFrame,
    metrics_df: pl.DataFrame,
    funding_df: pl.DataFrame,
    spot_df: pl.DataFrame,
) -> pl.DataFrame:
    """Strictly causal `join_asof(strategy='backward')` merger + positioning features.

    Zero lookahead guarantee: every bar `t` joins ONLY derivatives/spot records with `ts <= t`.
    """
    df = base_df.sort("timestamp").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    if metrics_df.height > 0:
        m_df = metrics_df.sort("timestamp").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
        df = df.join_asof(m_df, on="timestamp", strategy="backward")
    else:
        df = df.with_columns(
            pl.lit(0.0).alias("sum_open_interest"),
            pl.lit(0.0).alias("sum_open_interest_value"),
            pl.lit(1.0).alias("count_toptrader_long_short_ratio"),
            pl.lit(1.0).alias("sum_taker_long_short_vol_ratio"),
        )

    if funding_df.height > 0:
        f_df = funding_df.sort("timestamp").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
        df = df.join_asof(f_df, on="timestamp", strategy="backward")
    else:
        df = df.with_columns(pl.lit(0.0).alias("funding_rate"))

    if spot_df.height > 0:
        s_df = spot_df.sort("timestamp").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
        df = df.join_asof(s_df, on="timestamp", strategy="backward")
    else:
        df = df.with_columns(pl.col("close").alias("spot_close"))

    df = df.with_columns(
        pl.col("sum_open_interest").fill_null(0.0),
        pl.col("sum_open_interest_value").fill_null(0.0),
        pl.col("count_toptrader_long_short_ratio").fill_null(1.0),
        pl.col("sum_taker_long_short_vol_ratio").fill_null(1.0),
        pl.col("funding_rate").fill_null(0.0),
        pl.col("spot_close").fill_null(pl.col("close")),
    )

    # Exact Perp-Spot Basis in bps and trailing OI delta %
    df = df.with_columns(
        pl.when(pl.col("spot_close") > 1e-6)
        .then(1e4 * (pl.col("close") - pl.col("spot_close")) / pl.col("spot_close"))
        .otherwise(0.0)
        .alias("perp_spot_basis_bps"),
        pl.when(pl.col("sum_open_interest").shift(1) > 1e-6)
        .then((pl.col("sum_open_interest") - pl.col("sum_open_interest").shift(1)) / pl.col("sum_open_interest").shift(1))
        .otherwise(0.0)
        .fill_nan(0.0)
        .fill_null(0.0)
        .alias("oi_delta_pct"),
    )

    df = df.with_columns(
        _causal_robust_zscore_expr("oi_delta_pct", window=60, alias="oi_zscore_60"),
        _causal_robust_zscore_expr("funding_rate", window=90, alias="funding_zscore_90"),
        _causal_robust_zscore_expr("perp_spot_basis_bps", window=60, alias="basis_zscore_60"),
    )

    df = df.with_columns(
        (pl.col("funding_zscore_90") * pl.col("oi_zscore_60")).clip(-15.0, 15.0).alias("crowding_index")
    )
    return df.drop("spot_close")


def build_all_derivatives_datasets(
    timeframes: Sequence[str] = ("15m", "1h", "4h"),
    start_date: dt.date = dt.date(2025, 11, 1),
    end_date: dt.date = dt.date(2026, 12, 9),
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: str = "BTCUSDT",
) -> Dict[str, Path]:
    """Download Metrics, Funding, and Spot Klines and write causal extended feature Parquets."""
    metrics_p = download_and_build_metrics(start_date, end_date, cfg=cfg, symbol=symbol)
    funding_p = download_and_build_funding(start_date, end_date, cfg=cfg, symbol=symbol)
    metrics_df = pl.read_parquet(metrics_p)
    funding_df = pl.read_parquet(funding_p)

    outputs: Dict[str, Path] = {}
    for tf in timeframes:
        spot_p = download_and_build_spot_klines(tf, start_date, end_date, cfg=cfg, symbol=symbol)
        spot_df = pl.read_parquet(spot_p)
        base_p = cfg.features_dir / symbol / tf / f"{symbol}-{tf}-features.parquet"
        if not base_p.exists():
            raise FileNotFoundError(f"Base feature parquet missing: {base_p}")
        base_df = pl.read_parquet(base_p)
        ext_df = merge_derivatives_causal(base_df, metrics_df, funding_df, spot_df)
        out_p = cfg.features_dir / symbol / tf / f"{symbol}-{tf}-features_ext.parquet"
        ext_df.write_parquet(out_p, compression=cfg.parquet_compression)
        outputs[tf] = out_p
    return outputs
