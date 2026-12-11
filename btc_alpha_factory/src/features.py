"""Vectorized institutional Order Flow & Microstructure feature engineering (Polars)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import polars as pl

from config import DEFAULT_CONFIG, FactoryConfig


FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "log_vol",
    "ofi_ratio",
    "imbalance_flag",
    "cvd",
    "cvd_15",
    "cvd_60",
    "cvd_240",
    "cvd_zscore_60",
    "cvd_zscore_240",
    "whale_delta",
    "whale_ratio",
    "absorption_score",
    "vwap_dev_bps",
    "avg_trade_size",
    "vpin_proxy_60",
    "rv_15",
    "rv_60",
)


def compute_order_flow_features(
    lf: pl.LazyFrame,
    cfg: FactoryConfig = DEFAULT_CONFIG,
) -> pl.LazyFrame:
    """Compute strictly causal institutional Order Flow & Microstructure features in Polars.

    All rolling windows are trailing (`<= t`), ensuring zero look-ahead leakage.
    """
    eps = 1e-12
    imb_thresh = float(cfg.imbalance_ratio_threshold)

    base = lf.sort("timestamp").with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).clip(lower_bound=eps)).log().fill_null(0.0).alias("ret_1"),
            (pl.col("volume").clip(lower_bound=eps)).log().alias("log_vol"),
            (pl.col("delta") / (pl.col("volume") + eps)).alias("ofi_ratio"),
            pl.when((pl.col("buy_volume") / (pl.col("sell_volume") + eps)) >= imb_thresh)
            .then(1.0)
            .when((pl.col("sell_volume") / (pl.col("buy_volume") + eps)) >= imb_thresh)
            .then(-1.0)
            .otherwise(0.0)
            .alias("imbalance_flag"),
            pl.col("delta").cum_sum().alias("cvd"),
            pl.col("delta").rolling_sum(window_size=15, min_samples=1).alias("cvd_15"),
            pl.col("delta").rolling_sum(window_size=60, min_samples=1).alias("cvd_60"),
            pl.col("delta").rolling_sum(window_size=240, min_samples=1).alias("cvd_240"),
            ((pl.col("whale_buy_volume") - pl.col("whale_sell_volume")) / (pl.col("volume") + eps)).alias("whale_delta"),
            ((pl.col("whale_buy_volume") + pl.col("whale_sell_volume")) / (pl.col("volume") + eps)).alias("whale_ratio"),
            (((pl.col("close") - pl.col("vwap")) / (pl.col("vwap") + eps)) * 10_000.0).alias("vwap_dev_bps"),
            (pl.col("volume") / pl.col("trade_count").cast(pl.Float64).clip(lower_bound=1.0)).alias("avg_trade_size"),
            (
                pl.col("delta").abs().rolling_sum(window_size=60, min_samples=1)
                / (pl.col("volume").rolling_sum(window_size=60, min_samples=1) + eps)
            ).alias("vpin_proxy_60"),
            pl.col("volume").rolling_mean(window_size=60, min_samples=1).alias("_vol_ma_60"),
        ]
    )

    enriched = base.with_columns(
        [
            (
                (pl.col("cvd_60") - pl.col("cvd_60").rolling_mean(window_size=60, min_samples=5))
                / (pl.col("cvd_60").rolling_std(window_size=60, min_samples=5) + eps)
            )
            .fill_null(0.0)
            .alias("cvd_zscore_60"),
            (
                (pl.col("cvd_240") - pl.col("cvd_240").rolling_mean(window_size=240, min_samples=10))
                / (pl.col("cvd_240").rolling_std(window_size=240, min_samples=10) + eps)
            )
            .fill_null(0.0)
            .alias("cvd_zscore_240"),
            # Absorption: high relative volume & strong directional aggression with tiny price displacement
            (
                (pl.col("delta").abs() / (pl.col("volume") + eps))
                * (pl.col("volume") / (pl.col("_vol_ma_60") + eps))
                / (((pl.col("close") - pl.col("open")).abs() / (pl.col("close") + eps)) + 1e-4)
            )
            .clip(upper_bound=100.0)
            .alias("absorption_score"),
            (pl.col("ret_1").rolling_std(window_size=15, min_samples=5).fill_null(0.0) * (15.0**0.5)).alias("rv_15"),
            (pl.col("ret_1").rolling_std(window_size=60, min_samples=10).fill_null(0.0) * (60.0**0.5)).alias("rv_60"),
        ]
    ).drop("_vol_ma_60")

    return enriched


def build_feature_parquet(
    timeframe: str = "1m",
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: Optional[str] = None,
) -> Path:
    """Read consolidated bars Parquet for `timeframe`, compute Order Flow features, and write ZSTD Parquet."""
    sym = symbol or cfg.symbol
    bars_path = cfg.bars_dir / sym / timeframe / f"{sym}-{timeframe}-all.parquet"
    if not bars_path.exists():
        raise FileNotFoundError(f"Consolidated bars not found at {bars_path}. Run processor first.")

    out_dir = cfg.features_dir / sym / timeframe
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym}-{timeframe}-features.parquet"

    lf = pl.scan_parquet(bars_path)
    feat_df = compute_order_flow_features(lf, cfg=cfg).collect(engine="streaming")
    feat_df.write_parquet(
        out_path,
        compression=cfg.parquet_compression,
        compression_level=cfg.parquet_compression_level,
    )
    return out_path
