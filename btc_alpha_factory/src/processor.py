"""Polars streaming engine: raw Binance `aggTrades` ZIP/CSV -> ZSTD Parquet Order Flow bars."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from typing import Dict, List, Optional
import zipfile

import polars as pl

from config import DEFAULT_CONFIG, FactoryConfig

AGGTRADES_COLUMNS = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)

AGGTRADES_SCHEMA = {
    "agg_trade_id": pl.Int64,
    "price": pl.Float64,
    "quantity": pl.Float64,
    "first_trade_id": pl.Int64,
    "last_trade_id": pl.Int64,
    "transact_time": pl.Int64,
    "is_buyer_maker": pl.Boolean,
}

TIMEFRAME_TO_POLARS_DURATION: Dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}


@dataclass(frozen=True)
class ProcessResult:
    period_key: str
    parquet_path: Path
    bar_count: int
    raw_deleted: bool


def _detect_csv_has_header(csv_path: Path) -> bool:
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip()
    return first_line.lower().startswith("agg_trade_id")


def _extract_period_key(zip_path: Path, symbol: str) -> str:
    prefix = f"{symbol}-aggTrades-"
    stem = zip_path.stem
    if stem.startswith(prefix):
        return stem[len(prefix) :]
    return stem


def process_aggtrades_zip_to_1m_parquet(
    zip_path: Path,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: Optional[str] = None,
    delete_raw: Optional[bool] = None,
    force: bool = False,
) -> ProcessResult:
    """Stream a single Binance `aggTrades` ZIP into 1m Order Flow Parquet bars using Polars streaming.

    Zero Pandas usage. Extracts CSV to a temporary directory, executes a lazy Polars streaming
    aggregation, writes ZSTD Parquet, and immediately removes temporary CSV (and raw ZIP if configured).
    """
    sym = symbol or cfg.symbol
    should_delete_raw = cfg.delete_raw_after_processing if delete_raw is None else bool(delete_raw)
    period_key = _extract_period_key(zip_path, sym)

    out_dir = cfg.bars_dir / sym / "1m"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / f"{sym}-1m-{period_key}.parquet"

    if out_parquet.exists() and out_parquet.stat().st_size > 0 and not force:
        bar_cnt = pl.scan_parquet(out_parquet).select(pl.len()).collect().item()
        if should_delete_raw and zip_path.exists():
            zip_path.unlink(missing_ok=True)
        return ProcessResult(
            period_key=period_key,
            parquet_path=out_parquet,
            bar_count=int(bar_cnt),
            raw_deleted=should_delete_raw and not zip_path.exists(),
        )

    with tempfile.TemporaryDirectory(prefix="btc_af_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found inside archive {zip_path}")
            extracted = Path(zf.extract(csv_names[0], path=tmp_path))

        has_header = _detect_csv_has_header(extracted)
        if has_header:
            lf = pl.scan_csv(
                extracted,
                has_header=True,
                schema_overrides=AGGTRADES_SCHEMA,
            )
        else:
            lf = pl.scan_csv(
                extracted,
                has_header=False,
                new_columns=list(AGGTRADES_COLUMNS),
                schema_overrides=AGGTRADES_SCHEMA,
            )

        whale_usd = float(cfg.whale_threshold_usd)

        # Strictly causal tick -> 1m Order Flow aggregation in Polars streaming engine
        # Binance aggTrades: is_buyer_maker == False => Buyer is Taker (Aggressive Buy)
        #                    is_buyer_maker == True  => Seller is Taker (Aggressive Sell)
        bars_lf = (
            lf.with_columns(
                [
                    pl.from_epoch(pl.col("transact_time"), time_unit="ms")
                    .dt.replace_time_zone("UTC")
                    .dt.truncate("1m")
                    .alias("timestamp"),
                    (pl.col("price") * pl.col("quantity")).alias("notional"),
                    (~pl.col("is_buyer_maker")).alias("is_agg_buy"),
                ]
            )
            .with_columns(
                [
                    pl.when(pl.col("is_agg_buy")).then(pl.col("quantity")).otherwise(0.0).alias("buy_vol"),
                    pl.when(~pl.col("is_agg_buy")).then(pl.col("quantity")).otherwise(0.0).alias("sell_vol"),
                    pl.when(pl.col("is_agg_buy")).then(pl.col("notional")).otherwise(0.0).alias("buy_qvol"),
                    pl.when(~pl.col("is_agg_buy")).then(pl.col("notional")).otherwise(0.0).alias("sell_qvol"),
                    pl.when(pl.col("is_agg_buy") & (pl.col("notional") >= whale_usd))
                    .then(pl.col("quantity"))
                    .otherwise(0.0)
                    .alias("whale_buy_vol"),
                    pl.when((~pl.col("is_agg_buy")) & (pl.col("notional") >= whale_usd))
                    .then(pl.col("quantity"))
                    .otherwise(0.0)
                    .alias("whale_sell_vol"),
                    pl.when(pl.col("notional") >= whale_usd).then(1).otherwise(0).cast(pl.UInt32).alias("is_whale"),
                ]
            )
            .group_by("timestamp")
            .agg(
                [
                    pl.col("price").first().alias("open"),
                    pl.col("price").max().alias("high"),
                    pl.col("price").min().alias("low"),
                    pl.col("price").last().alias("close"),
                    pl.col("quantity").sum().alias("volume"),
                    pl.col("notional").sum().alias("quote_volume"),
                    pl.col("buy_vol").sum().alias("buy_volume"),
                    pl.col("sell_vol").sum().alias("sell_volume"),
                    pl.col("buy_qvol").sum().alias("buy_quote_volume"),
                    pl.col("sell_qvol").sum().alias("sell_quote_volume"),
                    pl.len().cast(pl.UInt32).alias("trade_count"),
                    pl.col("is_agg_buy").sum().cast(pl.UInt32).alias("buy_trade_count"),
                    (~pl.col("is_agg_buy")).sum().cast(pl.UInt32).alias("sell_trade_count"),
                    pl.col("whale_buy_vol").sum().alias("whale_buy_volume"),
                    pl.col("whale_sell_vol").sum().alias("whale_sell_volume"),
                    pl.col("is_whale").sum().cast(pl.UInt32).alias("whale_trade_count"),
                ]
            )
            .with_columns(
                [
                    (pl.col("buy_volume") - pl.col("sell_volume")).alias("delta"),
                    (pl.col("buy_quote_volume") - pl.col("sell_quote_volume")).alias("quote_delta"),
                    (pl.col("quote_volume") / pl.col("volume").clip(lower_bound=1e-12)).alias("vwap"),
                ]
            )
            .sort("timestamp")
        )

        df_bars = bars_lf.collect(engine="streaming")
        df_bars.write_parquet(
            out_parquet,
            compression=cfg.parquet_compression,
            compression_level=cfg.parquet_compression_level,
        )
        bar_cnt = df_bars.height

    raw_deleted = False
    if should_delete_raw and zip_path.exists():
        zip_path.unlink(missing_ok=True)
        raw_deleted = True

    return ProcessResult(
        period_key=period_key,
        parquet_path=out_parquet,
        bar_count=int(bar_cnt),
        raw_deleted=raw_deleted,
    )


def resample_1m_bars(
    bars_1m: pl.LazyFrame,
    timeframe: str,
) -> pl.LazyFrame:
    """Resample canonical 1m Order Flow bars to higher timeframes (`5m`, `15m`, `30m`, `1h`, `4h`, `1d`)."""
    if timeframe == "1m":
        return bars_1m.sort("timestamp")
    dur = TIMEFRAME_TO_POLARS_DURATION.get(timeframe)
    if dur is None:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Choose from {tuple(TIMEFRAME_TO_POLARS_DURATION)}")

    return (
        bars_1m.sort("timestamp")
        .with_columns(pl.col("timestamp").dt.truncate(dur).alias("bar_ts"))
        .group_by("bar_ts")
        .agg(
            [
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.col("quote_volume").sum().alias("quote_volume"),
                pl.col("buy_volume").sum().alias("buy_volume"),
                pl.col("sell_volume").sum().alias("sell_volume"),
                pl.col("buy_quote_volume").sum().alias("buy_quote_volume"),
                pl.col("sell_quote_volume").sum().alias("sell_quote_volume"),
                pl.col("trade_count").sum().alias("trade_count"),
                pl.col("buy_trade_count").sum().alias("buy_trade_count"),
                pl.col("sell_trade_count").sum().alias("sell_trade_count"),
                pl.col("whale_buy_volume").sum().alias("whale_buy_volume"),
                pl.col("whale_sell_volume").sum().alias("whale_sell_volume"),
                pl.col("whale_trade_count").sum().alias("whale_trade_count"),
            ]
        )
        .rename({"bar_ts": "timestamp"})
        .with_columns(
            [
                (pl.col("buy_volume") - pl.col("sell_volume")).alias("delta"),
                (pl.col("buy_quote_volume") - pl.col("sell_quote_volume")).alias("quote_delta"),
                (pl.col("quote_volume") / pl.col("volume").clip(lower_bound=1e-12)).alias("vwap"),
            ]
        )
        .sort("timestamp")
    )


def build_consolidated_timeframe_parquet(
    timeframe: str,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: Optional[str] = None,
) -> Path:
    """Combine all 1m period Parquets, resample to `timeframe`, and write a single ZSTD Parquet."""
    sym = symbol or cfg.symbol
    src_glob = str(cfg.bars_dir / sym / "1m" / f"{sym}-1m-*.parquet")
    out_dir = cfg.bars_dir / sym / timeframe
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{sym}-{timeframe}-all.parquet"

    lf = pl.scan_parquet(src_glob)
    # Deduplicate overlapping daily/monthly boundaries deterministically by timestamp
    lf = lf.unique(subset=["timestamp"], keep="last").sort("timestamp")
    if timeframe != "1m":
        lf = resample_1m_bars(lf, timeframe)

    df = lf.collect(engine="streaming")
    df.write_parquet(
        out_file,
        compression=cfg.parquet_compression,
        compression_level=cfg.parquet_compression_level,
    )
    return out_file
