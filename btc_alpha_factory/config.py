"""Centralized configuration for `btc_alpha_factory` (Phase 1: Order Flow Data Factory)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


BASE_DIR: Path = Path(__file__).resolve().parent


@dataclass(frozen=True)
class FactoryConfig:
    """Immutable settings for Binance UM Futures aggTrades ingestion & Order Flow bar generation."""

    # Target Market
    symbol: str = "BTCUSDT"
    market_type: str = "futures/um"
    base_url: str = "https://data.binance.vision/data/futures/um"

    # Storage Layout
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    raw_dir: Path = BASE_DIR / "data" / "raw"
    bars_dir: Path = BASE_DIR / "data" / "bars"
    features_dir: Path = BASE_DIR / "data" / "features"
    manifest_path: Path = BASE_DIR / "data" / "manifest.json"

    # Timeframes & Processing
    base_timeframe: str = "1m"
    supported_timeframes: Tuple[str, ...] = ("1m", "5m", "15m", "30m", "1h", "4h", "1d")
    parquet_compression: str = "zstd"
    parquet_compression_level: int = 3
    delete_raw_after_processing: bool = False

    # Institutional Order Flow Parameters
    whale_threshold_usd: float = 100_000.0
    cvd_rolling_windows: Tuple[int, ...] = (15, 60, 240, 1440)  # in base bars (1m)
    imbalance_ratio_threshold: float = 3.0

    # Downloader Networking & Concurrency
    max_concurrent_downloads: int = 6
    download_timeout_sec: float = 120.0
    max_retries: int = 4
    verify_checksum: bool = True

    # GPU / Tensor Settings
    default_tensor_dtype: str = "float32"
    prefer_cuda: bool = True
    contiguous_start_utc: str = "2025-12-01"
    gap_reset_multiplier: int = 5
    vram_memory_fraction: float = 0.55

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.raw_dir, self.bars_dir, self.features_dir):
            path.mkdir(parents=True, exist_ok=True)
            for tf in self.supported_timeframes:
                if path in (self.bars_dir, self.features_dir):
                    (path / self.symbol / tf).mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = FactoryConfig()
