"""Configuration and directory layout for the Institutional Market Data Factory."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_SOURCE_ID = "exness_mt5_demo"
RAW_DIR = DATA_DIR / "raw" / RAW_SOURCE_ID
RAW_BARS_DIR = RAW_DIR / "bars"
RAW_TICKS_DIR = RAW_DIR / "ticks"

INTERIM_DIR = DATA_DIR / "interim"
CLEANED_BARS_DIR = INTERIM_DIR / "cleaned_bars"
CLEANED_TICKS_DIR = INTERIM_DIR / "cleaned_ticks"
QUARANTINE_DIR = INTERIM_DIR / "quarantine"

PROCESSED_DIR = DATA_DIR / "processed"
CANONICAL_BARS_DIR = PROCESSED_DIR / "canonical_bars"
DERIVED_FEATURES_DIR = PROCESSED_DIR / "derived_features"

METADATA_DIR = DATA_DIR / "metadata"
EXTERNAL_DIR = DATA_DIR / "external" / "exness_tick_history"

REPORTS_DIR = PROJECT_ROOT / "reports" / "data_audit"
LOGS_DIR = PROJECT_ROOT / "logs"
CHECKPOINT_DIR = METADATA_DIR / "checkpoints"

TARGET_CANONICAL_INSTRUMENTS = [
    "XAUUSD",
    "SPX500",
    "NAS100",
    "USOIL",
    "EURUSD",
    "GBPUSD",
]

# Common Exness aliases / prefixes to assist symbol discovery without guessing blindly
SYMBOL_SEARCH_PATTERNS: dict[str, list[str]] = {
    "XAUUSD": ["XAUUSD", "GOLD"],
    "SPX500": ["US500", "SPX500", "SP500"],
    "NAS100": ["USTEC", "NAS100", "NDX100", "US100"],
    "USOIL": ["USOIL", "WTI", "XTIUSD"],
    "EURUSD": ["EURUSD"],
    "GBPUSD": ["GBPUSD"],
}

TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]

TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

CLEANING_VERSION = "1.0.0"

# Resumable download chunking
BAR_CHUNK_MONTHS = 1
TICK_CHUNK_DAYS = 7


def ensure_directories() -> None:
    """Create all required project directories."""
    dirs = [
        RAW_BARS_DIR,
        RAW_TICKS_DIR,
        CLEANED_BARS_DIR,
        CLEANED_TICKS_DIR,
        QUARANTINE_DIR,
        CANONICAL_BARS_DIR,
        DERIVED_FEATURES_DIR,
        METADATA_DIR,
        EXTERNAL_DIR,
        REPORTS_DIR,
        LOGS_DIR,
        CHECKPOINT_DIR,
    ]
    for tf in TIMEFRAMES:
        dirs.append(RAW_BARS_DIR / tf)
        dirs.append(CANONICAL_BARS_DIR / tf)
    for sym in TARGET_CANONICAL_INSTRUMENTS:
        dirs.append(RAW_TICKS_DIR / sym)
        dirs.append(CLEANED_TICKS_DIR / sym)

    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
