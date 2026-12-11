"""Phase 11: Source Registry & Data Manifest Generator."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .collector import sha256_file
from .config import (
    CANONICAL_BARS_DIR,
    CLEANED_BARS_DIR,
    CLEANED_TICKS_DIR,
    CLEANING_VERSION,
    METADATA_DIR,
    RAW_BARS_DIR,
    RAW_SOURCE_ID,
    RAW_TICKS_DIR,
    ensure_directories,
)


def _parquet_entry(
    path: Path,
    layer: str,
    symbol: str,
    timeframe: str,
    server: str,
    quality_status: str,
    tick_coverage: str,
) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    num_rows = pf.metadata.num_rows
    size_bytes = path.stat().st_size
    digest = sha256_file(path)

    # Read only first and last timestamp without loading full file
    start_utc = ""
    end_utc = ""
    if num_rows > 0 and "time" in pf.schema.names:
        first_rg = pf.read_row_group(0, columns=["time"]).to_pandas()
        last_rg = pf.read_row_group(pf.num_row_groups - 1, columns=["time"]).to_pandas()
        start_utc = str(first_rg["time"].iloc[0])
        end_utc = str(last_rg["time"].iloc[-1])

    return {
        "layer": layer,
        "file": str(path.relative_to(METADATA_DIR.parent.parent)),
        "symbol": symbol,
        "source": RAW_SOURCE_ID,
        "server": server,
        "timeframe": timeframe,
        "start_date_utc": start_utc,
        "end_date_utc": end_utc,
        "row_count": num_rows,
        "file_size_bytes": size_bytes,
        "sha256": digest,
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "timezone": "UTC",
        "data_quality_status": quality_status,
        "tick_coverage": tick_coverage,
        "cleaning_version": CLEANING_VERSION,
    }


def build_manifests(quality_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate source_registry.json and data_manifest.json."""
    ensure_directories()
    reg = json.loads((METADATA_DIR / "instrument_registry.json").read_text(encoding="utf-8"))
    server = reg.get("server", "unknown")

    q_map: dict[tuple[str, str], str] = {}
    tick_cov_map: dict[str, str] = {}
    for q in quality_results:
        q_map[(q["canonical_instrument"], q["data_type"])] = q["status"]
        if q["data_type"] == "TICKS":
            tick_cov_map[q["canonical_instrument"]] = (
                f"{q['start_utc'][:10]}..{q['end_utc'][:10]}" if q.get("clean_rows", 0) > 0 else "BAR_ONLY"
            )

    source_registry = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sources": [
            {
                "source_id": RAW_SOURCE_ID,
                "provider": "Exness",
                "platform": "MetaTrader 5",
                "server": server,
                "account_trade_mode": reg.get("account_trade_mode", "DEMO"),
                "timezone": "UTC",
                "immutable_raw": True,
                "external_merged": False,
            }
        ],
    }
    (METADATA_DIR / "source_registry.json").write_text(
        json.dumps(source_registry, indent=2), encoding="utf-8"
    )

    entries: list[dict[str, Any]] = []

    # Canonical bars
    for p in sorted(CANONICAL_BARS_DIR.rglob("*.parquet")):
        tf = p.parent.name
        canonical = p.name.split("_")[0]
        entries.append(
            _parquet_entry(
                p,
                "processed/canonical_bars",
                canonical,
                tf,
                server,
                q_map.get((canonical, "M1_BARS"), "UNKNOWN"),
                tick_cov_map.get(canonical, "BAR_ONLY"),
            )
        )

    # Cleaned M1 bars
    for p in sorted(CLEANED_BARS_DIR.glob("*.parquet")):
        canonical = p.name.split("_")[0]
        entries.append(
            _parquet_entry(
                p,
                "interim/cleaned_bars",
                canonical,
                "M1",
                server,
                q_map.get((canonical, "M1_BARS"), "UNKNOWN"),
                tick_cov_map.get(canonical, "BAR_ONLY"),
            )
        )

    # Raw bars (summary per file)
    for p in sorted(RAW_BARS_DIR.rglob("*.parquet")):
        tf = p.parent.name
        canonical = p.name.split("_")[0]
        entries.append(
            _parquet_entry(
                p,
                "raw/bars",
                canonical,
                tf,
                server,
                "RAW_IMMUTABLE",
                tick_cov_map.get(canonical, "BAR_ONLY"),
            )
        )

    # Raw & cleaned ticks
    for p in sorted(RAW_TICKS_DIR.rglob("*.parquet")):
        canonical = p.parent.name
        entries.append(
            _parquet_entry(
                p,
                "raw/ticks",
                canonical,
                "TICK",
                server,
                "RAW_IMMUTABLE",
                tick_cov_map.get(canonical, "BAR_ONLY"),
            )
        )
    for p in sorted(CLEANED_TICKS_DIR.rglob("*.parquet")):
        canonical = p.parent.name
        entries.append(
            _parquet_entry(
                p,
                "interim/cleaned_ticks",
                canonical,
                "TICK",
                server,
                q_map.get((canonical, "TICKS"), "UNKNOWN"),
                tick_cov_map.get(canonical, "BAR_ONLY"),
            )
        )

    manifest = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_files": len(entries),
        "cleaning_version": CLEANING_VERSION,
        "files": entries,
    }
    (METADATA_DIR / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
