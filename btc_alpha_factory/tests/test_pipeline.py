"""Unit & integration tests for `btc_alpha_factory` Phase 1 pipeline."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys
import zipfile

import polars as pl
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import FactoryConfig
from src.dataloader import iter_sliding_windows_gpu, load_orderflow_df, to_gpu_tensors
from src.downloader import build_download_targets
from src.features import FEATURE_COLUMNS, build_feature_parquet, compute_order_flow_features
from src.processor import build_consolidated_timeframe_parquet, process_aggtrades_zip_to_1m_parquet


def _make_test_cfg(tmp_path: Path) -> FactoryConfig:
    cfg = FactoryConfig(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        bars_dir=tmp_path / "data" / "bars",
        features_dir=tmp_path / "data" / "features",
        manifest_path=tmp_path / "data" / "manifest.json",
        whale_threshold_usd=100_000.0,
        delete_raw_after_processing=True,
    )
    cfg.ensure_dirs()
    return cfg


def _write_aggtrades_zip(zip_path: Path, with_header: bool, base_ts_ms: int) -> None:
    rows = [
        f"1,90000.0,0.5,1,1,{base_ts_ms},false",          # buy 0.5 ($45k)
        f"2,90010.0,2.0,2,2,{base_ts_ms + 10_000},false", # buy 2.0 ($180k -> WHALE!)
        f"3,89990.0,1.0,3,3,{base_ts_ms + 30_000},true",  # sell 1.0 ($89.99k)
        f"4,90020.0,1.5,4,4,{base_ts_ms + 65_000},false", # next minute buy 1.5 ($135k -> WHALE!)
    ]
    csv_text = ""
    if with_header:
        csv_text += "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
    csv_text += "\n".join(rows) + "\n"

    csv_name = zip_path.with_suffix(".csv").name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, csv_text)


def test_build_download_targets_auto_granularity(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path)
    targets = build_download_targets(
        dt.date(2025, 1, 30),
        dt.date(2025, 3, 2),
        cfg=cfg,
        granularity="auto",
    )
    granularities = [(t.period_key, t.granularity) for t in targets]
    assert ("2025-01-30", "daily") in granularities
    assert ("2025-01-31", "daily") in granularities
    assert ("2025-02", "monthly") in granularities
    assert ("2025-03-01", "daily") in granularities
    assert ("2025-03-02", "daily") in granularities


@pytest.mark.parametrize("with_header", [True, False])
def test_polars_streaming_processor_features_and_gpu_loader(tmp_path: Path, with_header: bool) -> None:
    cfg = _make_test_cfg(tmp_path)
    zip_path = cfg.raw_dir / "BTCUSDT" / "BTCUSDT-aggTrades-2026-11-01.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    # 2026-11-01T00:00:00Z in ms
    base_ms = int(dt.datetime(2026, 11, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    _write_aggtrades_zip(zip_path, with_header=with_header, base_ts_ms=base_ms)

    res = process_aggtrades_zip_to_1m_parquet(zip_path, cfg=cfg, delete_raw=True)
    assert res.bar_count == 2
    assert res.raw_deleted is True
    assert not zip_path.exists()
    assert res.parquet_path.exists()

    bars_1m = pl.read_parquet(res.parquet_path)
    assert bars_1m.height == 2
    # Minute 0: buy = 2.5, sell = 1.0 -> delta = +1.5, whale_trade_count = 1
    assert bars_1m["buy_volume"][0] == pytest.approx(2.5)
    assert bars_1m["sell_volume"][0] == pytest.approx(1.0)
    assert bars_1m["delta"][0] == pytest.approx(1.5)
    assert bars_1m["whale_trade_count"][0] == 1
    assert bars_1m["whale_buy_volume"][0] == pytest.approx(2.0)

    # Consolidate 1m & 5m and compute Order Flow features
    build_consolidated_timeframe_parquet("1m", cfg=cfg)
    build_consolidated_timeframe_parquet("5m", cfg=cfg)
    feat_1m_path = build_feature_parquet("1m", cfg=cfg)
    assert feat_1m_path.exists()

    df = load_orderflow_df("1m", with_features=True, cfg=cfg)
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert df["cvd"][-1] == pytest.approx(3.0)

    tensors = to_gpu_tensors(df, device="auto", prefer_cuda=cfg.prefer_cuda)
    assert tensors["features"].shape == (2, len(FEATURE_COLUMNS))
    assert str(tensors["features"].dtype) == "torch.float32"
