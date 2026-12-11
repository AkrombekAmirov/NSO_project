"""Ultra-fast Backtest & PyTorch CUDA Tensor DataLoader (`src/dataloader.py`)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import polars as pl

from config import DEFAULT_CONFIG, FactoryConfig
from src.features import FEATURE_COLUMNS

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def resolve_torch_device(device: str = "auto", prefer_cuda: bool = True) -> "torch.device":
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is not installed in the current environment.")
    if device == "auto":
        use_cuda = prefer_cuda and torch.cuda.is_available()
        return torch.device("cuda" if use_cuda else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _parse_utc_dt(value: Optional[Union[str, dt.date, dt.datetime]]) -> Optional[dt.datetime]:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=dt.timezone.utc)
    if isinstance(value, dt.date):
        return dt.datetime(value.year, value.month, value.day, tzinfo=dt.timezone.utc)
    parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=dt.timezone.utc)


def load_orderflow_df(
    timeframe: str = "1m",
    start: Optional[Union[str, dt.date, dt.datetime]] = None,
    end: Optional[Union[str, dt.date, dt.datetime]] = None,
    columns: Optional[Sequence[str]] = None,
    with_features: bool = True,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: Optional[str] = None,
) -> pl.DataFrame:
    """1-line ultra-fast Polars Parquet loader with predicate & projection pushdown."""
    sym = symbol or cfg.symbol
    if with_features:
        path = cfg.features_dir / sym / timeframe / f"{sym}-{timeframe}-features.parquet"
        if not path.exists():
            path = cfg.bars_dir / sym / timeframe / f"{sym}-{timeframe}-all.parquet"
    else:
        path = cfg.bars_dir / sym / timeframe / f"{sym}-{timeframe}-all.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    lf = pl.scan_parquet(path)
    start_dt = _parse_utc_dt(start)
    end_dt = _parse_utc_dt(end)
    if start_dt is not None:
        lf = lf.filter(pl.col("timestamp") >= start_dt)
    if end_dt is not None:
        lf = lf.filter(pl.col("timestamp") <= end_dt)
    if columns is not None:
        lf = lf.select(list(columns))

    return lf.collect(engine="streaming")


def to_gpu_tensors(
    df: pl.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
    price_cols: Sequence[str] = ("open", "high", "low", "close", "volume", "delta"),
    device: str = "auto",
    prefer_cuda: bool = True,
) -> Dict[str, "torch.Tensor"]:
    """Convert Polars DataFrame columns directly into `float32` PyTorch CUDA (or CPU fallback) tensors."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for to_gpu_tensors().")

    dev = resolve_torch_device(device=device, prefer_cuda=prefer_cuda)
    fcols = list(feature_cols) if feature_cols is not None else [c for c in FEATURE_COLUMNS if c in df.columns]
    pcols = [c for c in price_cols if c in df.columns]

    out: Dict[str, "torch.Tensor"] = {}
    if fcols:
        x_np = df.select(fcols).to_numpy().astype(np.float32, copy=True)
        x_np = np.nan_to_num(x_np, nan=0.0, posinf=0.0, neginf=0.0)
        out["features"] = torch.from_numpy(np.ascontiguousarray(x_np)).to(device=dev, non_blocking=True)

    if pcols:
        p_np = df.select(pcols).to_numpy().astype(np.float32, copy=True)
        out["ohlcv_delta"] = torch.from_numpy(np.ascontiguousarray(p_np)).to(device=dev, non_blocking=True)

    if "timestamp" in df.columns:
        ts_ms = np.array(
            df.select(pl.col("timestamp").dt.epoch("ms")).to_numpy().ravel(),
            dtype=np.int64,
            copy=True,
        )
        out["timestamp_ms"] = torch.from_numpy(np.ascontiguousarray(ts_ms)).to(device=dev, non_blocking=True)

    return out


def iter_sliding_windows_gpu(
    features_tensor: "torch.Tensor",
    window_size: int = 60,
    batch_size: int = 1024,
) -> Iterator[Tuple["torch.Tensor", "torch.Tensor"]]:
    """Yield `(batch_windows [B, W, F], batch_indices [B])` directly on the target GPU device."""
    if features_tensor.ndim != 2:
        raise ValueError("features_tensor must have shape (N, F)")
    n_rows = features_tensor.shape[0]
    if n_rows <= window_size:
        return

    # Zero-copy strided view on GPU: shape (N - W + 1, W, F)
    windows = features_tensor.unfold(dimension=0, size=window_size, step=1).permute(0, 2, 1)
    total = windows.shape[0]
    for start_idx in range(0, total, batch_size):
        end_idx = min(start_idx + batch_size, total)
        idx_t = torch.arange(start_idx + window_size - 1, end_idx + window_size - 1, device=features_tensor.device)
        yield windows[start_idx:end_idx], idx_t
