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

TIMEFRAME_BAR_MS: Dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


def compute_gap_reset_mask(
    ts_ms: "torch.Tensor",
    timeframe: str = "1m",
    gap_reset_multiplier: int = 5,
) -> "torch.Tensor":
    """Compute strictly causal gap reset mask: True at t=0 or when (ts[t] - ts[t-1]) > mult * bar_ms.

    Supports both 1D `(T,)` and 2D `(B, T)` int64 timestamp tensors.
    """
    bar_ms = TIMEFRAME_BAR_MS.get(timeframe)
    if bar_ms is None:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Allowed: {tuple(TIMEFRAME_BAR_MS)}")
    threshold_ms = int(gap_reset_multiplier) * bar_ms

    if ts_ms.ndim == 1:
        mask = torch.zeros(ts_ms.shape[0], dtype=torch.bool, device=ts_ms.device)
        if ts_ms.shape[0] > 0:
            mask[0] = True
            if ts_ms.shape[0] > 1:
                diffs = ts_ms[1:] - ts_ms[:-1]
                mask[1:] = diffs > threshold_ms
        return mask
    if ts_ms.ndim == 2:
        mask = torch.zeros_like(ts_ms, dtype=torch.bool)
        if ts_ms.shape[1] > 0:
            mask[:, 0] = True
            if ts_ms.shape[1] > 1:
                diffs = ts_ms[:, 1:] - ts_ms[:, :-1]
                mask[:, 1:] = diffs > threshold_ms
        return mask
    raise ValueError(f"ts_ms must be 1D or 2D, got shape {tuple(ts_ms.shape)}")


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
    timeframe: Optional[str] = None,
    gap_reset_multiplier: int = DEFAULT_CONFIG.gap_reset_multiplier,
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
        ts_t = torch.from_numpy(np.ascontiguousarray(ts_ms)).to(device=dev, non_blocking=True)
        out["timestamp_ms"] = ts_t
        if timeframe is not None:
            out["gap_reset_mask"] = compute_gap_reset_mask(
                ts_t, timeframe=timeframe, gap_reset_multiplier=gap_reset_multiplier
            )

    return out


def load_contiguous_gpu_bundle(
    timeframe: str = "15m",
    device: str = "auto",
    start: Optional[Union[str, dt.date, dt.datetime]] = None,
    end: Optional[Union[str, dt.date, dt.datetime]] = None,
    cfg: FactoryConfig = DEFAULT_CONFIG,
    symbol: Optional[str] = None,
    include_derivatives: bool = False,
) -> Dict[str, object]:
    """Load contiguous Order Flow dataset (default start='2025-12-01') as batched `(1, T, ...)` GPU tensors.

    Returns a dictionary containing:
      - `X`: `(1, T, 18)` `torch.float32` contiguous
      - `P`: `(1, T, 6)` `torch.float32` contiguous (`[open, high, low, close, volume, delta]`)
      - `ts_ms`: `(1, T)` `torch.int64`
      - `gap_reset_mask`: `(1, T)` `torch.bool`
      - `D`: optional `(1, T, 11)` `torch.float32` derivatives tensor when `include_derivatives=True`
      - `df`: Polars DataFrame
    """
    eff_start = cfg.contiguous_start_utc if start is None else start
    sym = symbol or cfg.symbol
    ext_path = cfg.features_dir / sym / timeframe / f"{sym}-{timeframe}-features_ext.parquet"

    if include_derivatives and ext_path.exists():
        lf = pl.scan_parquet(ext_path)
        s_dt = _parse_utc_dt(eff_start)
        e_dt = _parse_utc_dt(end)
        if s_dt is not None:
            lf = lf.filter(pl.col("timestamp") >= pl.lit(s_dt).cast(pl.Datetime("ms", "UTC")))
        if e_dt is not None:
            lf = lf.filter(pl.col("timestamp") <= pl.lit(e_dt).cast(pl.Datetime("ms", "UTC")))
        df = lf.sort("timestamp").collect()
    else:
        df = load_orderflow_df(
            timeframe=timeframe,
            start=eff_start,
            end=end,
            with_features=True,
            cfg=cfg,
            symbol=symbol,
        )

    tensors = to_gpu_tensors(
        df,
        device=device,
        prefer_cuda=cfg.prefer_cuda,
        timeframe=timeframe,
        gap_reset_multiplier=cfg.gap_reset_multiplier,
    )
    out: Dict[str, object] = {
        "X": tensors["features"].unsqueeze(0).contiguous(),
        "P": tensors["ohlcv_delta"].unsqueeze(0).contiguous(),
        "ts_ms": tensors["timestamp_ms"].unsqueeze(0).contiguous(),
        "gap_reset_mask": tensors["gap_reset_mask"].unsqueeze(0).contiguous(),
        "df": df,
    }
    if include_derivatives:
        from src.extensions import DERIVATIVES_FEATURE_COLUMNS

        dev = tensors["features"].device
        if all(c in df.columns for c in DERIVATIVES_FEATURE_COLUMNS):
            d_np = np.nan_to_num(
                df.select(list(DERIVATIVES_FEATURE_COLUMNS)).to_numpy().astype(np.float32, copy=True),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            out["D"] = torch.from_numpy(np.ascontiguousarray(d_np)).to(device=dev).unsqueeze(0).contiguous()
        else:
            T = int(tensors["features"].shape[0])
            out["D"] = torch.zeros((1, T, len(DERIVATIVES_FEATURE_COLUMNS)), dtype=torch.float32, device=dev)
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
