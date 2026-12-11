"""Unified Causal Signal Engine (Signal at Close(t) -> Execution at Open(t+1)).

Defines standardized interfaces for all 4 quantitative model archetypes:
1. DIRECT_ALPHA
2. FILTER_OVERLAY
3. FEATURE_TRANSFORMATION
4. VOLATILITY_RISK

NOTE: Stage 1 contains ZERO implementations of MODEL 01..MODEL 20.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class ModelRole(str, Enum):
    DIRECT_ALPHA = "DIRECT_ALPHA"
    FILTER_OVERLAY = "FILTER_OVERLAY"
    FEATURE_TRANSFORMATION = "FEATURE_TRANSFORMATION"
    VOLATILITY_RISK = "VOLATILITY_RISK"


@dataclass(frozen=True)
class SignalOutput:
    """Causal signal array computed at Close(t) and aligned execution schedule for Open(t+1)."""

    model_id: str
    role: ModelRole
    signal_at_close_t: np.ndarray  # float64 shape (N,), decisions formed at Close(t)
    exec_at_open_t1: np.ndarray  # float64 shape (N,), strictly shifted +1 bar (index 0 == 0.0)
    sl_distance_price_at_open_t1: np.ndarray | None = None
    tp_distance_price_at_open_t1: np.ndarray | None = None
    volatility_at_open_t1: np.ndarray | None = None


def shift_close_to_next_open(arr_close_t: np.ndarray, fill_first: float = 0.0) -> np.ndarray:
    """Enforce the sacred causal execution contract: value decided at Close(t) acts at Open(t+1)."""
    src = np.asarray(arr_close_t, dtype=np.float64)
    if src.ndim != 1:
        raise ValueError(f"Expected 1-D array for causal shift, got shape {src.shape}")
    out = np.empty_like(src, dtype=np.float64)
    if len(src) > 0:
        out[0] = fill_first
        if len(src) > 1:
            out[1:] = src[:-1]
    return out


class BaseQuantModel(ABC):
    """Abstract base interface that every Stage 2+ Quant Model (01..20) must implement."""

    model_id: str = "ABSTRACT_MODEL"
    role: ModelRole = ModelRole.DIRECT_ALPHA

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params: dict[str, Any] = dict(params or {})
        self._is_fitted: bool = False
        self._fitted_is_end_time: pd.Timestamp | None = None

    def fit_in_sample(self, is_bars: pd.DataFrame) -> "BaseQuantModel":
        """Fit any stateful parameters STRICTLY on the In-Sample partition only."""
        if len(is_bars) == 0:
            raise ValueError("Cannot fit model on empty In-Sample DataFrame.")
        self._fit_impl(is_bars)
        self._is_fitted = True
        self._fitted_is_end_time = pd.to_datetime(is_bars["time"].iloc[-1], utc=True)
        return self

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        """Optional hook for models requiring In-Sample parameter estimation."""
        return None


class DirectAlphaModel(BaseQuantModel):
    """Archetype 1: Emits directional conviction in [-1.0, +1.0] at Close(t)."""

    role: ModelRole = ModelRole.DIRECT_ALPHA

    @abstractmethod
    def compute_signal_close(
        self, bars: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return (raw_signal_close_t, optional_sl_dist_close_t, optional_tp_dist_close_t).

        Value at index t MUST depend solely on bars.iloc[:t+1].
        """


class FilterOverlayModel(BaseQuantModel):
    """Archetype 2: Emits causal regime gate g_t in [0.0, 1.0] at Close(t) to filter base signals."""

    role: ModelRole = ModelRole.FILTER_OVERLAY

    @abstractmethod
    def compute_gate_close(self, bars: pd.DataFrame) -> np.ndarray:
        """Return causal multiplier array in [0.0, 1.0] at Close(t)."""


class FeatureTransformModel(BaseQuantModel):
    """Archetype 3: Transforms raw bar series into causal stationary/denoised features at Close(t)."""

    role: ModelRole = ModelRole.FEATURE_TRANSFORMATION

    @abstractmethod
    def transform_causal(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame of causal features aligned with bars['time'] at Close(t)."""


class VolatilityRiskModel(BaseQuantModel):
    """Archetype 4: Forecasts conditional volatility sigma_t > 0 at Close(t) for Open(t+1) sizing."""

    role: ModelRole = ModelRole.VOLATILITY_RISK

    @abstractmethod
    def forecast_volatility_close(self, bars: pd.DataFrame) -> np.ndarray:
        """Return positive conditional volatility forecast sigma_t at Close(t)."""


class SignalEngine:
    """Orchestrates causal signal generation, optional overlays/vol forecasts, and t -> t+1 shifting."""

    @staticmethod
    def generate(
        alpha_model: DirectAlphaModel,
        bars: pd.DataFrame,
        overlays: list[FilterOverlayModel] | None = None,
        vol_model: VolatilityRiskModel | None = None,
    ) -> SignalOutput:
        n = len(bars)
        raw_sig, sl_dist, tp_dist = alpha_model.compute_signal_close(bars)
        sig_close = np.asarray(raw_sig, dtype=np.float64).copy()
        if len(sig_close) != n:
            raise ValueError(f"Signal length {len(sig_close)} != bars length {n}")

        sig_close = np.nan_to_num(sig_close, nan=0.0, posinf=0.0, neginf=0.0)
        sig_close = np.clip(sig_close, -1.0, 1.0)

        if overlays:
            for ov in overlays:
                gate = np.asarray(ov.compute_gate_close(bars), dtype=np.float64)
                if len(gate) != n:
                    raise ValueError(f"Overlay {ov.model_id} gate length {len(gate)} != {n}")
                gate = np.clip(np.nan_to_num(gate, nan=0.0), 0.0, 1.0)
                sig_close = sig_close * gate

        exec_open_t1 = shift_close_to_next_open(sig_close, fill_first=0.0)

        sl_open_t1 = (
            shift_close_to_next_open(np.nan_to_num(sl_dist, nan=0.0), fill_first=0.0)
            if sl_dist is not None
            else None
        )
        tp_open_t1 = (
            shift_close_to_next_open(np.nan_to_num(tp_dist, nan=0.0), fill_first=0.0)
            if tp_dist is not None
            else None
        )

        vol_open_t1 = None
        if vol_model is not None:
            vol_close = np.asarray(vol_model.forecast_volatility_close(bars), dtype=np.float64)
            if len(vol_close) != n:
                raise ValueError(f"Vol forecast length {len(vol_close)} != {n}")
            vol_open_t1 = shift_close_to_next_open(np.maximum(np.nan_to_num(vol_close, nan=0.0), 0.0), 0.0)

        return SignalOutput(
            model_id=alpha_model.model_id,
            role=alpha_model.role,
            signal_at_close_t=sig_close,
            exec_at_open_t1=exec_open_t1,
            sl_distance_price_at_open_t1=sl_open_t1,
            tp_distance_price_at_open_t1=tp_open_t1,
            volatility_at_open_t1=vol_open_t1,
        )
