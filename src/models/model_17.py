"""MODEL 17 — One-Sided Causal Polynomial Projection Denoiser."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import FeatureTransformModel


def compute_onesided_poly_weights(L: int, poly_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal OLS endpoint weights w0 (value) and w1 (first derivative) at right edge t."""
    # Local index u in [-(L-1), ..., 0] so u=0 is current bar t
    u = np.arange(-(L - 1), 1, dtype=np.float64)
    # Vandermonde [1, u, u^2, ...]
    X = np.vstack([u**p for p in range(poly_order + 1)]).T  # shape (L, p+1)
    pinv_X = np.linalg.pinv(X)  # shape (p+1, L)
    # At u = 0: hat_y_t = beta_0 -> row 0 of pinv_X; hat_y'_t = beta_1 -> row 1 of pinv_X
    w0 = np.ascontiguousarray(pinv_X[0, ::-1], dtype=np.float64)  # w0[j] multiplies y_{t-j}
    w1 = (
        np.ascontiguousarray(pinv_X[1, ::-1], dtype=np.float64)
        if poly_order >= 1
        else np.zeros(L, dtype=np.float64)
    )
    return w0, w1


@njit(cache=True)
def _apply_onesided_poly_numba(
    y: np.ndarray, w0: np.ndarray, w1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    L = len(w0)
    y_hat = np.zeros(n, dtype=np.float64)
    dy_hat = np.zeros(n, dtype=np.float64)
    if n < L or L == 0:
        return y_hat, dy_hat
    for t in range(L - 1, n):
        acc0 = 0.0
        acc1 = 0.0
        for j in range(L):
            val = y[t - j]
            acc0 += w0[j] * val
            acc1 += w1[j] * val
        y_hat[t] = acc0
        dy_hat[t] = acc1
    return y_hat, dy_hat


class Model17OneSidedPolyDenoiser(FeatureTransformModel):
    model_id: str = "MODEL_17"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 15, "poly_order": 2}
        super().__init__({**defaults, **(params or {})})
        self._w0, self._w1 = compute_onesided_poly_weights(
            int(self.params["L"]), int(self.params["poly_order"])
        )
        self.is_slope_std_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        log_c = np.log(np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12))
        _, dy = _apply_onesided_poly_numba(log_c, self._w0, self._w1)
        self.is_slope_std_ = float(np.std(dy, ddof=1)) if len(dy) > 1 else 0.0

    def transform_causal(self, bars: pd.DataFrame) -> pd.DataFrame:
        log_c = np.ascontiguousarray(np.log(np.maximum(bars["close"].to_numpy(dtype=np.float64), 1e-12)))
        y_hat, dy_hat = _apply_onesided_poly_numba(log_c, self._w0, self._w1)
        return pd.DataFrame({"poly_denoised": y_hat, "poly_slope": dy_hat})


def build_model(params: dict[str, Any]) -> FeatureTransformModel:
    return Model17OneSidedPolyDenoiser(params=params)
