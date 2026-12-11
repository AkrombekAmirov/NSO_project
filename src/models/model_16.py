"""MODEL 16 — Fixed-Window Fractional Differentiation (FFD, Lopez de Prado)."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import FeatureTransformModel


def compute_ffd_weights(d: float, tau: float) -> np.ndarray:
    """Compute causal FFD weights w_k = -w_{k-1} * (d - k + 1) / k until |w_k| < tau."""
    weights = [1.0]
    k = 1
    while k < 2000:
        w_next = -weights[-1] * (d - float(k) + 1.0) / float(k)
        if abs(w_next) < tau:
            break
        weights.append(w_next)
        k += 1
    return np.asarray(weights, dtype=np.float64)


@njit(cache=True)
def _apply_ffd_numba(log_close: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n = len(log_close)
    k_len = len(weights)
    out = np.zeros(n, dtype=np.float64)
    if n < k_len or k_len == 0:
        return out
    for t in range(k_len - 1, n):
        acc = 0.0
        for k in range(k_len):
            acc += weights[k] * log_close[t - k]
        out[t] = acc
    return out


def _adf_t_stat(series: np.ndarray) -> float:
    """Simple causal Dickey-Fuller AR(1) t-statistic for IS stationarity selection."""
    if len(series) < 30:
        return 0.0
    dx = np.diff(series)
    x_lag = series[:-1]
    x_mat = np.column_stack([np.ones_like(x_lag), x_lag])
    beta, _, _, _ = np.linalg.lstsq(x_mat, dx, rcond=None)
    res = dx - x_mat @ beta
    s2 = float(np.sum(res**2)) / max(len(dx) - 2, 1)
    cov = s2 * np.linalg.pinv(x_mat.T @ x_mat)
    se = float(np.sqrt(max(cov[1, 1], 1e-18)))
    return float(beta[1] / se)


class Model16FractionalDiff(FeatureTransformModel):
    model_id: str = "MODEL_16"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"d_candidates": [0.2, 0.35, 0.5, 0.65], "weight_cutoff_tau": 1e-3}
        super().__init__({**defaults, **(params or {})})
        self.selected_d_: float = 0.5
        self._weights: np.ndarray = compute_ffd_weights(0.5, float(self.params["weight_cutoff_tau"]))

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        log_c = np.log(np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12))
        tau = float(self.params["weight_cutoff_tau"])
        chosen_d = float(self.params["d_candidates"][-1])
        chosen_w = compute_ffd_weights(chosen_d, tau)
        for d in sorted(float(x) for x in self.params["d_candidates"]):
            w = compute_ffd_weights(d, tau)
            if len(w) >= len(log_c) // 2:
                continue
            ffd = _apply_ffd_numba(log_c, w)[len(w) - 1 :]
            if _adf_t_stat(ffd) < -2.86:  # ~5% ADF critical threshold
                chosen_d = d
                chosen_w = w
                break
        self.selected_d_ = chosen_d
        self._weights = np.ascontiguousarray(chosen_w, dtype=np.float64)

    def transform_causal(self, bars: pd.DataFrame) -> pd.DataFrame:
        log_c = np.ascontiguousarray(np.log(np.maximum(bars["close"].to_numpy(dtype=np.float64), 1e-12)))
        ffd_vals = _apply_ffd_numba(log_c, self._weights)
        return pd.DataFrame({"ffd_log_close": ffd_vals})


def build_model(params: dict[str, Any]) -> FeatureTransformModel:
    return Model16FractionalDiff(params=params)
