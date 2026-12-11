"""MODEL 18 — Causal Rolling Robust MAD & Winsorized Normalizer."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import FeatureTransformModel


@njit(cache=True)
def _rolling_robust_mad_numba(
    x: np.ndarray, L: int, c_max: float, eps0: float
) -> np.ndarray:
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    if n < L or L < 5:
        return out

    mid_idx = L // 2
    for t in range(L - 1, n):
        win = np.sort(x[t - L + 1 : t + 1])
        med = win[mid_idx] if L % 2 == 1 else 0.5 * (win[mid_idx - 1] + win[mid_idx])
        devs = np.sort(np.abs(win - med))
        mad = devs[mid_idx] if L % 2 == 1 else 0.5 * (devs[mid_idx - 1] + devs[mid_idx])
        scale = 1.4826 * max(mad, eps0)
        z = (x[t] - med) / scale
        if z > c_max:
            z = c_max
        elif z < -c_max:
            z = -c_max
        out[t] = z
    return out


class Model18RobustMADNormalizer(FeatureTransformModel):
    model_id: str = "MODEL_18"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 60, "c_max": 3.5}
        super().__init__({**defaults, **(params or {})})
        self._eps0: float = 1e-6

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        c = np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.diff(np.log(c))
        if len(rets) > 10:
            med = float(np.median(rets))
            mad = float(np.median(np.abs(rets - med)))
            self._eps0 = max(mad * 0.05, 1e-8)

    def transform_causal(self, bars: pd.DataFrame) -> pd.DataFrame:
        c = np.maximum(bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.ascontiguousarray(np.diff(np.log(c), prepend=np.log(c[0])))
        z_rob = _rolling_robust_mad_numba(
            rets, int(self.params["L"]), float(self.params["c_max"]), self._eps0
        )
        return pd.DataFrame({"z_robust_mad": z_rob})


def build_model(params: dict[str, Any]) -> FeatureTransformModel:
    return Model18RobustMADNormalizer(params=params)
