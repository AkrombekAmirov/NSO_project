"""MODEL 11 — Bollinger-Keltner Volatility Squeeze Release Alpha."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _squeeze_release_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    L: int,
    k_bb: float,
    k_kc: float,
    M_min: int,
    sl_atr: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    atr = np.zeros(n, dtype=np.float64)
    if n <= L:
        return sig, atr

    alpha_atr = 1.0 / float(max(L, 1))
    atr[0] = max(high[0] - low[0], 0.0)
    for i in range(1, n):
        tr = max(high[i] - low[i], max(abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
        atr[i] = (1.0 - alpha_atr) * atr[i - 1] + alpha_atr * tr
    sl_dist = atr * sl_atr

    sq = np.zeros(n, dtype=np.int64)
    # Precompute regression x constants for window L: x = 0..L-1
    fl = float(L)
    mean_x = 0.5 * (fl - 1.0)
    var_x = 0.0
    for j in range(L):
        dx = float(j) - mean_x
        var_x += dx * dx

    for t in range(L - 1, n):
        s_c = 0.0
        s_c2 = 0.0
        s_xy = 0.0
        for j in range(L):
            val = close[t - L + 1 + j]
            s_c += val
            s_c2 += val * val
            s_xy += float(j) * val

        mean_c = s_c / fl
        std_c = math.sqrt(max((s_c2 - fl * mean_c * mean_c) / fl, 0.0))
        b_t = k_bb * std_c
        k_t = k_kc * atr[t]
        sq[t] = 1 if b_t < k_t else 0

        if t < L + M_min:
            continue

        if sq[t] == 0:
            prev_sq = 0
            for j in range(1, M_min + 1):
                prev_sq += sq[t - j]
            if prev_sq >= M_min and var_x > 0.0:
                slope = (s_xy - fl * mean_x * mean_c) / var_x
                if slope > 0.0:
                    sig[t] = 1.0
                elif slope < 0.0:
                    sig[t] = -1.0

    return sig, sl_dist


class Model11SqueezeRelease(DirectAlphaModel):
    model_id: str = "MODEL_11"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 20, "k_bb": 2.0, "k_kc": 1.5, "M_min": 3, "sl_atr": 2.5}
        super().__init__({**defaults, **(params or {})})
        self.is_atr_median_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        h = is_bars["high"].to_numpy(dtype=np.float64)
        l = is_bars["low"].to_numpy(dtype=np.float64)
        c = is_bars["close"].to_numpy(dtype=np.float64)
        _, sl_d = _squeeze_release_numba(
            h, l, c, int(self.params["L"]), float(self.params["k_bb"]),
            float(self.params["k_kc"]), int(self.params["M_min"]), float(self.params["sl_atr"]),
        )
        self.is_atr_median_ = float(np.median(sl_d)) if len(sl_d) else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        sig, sl_d = _squeeze_release_numba(
            h, l, c, int(self.params["L"]), float(self.params["k_bb"]),
            float(self.params["k_kc"]), int(self.params["M_min"]), float(self.params["sl_atr"]),
        )
        return sig, sl_d, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model11SqueezeRelease(params=params)
