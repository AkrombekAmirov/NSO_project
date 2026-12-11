"""MODEL 07 — Symmetric CUSUM Structural Break & Drift Alpha."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _symmetric_cusum_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    vol_span: int,
    nu: float,
    h_thresh: float,
    hold_bars: int,
    atr_sl_mult: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    atr = np.zeros(n, dtype=np.float64)
    if n < 2:
        return sig, atr

    alpha_atr = 1.0 / 14.0
    atr[0] = max(high[0] - low[0], 0.0)
    for i in range(1, n):
        tr = max(high[i] - low[i], max(abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
        atr[i] = (1.0 - alpha_atr) * atr[i - 1] + alpha_atr * tr
    sl_dist = atr * atr_sl_mult

    log_c = np.log(np.maximum(close, 1e-12))
    lam = 2.0 / float(vol_span + 1)
    r0 = log_c[1] - log_c[0]
    ewma_var = max(r0 * r0, 1e-12)
    s_pos = 0.0
    s_neg = 0.0
    active_dir = 0.0
    rem_hold = 0

    for t in range(1, n):
        rt = log_c[t] - log_c[t - 1]
        sigma_prev = math.sqrt(max(ewma_var, 1e-16))
        ewma_var = (1.0 - lam) * ewma_var + lam * (rt * rt)

        if t < vol_span:
            continue

        et = rt / sigma_prev
        s_pos = max(0.0, s_pos + et - nu)
        s_neg = min(0.0, s_neg + et + nu)

        if s_pos >= h_thresh:
            s_pos = 0.0
            active_dir = 1.0
            rem_hold = hold_bars
        elif s_neg <= -h_thresh:
            s_neg = 0.0
            active_dir = -1.0
            rem_hold = hold_bars
        elif rem_hold > 0:
            rem_hold -= 1
            if rem_hold == 0:
                active_dir = 0.0

        sig[t] = active_dir

    return sig, sl_dist


class Model07CUSUM(DirectAlphaModel):
    model_id: str = "MODEL_07"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"vol_span": 30, "nu": 0.05, "h": 3.5, "hold_bars": 12, "atr_sl_mult": 2.5}
        super().__init__({**defaults, **(params or {})})
        self.is_ret_std_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        rets = np.diff(np.log(np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)))
        self.is_ret_std_ = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        sig, sl_d = _symmetric_cusum_numba(
            h, l, c, int(self.params["vol_span"]), float(self.params["nu"]),
            float(self.params["h"]), int(self.params["hold_bars"]), float(self.params["atr_sl_mult"]),
        )
        return sig, sl_d, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model07CUSUM(params=params)
