"""MODEL 12 — Rolling Hurst Exponent (H_t) Regime Gate."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import FilterOverlayModel


@njit(cache=True)
def _rs_for_lag(x: np.ndarray, lag: int) -> float:
    n = len(x)
    n_chunks = n // lag
    if n_chunks < 1 or lag < 4:
        return 0.0
    rs_sum = 0.0
    cnt = 0
    for c in range(n_chunks):
        s = c * lag
        e = s + lag
        mean_v = 0.0
        for i in range(s, e):
            mean_v += x[i]
        mean_v /= float(lag)

        cum = 0.0
        max_c = -1e18
        min_c = 1e18
        ss = 0.0
        for i in range(s, e):
            d = x[i] - mean_v
            cum += d
            if cum > max_c:
                max_c = cum
            if cum < min_c:
                min_c = cum
            ss += d * d
        std_v = math.sqrt(ss / float(lag))
        if std_v > 1e-12:
            rs_sum += (max_c - min_c) / std_v
            cnt += 1
    return (rs_sum / float(cnt)) if cnt > 0 else 0.0


@njit(cache=True)
def _rolling_hurst_gate_numba(
    log_rets: np.ndarray,
    L: int,
    h_thresh: float,
    is_trend_mode: bool,
) -> np.ndarray:
    n = len(log_rets)
    gate = np.zeros(n, dtype=np.float64)
    if n <= L or L < 32:
        return gate

    lags = np.array([8, 16, 32, 64], dtype=np.int64)
    for t in range(L, n):
        win = log_rets[t - L + 1 : t + 1]
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        sxy = 0.0
        k_cnt = 0
        for j in range(4):
            lg = lags[j]
            if lg > L // 2:
                continue
            rs = _rs_for_lag(win, lg)
            if rs > 1e-12:
                lx = math.log(float(lg))
                ly = math.log(rs)
                sx += lx
                sy += ly
                sxx += lx * lx
                sxy += lx * ly
                k_cnt += 1
        if k_cnt >= 2:
            fk = float(k_cnt)
            denom = fk * sxx - sx * sx
            if denom > 1e-12:
                h_est = (fk * sxy - sx * sy) / denom
                if is_trend_mode:
                    gate[t] = 1.0 if h_est >= h_thresh else 0.0
                else:
                    gate[t] = 1.0 if h_est <= h_thresh else 0.0
    return gate


class Model12HurstGate(FilterOverlayModel):
    model_id: str = "MODEL_12"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 100, "H_trend": 0.53, "H_mr": 0.47, "regime_type": "trend"}
        super().__init__({**defaults, **(params or {})})
        self.is_hurst_median_: float = 0.5

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        c = np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.diff(np.log(c), prepend=np.log(c[0]))
        g = _rolling_hurst_gate_numba(rets, int(self.params["L"]), float(self.params["H_trend"]), True)
        self.is_hurst_median_ = float(np.mean(g)) if len(g) else 0.5

    def compute_gate_close(self, bars: pd.DataFrame) -> np.ndarray:
        c = np.maximum(bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.ascontiguousarray(np.diff(np.log(c), prepend=np.log(c[0])))
        is_trend = str(self.params["regime_type"]).lower() == "trend"
        thresh = float(self.params["H_trend"]) if is_trend else float(self.params["H_mr"])
        return _rolling_hurst_gate_numba(rets, int(self.params["L"]), thresh, is_trend)


def build_model(params: dict[str, Any]) -> FilterOverlayModel:
    return Model12HurstGate(params=params)
