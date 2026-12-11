"""MODEL 09 — Bulk-Volume-Classified (BVC) Order-Flow Imbalance Momentum."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(cache=True)
def _bvc_order_flow_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    L: int,
    sigma_span: int,
    tau_ofi: float,
    sl_atr: float,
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
    sl_dist = atr * sl_atr

    lam = 2.0 / float(sigma_span + 1)
    dc0 = close[1] - close[0]
    ewma_var = max(dc0 * dc0, 1e-12)
    imb = np.zeros(n, dtype=np.float64)
    vol_arr = np.maximum(volume, 1.0)

    sum_imb = 0.0
    sum_vol = 0.0
    min_req = max(L, sigma_span)

    for t in range(1, n):
        dc = close[t] - close[t - 1]
        sig_dc = math.sqrt(max(ewma_var, 1e-16))
        ewma_var = (1.0 - lam) * ewma_var + lam * (dc * dc)

        v_buy = vol_arr[t] * _norm_cdf(dc / sig_dc)
        imb[t] = 2.0 * v_buy - vol_arr[t]

        sum_imb += imb[t]
        sum_vol += vol_arr[t]
        if t >= L:
            sum_imb -= imb[t - L]
            sum_vol -= vol_arr[t - L]

        if t >= min_req and sum_vol > 0.0:
            ofi = sum_imb / sum_vol
            if ofi >= tau_ofi:
                sig[t] = 1.0
            elif ofi <= -tau_ofi:
                sig[t] = -1.0

    return sig, sl_dist


class Model09BVCOrderFlow(DirectAlphaModel):
    model_id: str = "MODEL_09"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 24, "sigma_span": 30, "tau_ofi": 0.20, "sl_atr": 2.5}
        super().__init__({**defaults, **(params or {})})
        self.is_dc_std_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        dc = np.diff(is_bars["close"].to_numpy(dtype=np.float64))
        self.is_dc_std_ = float(np.std(dc, ddof=1)) if len(dc) > 1 else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        v = np.ascontiguousarray(bars["tick_volume"].to_numpy(dtype=np.float64))
        sig, sl_d = _bvc_order_flow_numba(
            h, l, c, v, int(self.params["L"]), int(self.params["sigma_span"]),
            float(self.params["tau_ofi"]), float(self.params["sl_atr"]),
        )
        return sig, sl_d, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model09BVCOrderFlow(params=params)
