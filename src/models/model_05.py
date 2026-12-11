"""MODEL 05 — Lo-MacKinlay Variance-Ratio VR(q) Adaptive Switching Alpha."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _variance_ratio_alpha_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    q: int,
    W: int,
    delta: float,
    L: int,
    z0: float,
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
    r1 = np.zeros(n, dtype=np.float64)
    rq = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        r1[t] = log_c[t] - log_c[t - 1]
    for t in range(q, n):
        rq[t] = log_c[t] - log_c[t - q]

    ema_c = close[0]
    alpha_ema = 2.0 / float(L + 1)
    min_req = max(W + q, L)

    for t in range(1, n):
        ema_c = alpha_ema * close[t] + (1.0 - alpha_ema) * ema_c
        if t < min_req:
            continue

        # Rolling W variance of r1 and rq ending at t
        s1 = 0.0
        s1_sq = 0.0
        sq = 0.0
        sq_sq = 0.0
        sc = 0.0
        sc_sq = 0.0
        for i in range(t - W + 1, t + 1):
            v1 = r1[i]
            vq = rq[i]
            s1 += v1
            s1_sq += v1 * v1
            sq += vq
            sq_sq += vq * vq
        for i in range(t - L + 1, t + 1):
            vc = close[i]
            sc += vc
            sc_sq += vc * vc

        fw = float(W)
        var1 = max((s1_sq - (s1 * s1) / fw) / float(max(W - 1, 1)), 0.0)
        varq = max((sq_sq - (sq * sq) / fw) / float(max(W - 1, 1)), 0.0)
        if var1 <= 1e-18:
            continue

        vr = varq / (float(q) * var1)
        if vr > 1.0 + delta:
            sig[t] = 1.0 if close[t] > ema_c else (-1.0 if close[t] < ema_c else 0.0)
        elif vr < 1.0 - delta:
            fl = float(L)
            mean_c = sc / fl
            std_c = math.sqrt(max((sc_sq - fl * mean_c * mean_c) / float(max(L - 1, 1)), 0.0))
            if std_c > 1e-12:
                z = (close[t] - mean_c) / std_c
                if z >= z0:
                    sig[t] = -1.0
                elif z <= -z0:
                    sig[t] = 1.0

    return sig, sl_dist


class Model05VarianceRatio(DirectAlphaModel):
    model_id: str = "MODEL_05"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"q": 4, "W": 80, "delta": 0.10, "L": 20, "z0": 1.75, "atr_sl_mult": 2.5}
        super().__init__({**defaults, **(params or {})})
        self.is_ret_std_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        rets = np.diff(np.log(np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)))
        self.is_ret_std_ = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        sig, sl_d = _variance_ratio_alpha_numba(
            h, l, c, int(self.params["q"]), int(self.params["W"]),
            float(self.params["delta"]), int(self.params["L"]),
            float(self.params["z0"]), float(self.params["atr_sl_mult"]),
        )
        return sig, sl_d, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model05VarianceRatio(params=params)
