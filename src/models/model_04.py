"""MODEL 04 — Donchian-ATR Structural Breakout with Volatility Expansion."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _donchian_atr_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    L: int,
    M: int,
    gamma: float,
    sl_atr: float,
    tp_atr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    atr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sig, atr, atr

    alpha = 1.0 / float(max(M, 1))
    atr[0] = max(high[0] - low[0], 0.0)
    for i in range(1, n):
        tr = max(high[i] - low[i], max(abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr

    sl_dist = atr * sl_atr
    tp_dist = atr * tp_atr
    sma_period = 2 * M
    atr_sum = 0.0
    state = 0.0

    for t in range(n):
        atr_sum += atr[t]
        if t >= sma_period:
            atr_sum -= atr[t - sma_period]
        if t < L or t < sma_period:
            continue

        # Strictly exclude current bar t from channel bounds: [t-L, t-1]
        u_prev = high[t - L]
        d_prev = low[t - L]
        for j in range(t - L + 1, t):
            if high[j] > u_prev:
                u_prev = high[j]
            if low[j] < d_prev:
                d_prev = low[j]
        mid_prev = 0.5 * (u_prev + d_prev)
        atr_sma = atr_sum / float(sma_period)
        vol_ok = atr[t] > gamma * atr_sma

        if state > 0.0:
            if close[t] < mid_prev:
                state = -1.0 if (close[t] < d_prev and vol_ok) else 0.0
        elif state < 0.0:
            if close[t] > mid_prev:
                state = 1.0 if (close[t] > u_prev and vol_ok) else 0.0
        else:
            if vol_ok:
                if close[t] > u_prev:
                    state = 1.0
                elif close[t] < d_prev:
                    state = -1.0
        sig[t] = state

    return sig, sl_dist, tp_dist


class Model04DonchianBreakout(DirectAlphaModel):
    model_id: str = "MODEL_04"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 20, "M": 14, "gamma": 0.95, "sl_atr": 2.0, "tp_atr": 4.0}
        super().__init__({**defaults, **(params or {})})
        self.is_atr_median_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        h = is_bars["high"].to_numpy(dtype=np.float64)
        l = is_bars["low"].to_numpy(dtype=np.float64)
        c = is_bars["close"].to_numpy(dtype=np.float64)
        _, sl_d, _ = _donchian_atr_numba(
            h, l, c, int(self.params["L"]), int(self.params["M"]),
            float(self.params["gamma"]), float(self.params["sl_atr"]), float(self.params["tp_atr"]),
        )
        self.is_atr_median_ = float(np.median(sl_d)) if len(sl_d) else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        return _donchian_atr_numba(
            h, l, c, int(self.params["L"]), int(self.params["M"]),
            float(self.params["gamma"]), float(self.params["sl_atr"]), float(self.params["tp_atr"]),
        )


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model04DonchianBreakout(params=params)
