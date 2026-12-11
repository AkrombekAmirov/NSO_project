"""MODEL 10 — Causal Multi-Timeframe Lagged Cascade Trend Alpha."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _mtf_cascade_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    L_f: int,
    L_s: int,
    k_mult: int,
    eta: float,
    atr_sl_mult: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    atr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sig, atr

    alpha_atr = 1.0 / 14.0
    atr[0] = max(high[0] - low[0], 0.0)
    for i in range(1, n):
        tr = max(high[i] - low[i], max(abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
        atr[i] = (1.0 - alpha_atr) * atr[i - 1] + alpha_atr * tr
    sl_dist = atr * atr_sl_mult

    af = 2.0 / float(L_f + 1)
    as_ = 2.0 / float(L_s + 1)
    amf = 2.0 / float(k_mult * L_f + 1)
    ams = 2.0 / float(k_mult * L_s + 1)

    ef = close[0]
    es = close[0]
    emf = close[0]
    ems = close[0]
    warmup = min(k_mult * L_s, n // 4)

    for t in range(1, n):
        c = close[t]
        ef = af * c + (1.0 - af) * ef
        es = as_ * c + (1.0 - as_) * es
        emf = amf * c + (1.0 - amf) * emf
        ems = ams * c + (1.0 - ams) * ems

        if t < warmup or atr[t] <= 1e-12:
            continue

        t_fast = ef - es
        t_macro = emf - ems
        if (t_fast > 0.0 and t_macro > 0.0) or (t_fast < 0.0 and t_macro < 0.0):
            if abs(t_fast) / atr[t] >= eta:
                sig[t] = 1.0 if t_fast > 0.0 else -1.0

    return sig, sl_dist


class Model10MTFCascade(DirectAlphaModel):
    model_id: str = "MODEL_10"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L_f": 8, "L_s": 24, "k_mult": 4, "eta": 0.30, "atr_sl_mult": 2.5}
        super().__init__({**defaults, **(params or {})})
        self.is_atr_median_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        h = is_bars["high"].to_numpy(dtype=np.float64)
        l = is_bars["low"].to_numpy(dtype=np.float64)
        c = is_bars["close"].to_numpy(dtype=np.float64)
        _, sl_d = _mtf_cascade_numba(
            h, l, c, int(self.params["L_f"]), int(self.params["L_s"]),
            int(self.params["k_mult"]), float(self.params["eta"]), float(self.params["atr_sl_mult"]),
        )
        self.is_atr_median_ = float(np.median(sl_d)) if len(sl_d) else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        sig, sl_d = _mtf_cascade_numba(
            h, l, c, int(self.params["L_f"]), int(self.params["L_s"]),
            int(self.params["k_mult"]), float(self.params["eta"]), float(self.params["atr_sl_mult"]),
        )
        return sig, sl_d, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model10MTFCascade(params=params)
