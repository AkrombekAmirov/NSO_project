"""MODEL 06 — Session-Anchored Tick-VWAP Deviation Reversion."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _session_vwap_reversion_numba(
    day_ids: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    z_in: float,
    b_min: int,
    sl_sigma: float,
    tp_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    sl_dist = np.zeros(n, dtype=np.float64)
    tp_dist = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sig, sl_dist, tp_dist

    cur_day = day_ids[0]
    bars_in_sess = 0
    sum_v = 0.0
    sum_pv = 0.0
    sum_p2v = 0.0

    for t in range(n):
        if day_ids[t] != cur_day:
            cur_day = day_ids[t]
            bars_in_sess = 0
            sum_v = 0.0
            sum_pv = 0.0
            sum_p2v = 0.0

        bars_in_sess += 1
        p_t = (high[t] + low[t] + close[t]) / 3.0
        v_t = max(volume[t], 1.0)
        sum_v += v_t
        sum_pv += p_t * v_t
        sum_p2v += p_t * p_t * v_t

        vwap = sum_pv / sum_v
        var_vwap = max((sum_p2v / sum_v) - vwap * vwap, 0.0)
        sig_vwap = math.sqrt(var_vwap)

        if sig_vwap > 1e-12 and bars_in_sess >= b_min:
            z = (close[t] - vwap) / sig_vwap
            sl_dist[t] = sig_vwap * sl_sigma
            tp_dist[t] = sig_vwap * tp_sigma
            if z >= z_in:
                sig[t] = -1.0
            elif z <= -z_in:
                sig[t] = 1.0

    return sig, sl_dist, tp_dist


class Model06SessionVWAP(DirectAlphaModel):
    model_id: str = "MODEL_06"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"z_in": 2.0, "b_min": 4, "sl_sigma": 2.0, "tp_sigma": 2.0}
        super().__init__({**defaults, **(params or {})})
        self.is_vol_median_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        self.is_vol_median_ = float(np.median(is_bars["tick_volume"].to_numpy(dtype=np.float64)))

    def compute_signal_close(self, bars: pd.DataFrame):
        times = pd.to_datetime(bars["time"], utc=True)
        day_ids = np.ascontiguousarray(times.dt.floor("D").astype(np.int64).to_numpy())
        h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        l = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        v = np.ascontiguousarray(bars["tick_volume"].to_numpy(dtype=np.float64))
        return _session_vwap_reversion_numba(
            day_ids, h, l, c, v,
            float(self.params["z_in"]), int(self.params["b_min"]),
            float(self.params["sl_sigma"]), float(self.params["tp_sigma"]),
        )


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model06SessionVWAP(params=params)
