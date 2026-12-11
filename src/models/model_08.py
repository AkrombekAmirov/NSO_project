"""MODEL 08 — Causal Rolling Quantile Tail-Channel Alpha."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@njit(cache=True)
def _rolling_quantile_channel_numba(
    close: np.ndarray,
    L: int,
    alpha: float,
    mode: int,
    sl_iqr_mult: float,
    rho_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    sl_dist = np.zeros(n, dtype=np.float64)
    if n <= L or L < 10:
        return sig, sl_dist

    for t in range(L, n):
        win = np.sort(close[t - L : t + 1])
        m = len(win)
        q_low = win[int(alpha * (m - 1))]
        q_high = win[int((1.0 - alpha) * (m - 1))]
        q25 = win[int(0.25 * (m - 1))]
        q50 = win[int(0.50 * (m - 1))]
        q75 = win[int(0.75 * (m - 1))]
        iqr = max(q75 - q25, 0.0)
        sl_dist[t] = iqr * sl_iqr_mult

        if mode >= 0:
            if close[t] >= q_high:
                sig[t] = 1.0
            elif close[t] <= q_low:
                sig[t] = -1.0
        else:
            if q50 > 0.0 and (iqr / q50) < rho_max:
                if close[t] >= q_high:
                    sig[t] = -1.0
                elif close[t] <= q_low:
                    sig[t] = 1.0

    return sig, sl_dist


class Model08QuantileChannel(DirectAlphaModel):
    model_id: str = "MODEL_08"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 50, "alpha": 0.05, "mode": 1, "sl_iqr_mult": 2.0, "rho_max": 0.05}
        super().__init__({**defaults, **(params or {})})
        self.is_iqr_median_: float = 0.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        c = is_bars["close"].to_numpy(dtype=np.float64)
        self.is_iqr_median_ = float(np.percentile(c, 75) - np.percentile(c, 25)) if len(c) else 0.0

    def compute_signal_close(self, bars: pd.DataFrame):
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        sig, sl_d = _rolling_quantile_channel_numba(
            c, int(self.params["L"]), float(self.params["alpha"]),
            int(self.params["mode"]), float(self.params["sl_iqr_mult"]), float(self.params["rho_max"]),
        )
        return sig, sl_d, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    return Model08QuantileChannel(params=params)
