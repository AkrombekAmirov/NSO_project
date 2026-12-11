"""MODEL 02 — Kalman Filter Dynamic State-Space Trend & Slope Alpha.

Conforms strictly to Carbon Stage 1 Engine contracts:
- Inherits `DirectAlphaModel` (`ModelRole.DIRECT_ALPHA`), `model_id = "MODEL_02"`.
- Estimates In-Sample state-space diagnostics strictly inside `_fit_impl(is_bars)`.
- Forward-only 2-D local linear trend Kalman Filter in Numba `@njit` (NO RTS backward smoother).
- Exports `build_model(params)` for `src/cli/run_single_model.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import DirectAlphaModel


@dataclass(frozen=True)
class KalmanFitStats:
    """In-Sample diagnostics estimated strictly on is_bars."""

    log_ret_std_is: float
    final_slope_z_is: float
    atr_median_is: float


@njit(cache=True)
def _compute_causal_atr_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int,
) -> np.ndarray:
    """Causal Wilder/EMA Average True Range at Close(t)."""
    n = len(close)
    atr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return atr

    alpha = 1.0 / float(max(period, 1))
    atr[0] = max(high[0] - low[0], 0.0)
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr = max(hl, max(hc, lc))
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr
    return atr


@njit(cache=True)
def _kalman_filter_2d_numba(
    log_close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    q_level: float,
    q_slope: float,
    r_obs: float,
    z_min: float,
    kappa: float,
    warmup_bars: int,
    atr_period: int,
    atr_sl_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-only 2-D local linear trend Kalman Filter (level, slope) at Close(t)."""
    n = len(log_close)
    signals = np.zeros(n, dtype=np.float64)
    z_slopes = np.zeros(n, dtype=np.float64)
    atr = _compute_causal_atr_numba(high, low, close, atr_period)
    sl_dist = atr * atr_sl_mult

    if n == 0:
        return signals, sl_dist, z_slopes

    # State x = [level, slope]^T initialized causally at bar 0
    x0 = log_close[0]
    x1 = 0.0

    # Prior covariance P = [[p00, p01], [p10, p11]]
    p00 = 1.0
    p01 = 0.0
    p10 = 0.0
    p11 = 0.1

    for t in range(n):
        if t > 0:
            # Predict: x_{t|t-1} = F x_{t-1|t-1}, F = [[1, 1], [0, 1]]
            x0_pred = x0 + x1
            x1_pred = x1

            # P_{t|t-1} = F P_{t-1|t-1} F^T + Q
            # F P = [[p00 + p10, p01 + p11], [p10, p11]]
            # (F P) F^T = [[p00 + p10 + p01 + p11, p01 + p11], [p10 + p11, p11]]
            pp00 = p00 + p10 + p01 + p11 + q_level
            pp01 = p01 + p11
            pp10 = p10 + p11
            pp11 = p11 + q_slope
        else:
            x0_pred = x0
            x1_pred = x1
            pp00 = p00 + q_level
            pp01 = p01
            pp10 = p10
            pp11 = p11 + q_slope

        # Update with observation y_t = log_close[t], H = [1, 0]
        innov = log_close[t] - x0_pred
        s_innov = pp00 + r_obs
        if s_innov <= 1e-18:
            s_innov = 1e-18

        k0 = pp00 / s_innov
        k1 = pp10 / s_innov

        x0 = x0_pred + k0 * innov
        x1 = x1_pred + k1 * innov

        # P_{t|t} = (I - K H) P_{t|t-1}
        np00 = (1.0 - k0) * pp00
        np01 = (1.0 - k0) * pp01
        np10 = pp10 - k1 * pp00
        np11 = pp11 - k1 * pp01

        # Enforce numerical symmetry and positive variance floor
        sym_off = 0.5 * (np01 + np10)
        p00 = max(np00, 1e-18)
        p01 = sym_off
        p10 = sym_off
        p11 = max(np11, 1e-18)

        z_slope = x1 / math.sqrt(p11)
        z_slopes[t] = z_slope

        if t >= warmup_bars and abs(z_slope) >= z_min:
            raw = z_slope / kappa
            if raw > 1.0:
                raw = 1.0
            elif raw < -1.0:
                raw = -1.0
            signals[t] = raw
        else:
            signals[t] = 0.0

    return signals, sl_dist, z_slopes


class Model02KalmanFilter(DirectAlphaModel):
    """MODEL 02: Kalman Filter Dynamic State-Space Trend & Slope Alpha."""

    model_id: str = "MODEL_02"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "q_level": 1e-4,
            "q_slope": 1e-5,
            "r_obs": 1e-3,
            "z_min": 1.5,
            "kappa": 3.0,
            "warmup_bars": 20,
            "atr_period": 14,
            "atr_sl_mult": 2.5,
        }
        merged = {**defaults, **(params or {})}
        super().__init__(merged)
        self.is_kalman_stats_: KalmanFitStats | None = None
        self._is_var_scale: float = 1.0

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        """Estimate In-Sample innovation variance scale strictly on is_bars."""
        close = np.ascontiguousarray(is_bars["close"].to_numpy(dtype=np.float64))
        high = np.ascontiguousarray(is_bars["high"].to_numpy(dtype=np.float64))
        low = np.ascontiguousarray(is_bars["low"].to_numpy(dtype=np.float64))
        log_close = np.log(np.maximum(close, 1e-12))

        log_rets = np.diff(log_close)
        ret_std = float(np.std(log_rets, ddof=1)) if len(log_rets) > 1 else 0.0
        ret_var = ret_std * ret_std
        base_r = max(float(self.params["r_obs"]), 1e-12)
        self._is_var_scale = max(ret_var / base_r, 1e-6) if ret_var > 0.0 else 1.0

        _, _, z_slopes = _kalman_filter_2d_numba(
            log_close=log_close,
            high=high,
            low=low,
            close=close,
            q_level=float(self.params["q_level"]) * self._is_var_scale,
            q_slope=float(self.params["q_slope"]) * self._is_var_scale,
            r_obs=float(self.params["r_obs"]) * self._is_var_scale,
            z_min=float(self.params["z_min"]),
            kappa=float(self.params["kappa"]),
            warmup_bars=int(self.params["warmup_bars"]),
            atr_period=int(self.params["atr_period"]),
            atr_sl_mult=float(self.params["atr_sl_mult"]),
        )
        atr = _compute_causal_atr_numba(high, low, close, int(self.params["atr_period"]))
        self.is_kalman_stats_ = KalmanFitStats(
            log_ret_std_is=ret_std,
            final_slope_z_is=float(z_slopes[-1]) if len(z_slopes) > 0 else 0.0,
            atr_median_is=float(np.median(atr)) if len(atr) > 0 else 0.0,
        )

    def compute_signal_close(
        self, bars: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute causal Kalman slope signal and ATR stop-loss distance at Close(t)."""
        close = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        high = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        low = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        log_close = np.log(np.maximum(close, 1e-12))

        sig, sl_dist, _ = _kalman_filter_2d_numba(
            log_close=log_close,
            high=high,
            low=low,
            close=close,
            q_level=float(self.params["q_level"]) * self._is_var_scale,
            q_slope=float(self.params["q_slope"]) * self._is_var_scale,
            r_obs=float(self.params["r_obs"]) * self._is_var_scale,
            z_min=float(self.params["z_min"]),
            kappa=float(self.params["kappa"]),
            warmup_bars=int(self.params["warmup_bars"]),
            atr_period=int(self.params["atr_period"]),
            atr_sl_mult=float(self.params["atr_sl_mult"]),
        )
        return sig, sl_dist, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    """Factory function required by `src/cli/run_single_model.py`."""
    return Model02KalmanFilter(params=params)
