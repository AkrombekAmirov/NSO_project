"""MODEL 03 — Volatility-Scaled Multi-Horizon TSMOM Ensemble.

Conforms strictly to Carbon Stage 1 Engine contracts:
- Inherits `DirectAlphaModel` (`ModelRole.DIRECT_ALPHA`), `model_id = "MODEL_03"`.
- Estimates In-Sample volatility diagnostics strictly inside `_fit_impl(is_bars)`.
- Computes causal EWMA return volatility and multi-horizon TSMOM ensemble in Numba `@njit`.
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
class TSMOMFitStats:
    """In-Sample TSMOM diagnostics estimated strictly on is_bars."""

    ewma_vol_median_is: float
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
def _compute_tsmom_ensemble_numba(
    log_close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    horizons: np.ndarray,
    ewma_span: int,
    theta: float,
    c_scale: float,
    atr_period: int,
    atr_sl_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal Volatility-Scaled Multi-Horizon TSMOM Ensemble at Close(t)."""
    n = len(log_close)
    signals = np.zeros(n, dtype=np.float64)
    ewma_vol = np.zeros(n, dtype=np.float64)
    atr = _compute_causal_atr_numba(high, low, close, atr_period)
    sl_dist = atr * atr_sl_mult

    if n < 2 or len(horizons) == 0:
        return signals, sl_dist, ewma_vol

    lam = 2.0 / float(ewma_span + 1)
    one_m_lam = 1.0 - lam
    max_h = 0
    for j in range(len(horizons)):
        if horizons[j] > max_h:
            max_h = horizons[j]

    # Causal EWMA variance of 1-bar log returns
    r1 = log_close[1] - log_close[0]
    ewma_var = r1 * r1
    ewma_vol[0] = abs(r1)
    ewma_vol[1] = math.sqrt(max(ewma_var, 1e-18))

    inv_k_count = 1.0 / float(len(horizons))

    for t in range(1, n):
        if t > 1:
            rt = log_close[t] - log_close[t - 1]
            ewma_var = one_m_lam * ewma_var + lam * (rt * rt)
            ewma_vol[t] = math.sqrt(max(ewma_var, 1e-18))

        if t < max_h or t < ewma_span:
            signals[t] = 0.0
            continue

        sig_vol = ewma_vol[t]
        if sig_vol <= 1e-12:
            signals[t] = 0.0
            continue

        s_sum = 0.0
        for j in range(len(horizons)):
            k = horizons[j]
            ret_k = log_close[t] - log_close[t - k]
            m_tk = ret_k / (sig_vol * math.sqrt(float(k)))
            s_sum += math.tanh(m_tk / c_scale)

        s_avg = s_sum * inv_k_count
        if s_avg >= theta:
            signals[t] = 1.0
        elif s_avg <= -theta:
            signals[t] = -1.0
        else:
            signals[t] = 0.0

    return signals, sl_dist, ewma_vol


class Model03TSMOMEnsemble(DirectAlphaModel):
    """MODEL 03: Volatility-Scaled Multi-Horizon TSMOM Ensemble."""

    model_id: str = "MODEL_03"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "horizons": [12, 48, 120],
            "ewma_span": 30,
            "theta": 0.25,
            "c": 1.5,
            "atr_period": 14,
            "atr_sl_mult": 2.5,
        }
        merged = {**defaults, **(params or {})}
        super().__init__(merged)
        self.is_tsmom_stats_: TSMOMFitStats | None = None

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        """Estimate In-Sample volatility diagnostics strictly on is_bars."""
        close = np.ascontiguousarray(is_bars["close"].to_numpy(dtype=np.float64))
        high = np.ascontiguousarray(is_bars["high"].to_numpy(dtype=np.float64))
        low = np.ascontiguousarray(is_bars["low"].to_numpy(dtype=np.float64))
        log_close = np.log(np.maximum(close, 1e-12))
        horizons_arr = np.asarray(self.params["horizons"], dtype=np.int64)

        _, _, ewma_vol = _compute_tsmom_ensemble_numba(
            log_close=log_close,
            high=high,
            low=low,
            close=close,
            horizons=horizons_arr,
            ewma_span=int(self.params["ewma_span"]),
            theta=float(self.params["theta"]),
            c_scale=float(self.params["c"]),
            atr_period=int(self.params["atr_period"]),
            atr_sl_mult=float(self.params["atr_sl_mult"]),
        )
        atr = _compute_causal_atr_numba(high, low, close, int(self.params["atr_period"]))
        self.is_tsmom_stats_ = TSMOMFitStats(
            ewma_vol_median_is=float(np.median(ewma_vol)) if len(ewma_vol) > 0 else 0.0,
            atr_median_is=float(np.median(atr)) if len(atr) > 0 else 0.0,
        )

    def compute_signal_close(
        self, bars: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute causal Multi-Horizon TSMOM signal and ATR stop-loss distance at Close(t)."""
        close = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        high = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        low = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        log_close = np.log(np.maximum(close, 1e-12))
        horizons_arr = np.asarray(self.params["horizons"], dtype=np.int64)

        sig, sl_dist, _ = _compute_tsmom_ensemble_numba(
            log_close=log_close,
            high=high,
            low=low,
            close=close,
            horizons=horizons_arr,
            ewma_span=int(self.params["ewma_span"]),
            theta=float(self.params["theta"]),
            c_scale=float(self.params["c"]),
            atr_period=int(self.params["atr_period"]),
            atr_sl_mult=float(self.params["atr_sl_mult"]),
        )
        return sig, sl_dist, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    """Factory function required by `src/cli/run_single_model.py`."""
    return Model03TSMOMEnsemble(params=params)
