"""MODEL 01 — Ornstein-Uhlenbeck (OU) Exact Discrete AR(1) Mean Reversion Alpha.

Conforms strictly to Carbon Stage 1 Engine contracts:
- Inherits `DirectAlphaModel` (`ModelRole.DIRECT_ALPHA`), `model_id = "MODEL_01"`.
- Estimates global/IS OU parameters strictly inside `_fit_impl(is_bars)`.
- Computes causal rolling AR(1) OU signals at `Close(t)` using Numba `@njit` (O(N) sliding sums).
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
class OUFitStats:
    """In-Sample Ornstein-Uhlenbeck parameter diagnostics estimated strictly on is_bars."""

    b_is: float
    a_is: float
    theta_is: float
    mu_is: float
    sigma_eps_is: float
    sigma_eq_is: float
    half_life_is: float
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
    tr0 = max(high[0] - low[0], 0.0)
    atr[0] = tr0
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr = max(hl, max(hc, lc))
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr
    return atr


@njit(cache=True)
def _ou_ar1_fit_slice_numba(y: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    """Fit exact discrete AR(1) OU regression y_i = a + b*y_{i-1} + eps_i on a 1D log-price slice."""
    m = len(y)
    if m < 5:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e9

    n_pairs = m - 1
    sx = 0.0
    sy = 0.0
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for i in range(1, m):
        x_val = y[i - 1]
        y_val = y[i]
        sx += x_val
        sy += y_val
        sxx += x_val * x_val
        syy += y_val * y_val
        sxy += x_val * y_val

    fn = float(n_pairs)
    mean_x = sx / fn
    mean_y = sy / fn
    var_x = sxx - fn * mean_x * mean_x
    cov_xy = sxy - fn * mean_x * mean_y

    if var_x <= 1e-18:
        return 0.0, mean_y, 0.0, mean_y, 0.0, 0.0, 1e9

    b = cov_xy / var_x
    a = mean_y - b * mean_x

    # Residual sum of squares: sum((y_i - a - b*x_i)^2)
    rss = 0.0
    for i in range(1, m):
        res = y[i] - a - b * y[i - 1]
        rss += res * res

    dof = float(max(n_pairs - 2, 1))
    sigma_eps = math.sqrt(max(rss, 0.0) / dof)

    if 0.0 < b < 1.0:
        theta = -math.log(b)
        half_life = math.log(2.0) / theta
        mu = a / (1.0 - b)
        sigma_eq = sigma_eps / math.sqrt(max(1.0 - b * b, 1e-18))
    else:
        theta = 0.0
        half_life = 1e9
        mu = mean_y
        sigma_eq = 0.0

    return b, a, theta, mu, sigma_eps, sigma_eq, half_life


@njit(cache=True)
def _compute_ou_signals_numba(
    log_close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int,
    z_entry: float,
    z_exit: float,
    tau_max: float,
    atr_period: int,
    atr_sl_mult: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal O(N) sliding-window OU AR(1) signal generator at Close(t)."""
    n = len(log_close)
    signals = np.zeros(n, dtype=np.float64)
    atr = _compute_causal_atr_numba(high, low, close, atr_period)
    sl_dist = atr * atr_sl_mult

    if n <= window + 1 or window < 5:
        return signals, sl_dist

    # Maintain exact O(1)-update sliding sums over L transitions (x_i = y_{i-1}, y_i = y_i)
    # for i in [t - window + 1, t], requiring t >= window.
    sx = 0.0
    sy = 0.0
    sxx = 0.0
    syy = 0.0
    sxy = 0.0

    inv_l = 1.0 / float(window)
    inv_dof = 1.0 / float(max(window - 2, 1))
    ln2 = math.log(2.0)
    state = 0.0

    for t in range(1, n):
        x_new = log_close[t - 1]
        y_new = log_close[t]
        sx += x_new
        sy += y_new
        sxx += x_new * x_new
        syy += y_new * y_new
        sxy += x_new * y_new

        if t > window:
            old_idx = t - window
            x_old = log_close[old_idx - 1]
            y_old = log_close[old_idx]
            sx -= x_old
            sy -= y_old
            sxx -= x_old * x_old
            syy -= y_old * y_old
            sxy -= x_old * y_old

        if t < window:
            signals[t] = 0.0
            continue

        mean_x = sx * inv_l
        mean_y = sy * inv_l
        var_x = sxx - float(window) * mean_x * mean_x
        cov_xy = sxy - float(window) * mean_x * mean_y

        if var_x <= 1e-18:
            state = 0.0
            signals[t] = 0.0
            continue

        b = cov_xy / var_x
        if not (0.0 < b < 1.0):
            state = 0.0
            signals[t] = 0.0
            continue

        half_life = -ln2 / math.log(b)
        if half_life > tau_max:
            state = 0.0
            signals[t] = 0.0
            continue

        a = mean_y - b * mean_x
        mu = a / (1.0 - b)

        # Algebraic RSS = sum(y^2) - a*sum(y) - b*sum(x*y)
        rss = syy - a * sy - b * sxy
        if rss < 0.0:
            rss = 0.0
        sigma_eps = math.sqrt(rss * inv_dof)
        sigma_eq = sigma_eps / math.sqrt(max(1.0 - b * b, 1e-18))

        if sigma_eq <= 1e-12:
            state = 0.0
            signals[t] = 0.0
            continue

        z = (y_new - mu) / sigma_eq

        # Causal hysteresis state machine
        if state == 0.0:
            if z >= z_entry:
                state = -1.0
            elif z <= -z_entry:
                state = 1.0
        elif state > 0.0:
            if z >= -z_exit:
                state = -1.0 if z >= z_entry else 0.0
        else:  # state < 0.0
            if z <= z_exit:
                state = 1.0 if z <= -z_entry else 0.0

        signals[t] = state

    return signals, sl_dist


class Model01OrnsteinUhlenbeck(DirectAlphaModel):
    """MODEL 01: Ornstein-Uhlenbeck (OU) Exact Discrete AR(1) Mean Reversion."""

    model_id: str = "MODEL_01"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "L": 120,
            "z_entry": 2.25,
            "z_exit": 0.25,
            "tau_max": 50.0,
            "atr_period": 14,
            "atr_sl_mult": 2.5,
        }
        merged = {**defaults, **(params or {})}
        super().__init__(merged)
        self.is_ou_stats_: OUFitStats | None = None

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        """Estimate In-Sample OU parameters strictly on is_bars."""
        close = is_bars["close"].to_numpy(dtype=np.float64)
        high = is_bars["high"].to_numpy(dtype=np.float64)
        low = is_bars["low"].to_numpy(dtype=np.float64)

        log_close = np.log(np.maximum(close, 1e-12))
        b, a, theta, mu, sigma_eps, sigma_eq, half_life = _ou_ar1_fit_slice_numba(log_close)
        atr = _compute_causal_atr_numba(high, low, close, int(self.params["atr_period"]))
        atr_med = float(np.median(atr)) if len(atr) > 0 else 0.0

        self.is_ou_stats_ = OUFitStats(
            b_is=float(b),
            a_is=float(a),
            theta_is=float(theta),
            mu_is=float(mu),
            sigma_eps_is=float(sigma_eps),
            sigma_eq_is=float(sigma_eq),
            half_life_is=float(half_life),
            atr_median_is=atr_med,
        )

    def compute_signal_close(
        self, bars: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute causal OU mean-reversion signal and ATR stop-loss distance at Close(t)."""
        close = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        high = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        low = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        log_close = np.log(np.maximum(close, 1e-12))

        sig, sl_dist = _compute_ou_signals_numba(
            log_close=log_close,
            high=high,
            low=low,
            close=close,
            window=int(self.params["L"]),
            z_entry=float(self.params["z_entry"]),
            z_exit=float(self.params["z_exit"]),
            tau_max=float(self.params["tau_max"]),
            atr_period=int(self.params["atr_period"]),
            atr_sl_mult=float(self.params["atr_sl_mult"]),
        )
        return sig, sl_dist, None


def build_model(params: dict[str, Any]) -> DirectAlphaModel:
    """Factory function required by `src/cli/run_single_model.py`."""
    return Model01OrnsteinUhlenbeck(params=params)
