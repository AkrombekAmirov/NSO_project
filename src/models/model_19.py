"""MODEL 19 — Asymmetric GJR-GARCH(1,1) Conditional Volatility Engine."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import VolatilityRiskModel


@njit(cache=True)
def _gjr_garch_filter_numba(
    rets: np.ndarray,
    close: np.ndarray,
    mu_is: float,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    init_var: float,
    vol_floor: float,
) -> np.ndarray:
    """Causal 1-step-ahead GJR-GARCH(1,1) volatility forecast in price units at Close(t)."""
    n = len(rets)
    sigma_price = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sigma_price

    h = max(init_var, vol_floor * vol_floor)
    for t in range(n):
        eps = rets[t] - mu_is
        ind = 1.0 if eps < 0.0 else 0.0
        h = omega + (alpha + gamma * ind) * (eps * eps) + beta * h
        sig_r = max(math.sqrt(max(h, 1e-18)), vol_floor)
        sigma_price[t] = close[t] * sig_r
    return sigma_price


class Model19GJRGarch(VolatilityRiskModel):
    model_id: str = "MODEL_19"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"vol_floor_bps": 2.0, "sl_sigma_mult": 2.0}
        super().__init__({**defaults, **(params or {})})
        self._mu_is: float = 0.0
        self._omega: float = 1e-7
        self._alpha: float = 0.05
        self._gamma: float = 0.06
        self._beta: float = 0.88
        self._init_var: float = 1e-5

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        c = np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.diff(np.log(c))
        if len(rets) < 20:
            return
        self._mu_is = float(np.mean(rets))
        var_is = max(float(np.var(rets, ddof=1)), 1e-12)
        self._init_var = var_is
        # Variance-targeting stationary GJR-GARCH(1,1): alpha + 0.5*gamma + beta < 1
        self._alpha = 0.05
        self._gamma = 0.06
        self._beta = 0.88
        persistence = self._alpha + 0.5 * self._gamma + self._beta
        self._omega = max(var_is * (1.0 - persistence), 1e-12)

    def forecast_volatility_close(self, bars: pd.DataFrame) -> np.ndarray:
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        log_c = np.log(np.maximum(c, 1e-12))
        rets = np.ascontiguousarray(np.diff(log_c, prepend=log_c[0]))
        vol_floor = float(self.params["vol_floor_bps"]) * 1e-4
        return _gjr_garch_filter_numba(
            rets, c, self._mu_is, self._omega, self._alpha, self._gamma,
            self._beta, self._init_var, vol_floor,
        )


def build_model(params: dict[str, Any]) -> VolatilityRiskModel:
    return Model19GJRGarch(params=params)
