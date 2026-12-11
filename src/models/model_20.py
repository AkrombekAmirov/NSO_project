"""MODEL 20 — Yang-Zhang OHLC Range-Based HAR-RV Volatility Forecaster."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import VolatilityRiskModel


@njit(cache=True)
def _yang_zhang_var_numba(
    open_px: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int,
) -> np.ndarray:
    """Causal rolling Yang-Zhang variance series."""
    n = len(close)
    yz_var = np.full(n, 1e-8, dtype=np.float64)
    if n < 2 or window < 2:
        return yz_var

    o = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    rs = np.zeros(n, dtype=np.float64)

    for t in range(n):
        op = max(open_px[t], 1e-12)
        hi = max(high[t], op)
        lo = min(max(low[t], 1e-12), op)
        cl = max(close[t], 1e-12)
        prev_cl = max(close[t - 1], 1e-12) if t > 0 else op

        o[t] = math.log(op / prev_cl)
        c[t] = math.log(cl / op)
        rs[t] = math.log(hi / cl) * math.log(hi / op) + math.log(lo / cl) * math.log(lo / op)

    fw = float(window)
    k = 0.34 / (1.34 + (fw + 1.0) / max(fw - 1.0, 1.0))

    for t in range(window - 1, n):
        so = 0.0
        so2 = 0.0
        sc = 0.0
        sc2 = 0.0
        srs = 0.0
        for i in range(t - window + 1, t + 1):
            so += o[i]
            so2 += o[i] * o[i]
            sc += c[i]
            sc2 += c[i] * c[i]
            srs += rs[i]
        var_o = max((so2 - (so * so) / fw) / float(window - 1), 0.0)
        var_c = max((sc2 - (sc * sc) / fw) / float(window - 1), 0.0)
        mean_rs = max(srs / fw, 0.0)
        yz_var[t] = max(var_o + k * var_c + (1.0 - k) * mean_rs, 1e-12)

    return yz_var


@njit(cache=True)
def _har_rv_forecast_numba(
    yz_var: np.ndarray,
    close: np.ndarray,
    h1: int,
    h2: int,
    h3: int,
    b0: float,
    b1: float,
    b2: float,
    b3: float,
) -> np.ndarray:
    n = len(yz_var)
    sigma_price = np.zeros(n, dtype=np.float64)
    log_v = np.log(np.maximum(yz_var, 1e-12))
    for t in range(n):
        v1 = 0.0
        v2 = 0.0
        v3 = 0.0
        c1 = min(h1, t + 1)
        c2 = min(h2, t + 1)
        c3 = min(h3, t + 1)
        for i in range(t - c1 + 1, t + 1):
            v1 += yz_var[i]
        for i in range(t - c2 + 1, t + 1):
            v2 += yz_var[i]
        for i in range(t - c3 + 1, t + 1):
            v3 += yz_var[i]
        lv1 = math.log(max(v1 / float(c1), 1e-12))
        lv2 = math.log(max(v2 / float(c2), 1e-12))
        lv3 = math.log(max(v3 / float(c3), 1e-12))
        pred_lv = b0 + b1 * lv1 + b2 * lv2 + b3 * lv3
        if pred_lv > -2.0:
            pred_lv = -2.0
        elif pred_lv < -25.0:
            pred_lv = -25.0
        sigma_price[t] = close[t] * math.sqrt(math.exp(pred_lv))
    return sigma_price


class Model20YangZhangHAR(VolatilityRiskModel):
    model_id: str = "MODEL_20"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"yz_window": 14, "har_lags": [1, 6, 24]}
        super().__init__({**defaults, **(params or {})})
        self._beta: tuple[float, float, float, float] = (0.0, 0.4, 0.3, 0.2)

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        op = is_bars["open"].to_numpy(dtype=np.float64)
        hi = is_bars["high"].to_numpy(dtype=np.float64)
        lo = is_bars["low"].to_numpy(dtype=np.float64)
        cl = is_bars["close"].to_numpy(dtype=np.float64)
        w = int(self.params["yz_window"])
        h1, h2, h3 = [int(x) for x in self.params["har_lags"]]
        yz = _yang_zhang_var_numba(op, hi, lo, cl, w)
        start = max(w, h3) + 2
        if len(yz) <= start + 10:
            return

        lv1 = np.log(pd.Series(yz).rolling(h1, min_periods=1).mean().to_numpy())
        lv2 = np.log(pd.Series(yz).rolling(h2, min_periods=1).mean().to_numpy())
        lv3 = np.log(pd.Series(yz).rolling(h3, min_periods=1).mean().to_numpy())
        target = np.log(np.maximum(yz[1:], 1e-12))
        X = np.column_stack([np.ones(len(target) - start), lv1[start:-1], lv2[start:-1], lv3[start:-1]])
        y = target[start:]
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        self._beta = (float(beta[0]), float(beta[1]), float(beta[2]), float(beta[3]))

    def forecast_volatility_close(self, bars: pd.DataFrame) -> np.ndarray:
        op = np.ascontiguousarray(bars["open"].to_numpy(dtype=np.float64))
        hi = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
        lo = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
        cl = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        yz = _yang_zhang_var_numba(op, hi, lo, cl, int(self.params["yz_window"]))
        h1, h2, h3 = [int(x) for x in self.params["har_lags"]]
        b0, b1, b2, b3 = self._beta
        return _har_rv_forecast_numba(yz, cl, h1, h2, h3, b0, b1, b2, b3)


def build_model(params: dict[str, Any]) -> VolatilityRiskModel:
    return Model20YangZhangHAR(params=params)
