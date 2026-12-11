"""MODEL 14 — Causal 2-State Hamilton Markov Volatility Filter (Forward-Only, NO Kim Smoother)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import FilterOverlayModel


@njit(cache=True)
def _hamilton_forward_filter_numba(
    rets: np.ndarray,
    mu0: float,
    mu1: float,
    var0: float,
    var1: float,
    p00: float,
    p11: float,
    p_min: float,
    continuous_gate: bool,
) -> np.ndarray:
    """Strictly causal forward Hamilton recursion (State 0 = low-vol, State 1 = high-vol)."""
    n = len(rets)
    gate = np.zeros(n, dtype=np.float64)
    if n == 0:
        return gate

    p01 = 1.0 - p00
    p10 = 1.0 - p11
    xi0 = 0.5
    xi1 = 0.5
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    s0 = math.sqrt(max(var0, 1e-16))
    s1 = math.sqrt(max(var1, 1e-16))

    for t in range(n):
        # Predict step: xi_{t|t-1} = P^T xi_{t-1|t-1}
        pred0 = p00 * xi0 + p10 * xi1
        pred1 = p01 * xi0 + p11 * xi1

        r = rets[t]
        z0 = (r - mu0) / s0
        z1 = (r - mu1) / s1
        eta0 = (inv_sqrt_2pi / s0) * math.exp(-0.5 * min(z0 * z0, 50.0))
        eta1 = (inv_sqrt_2pi / s1) * math.exp(-0.5 * min(z1 * z1, 50.0))

        u0 = pred0 * eta0
        u1 = pred1 * eta1
        denom = u0 + u1
        if denom > 1e-30:
            xi0 = u0 / denom
            xi1 = u1 / denom
        else:
            xi0 = 0.5
            xi1 = 0.5

        if continuous_gate:
            gate[t] = xi0
        else:
            gate[t] = 1.0 if xi0 >= p_min else 0.0

    return gate


class Model14HamiltonFilter(FilterOverlayModel):
    model_id: str = "MODEL_14"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"p_min": 0.55, "continuous_gate": True}
        super().__init__({**defaults, **(params or {})})
        self._theta: tuple[float, float, float, float, float, float] = (
            0.0, 0.0, 1e-6, 1e-5, 0.95, 0.90
        )

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        c = np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.diff(np.log(c))
        if len(rets) < 20:
            return
        # Causal IS split into calm (|r| <= median) vs turbulent (|r| > median) + empirical persistence
        med_abs = float(np.median(np.abs(rets)))
        low_mask = np.abs(rets) <= med_abs
        high_mask = ~low_mask

        mu0 = float(np.mean(rets[low_mask])) if low_mask.any() else 0.0
        mu1 = float(np.mean(rets[high_mask])) if high_mask.any() else 0.0
        var0 = float(np.var(rets[low_mask])) if low_mask.any() else 1e-7
        var1 = float(np.var(rets[high_mask])) if high_mask.any() else 1e-5
        var0 = max(var0, 1e-12)
        var1 = max(var1, var0 * 2.0)

        # Estimate empirical Markov persistence p00, p11 on IS regimes
        states = high_mask.astype(np.int64)
        c00 = int(np.sum((states[:-1] == 0) & (states[1:] == 0)))
        c0 = int(np.sum(states[:-1] == 0))
        c11 = int(np.sum((states[:-1] == 1) & (states[1:] == 1)))
        c1 = int(np.sum(states[:-1] == 1))
        p00 = float(np.clip(c00 / max(c0, 1), 0.55, 0.99))
        p11 = float(np.clip(c11 / max(c1, 1), 0.55, 0.99))
        self._theta = (mu0, mu1, var0, var1, p00, p11)

    def compute_gate_close(self, bars: pd.DataFrame) -> np.ndarray:
        c = np.maximum(bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.ascontiguousarray(np.diff(np.log(c), prepend=np.log(c[0])))
        mu0, mu1, var0, var1, p00, p11 = self._theta
        return _hamilton_forward_filter_numba(
            rets, mu0, mu1, var0, var1, p00, p11,
            float(self.params["p_min"]), bool(self.params["continuous_gate"]),
        )


def build_model(params: dict[str, Any]) -> FilterOverlayModel:
    return Model14HamiltonFilter(params=params)
