"""MODEL 13 — Kaufman Efficiency Ratio & Shannon Entropy Noise Gate."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from engine.hardware import njit
from engine.signal_engine import FilterOverlayModel


@njit(cache=True)
def _kaufman_entropy_gate_numba(
    close: np.ndarray,
    log_rets: np.ndarray,
    bin_edges: np.ndarray,
    L: int,
    er_min: float,
    h_max: float,
) -> np.ndarray:
    n = len(close)
    gate = np.zeros(n, dtype=np.float64)
    n_bins = len(bin_edges) + 1
    if n <= L or L < 5 or n_bins < 2:
        return gate

    abs_diff = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        abs_diff[t] = abs(close[t] - close[t - 1])

    ln_b = math.log(float(n_bins))
    fl = float(L)

    for t in range(L, n):
        net_move = abs(close[t] - close[t - L])
        path_len = 0.0
        counts = np.zeros(n_bins, dtype=np.float64)
        for i in range(t - L + 1, t + 1):
            path_len += abs_diff[i]
            val = log_rets[i]
            b_idx = 0
            while b_idx < len(bin_edges) and val > bin_edges[b_idx]:
                b_idx += 1
            counts[b_idx] += 1.0

        er = (net_move / path_len) if path_len > 1e-12 else 0.0
        ent = 0.0
        for b in range(n_bins):
            p = counts[b] / fl
            if p > 1e-12:
                ent -= p * math.log(p)
        norm_ent = ent / ln_b

        if er >= er_min and norm_ent <= h_max:
            gate[t] = 1.0

    return gate


class Model13EfficiencyEntropyGate(FilterOverlayModel):
    model_id: str = "MODEL_13"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"L": 20, "B": 5, "er_min": 0.20, "h_max": 0.95}
        super().__init__({**defaults, **(params or {})})
        self._bin_edges: np.ndarray = np.array([-0.002, -0.0005, 0.0005, 0.002], dtype=np.float64)

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        c = np.maximum(is_bars["close"].to_numpy(dtype=np.float64), 1e-12)
        rets = np.diff(np.log(c))
        n_bins = max(int(self.params["B"]), 2)
        if len(rets) >= n_bins * 2:
            qs = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
            self._bin_edges = np.ascontiguousarray(np.percentile(rets, qs), dtype=np.float64)

    def compute_gate_close(self, bars: pd.DataFrame) -> np.ndarray:
        c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
        log_c = np.log(np.maximum(c, 1e-12))
        rets = np.ascontiguousarray(np.diff(log_c, prepend=log_c[0]))
        return _kaufman_entropy_gate_numba(
            c, rets, self._bin_edges, int(self.params["L"]),
            float(self.params["er_min"]), float(self.params["h_max"]),
        )


def build_model(params: dict[str, Any]) -> FilterOverlayModel:
    return Model13EfficiencyEntropyGate(params=params)
