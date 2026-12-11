"""ALPHA_04: Multi-Horizon CVD Divergence & VWAP Mean-Reversion (`src/alphas/alpha_04.py`)."""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_robust_zscore, rolling_sum


class Alpha04CVDDivergenceVWAP(BaseOrderFlowAlpha):
    """Fades price-vs-flow divergence and VWAP extension gated against macro trend acceleration.

    Strictly NEVER reads raw cumulative `cvd` (`X[..., 4]`).
    """

    alpha_id = "ALPHA_04"
    name = "ALPHA_04_CVD_DIVERGENCE_VWAP"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.tau_4: float = float(self.params.get("tau_4", 0.45))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        eps = 1e-6
        ret1 = X[..., 0]
        cvd15 = X[..., 5]
        cvd_z240 = X[..., 9]
        vwap_bps = X[..., 13]
        rv15 = X[..., 16]

        ret_15_norm = rolling_sum(ret1, window=15) / (rv15 + eps)
        cvd15_z = causal_robust_zscore(cvd15, window=60, eps=eps)
        div_score = cvd15_z - ret_15_norm

        ext_vwap = -vwap_bps / (10_000.0 * (rv15 / math.sqrt(15.0) + eps))
        anti_trend = torch.exp(-0.5 * (F.relu(cvd_z240.abs() - 1.5) ** 2))

        raw_2d = torch.tanh(anti_trend * (0.55 * (div_score / 2.0) + 0.45 * torch.tanh(ext_vwap / 2.5)))
        raw_score = raw_2d.unsqueeze(-1).contiguous()
        signal = self._discretize(raw_2d, self.tau_4)
        aux_features = torch.stack([div_score, ext_vwap, anti_trend], dim=-1).contiguous()
        return AlphaOutput(raw_score=raw_score, signal=signal, aux_features=aux_features)
