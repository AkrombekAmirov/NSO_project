"""ALPHA_01: Absorption & Trapped Liquidity Exhaustion Reversal (`src/alphas/alpha_01.py`)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_gap_ema, causal_robust_zscore


class Alpha01AbsorptionReversal(BaseOrderFlowAlpha):
    """Fades trapped aggressive takers hitting into passive institutional absorption."""

    alpha_id = "ALPHA_01"
    name = "ALPHA_01_ABSORPTION_REVERSAL"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.L_a: int = int(self.params.get("L_a", 60))
        self.lambda_f: float = float(self.params.get("lambda_f", 2.0 / (5.0 + 1.0)))
        self.gamma_imb: float = float(self.params.get("gamma_imb", 0.35))
        self.tau_f: float = float(self.params.get("tau_f", 0.25))
        self.theta_a: float = float(self.params.get("theta_a", 1.25))
        self.delta_r: float = float(self.params.get("delta_r", 0.35))
        self.tau_1: float = float(self.params.get("tau_1", 0.40))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        eps = 1e-6
        ret1 = X[..., 0]
        ofi = X[..., 2]
        imb = X[..., 3]
        abs_sc = X[..., 12]
        vwap_bps = X[..., 13]
        rv15 = X[..., 16]

        a_z = causal_robust_zscore(abs_sc, window=self.L_a, eps=eps)
        f_ema = causal_gap_ema(ofi, lam=self.lambda_f, gap_reset_mask=gap_reset_mask) + (
            self.gamma_imb * causal_gap_ema(imb, lam=self.lambda_f, gap_reset_mask=gap_reset_mask)
        )

        # Price fails to clear level: close dislocated against aggression OR tiny return vs rv_15
        vwap_against = (torch.sign(vwap_bps) != torch.sign(f_ema)) & (f_ema.abs() > eps)
        price_stall = (ret1.abs() / (rv15 + eps)) < self.delta_r
        stall_mask = (vwap_against | price_stall).to(dtype=torch.float32)

        trap_score = -torch.tanh(f_ema / self.tau_f) * F.relu(a_z - self.theta_a) * stall_mask
        raw_2d = torch.tanh(trap_score)

        raw_score = raw_2d.unsqueeze(-1).contiguous()
        signal = self._discretize(raw_2d, self.tau_1)
        aux_features = torch.stack([a_z, f_ema, trap_score], dim=-1).contiguous()
        return AlphaOutput(raw_score=raw_score, signal=signal, aux_features=aux_features)
