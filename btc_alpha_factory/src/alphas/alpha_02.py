"""ALPHA_02: Whale Delta + OFI Imbalance Momentum Cascade (`src/alphas/alpha_02.py`)."""

from __future__ import annotations

from typing import Any, Dict

import torch

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_gap_ema, causal_robust_zscore


class Alpha02WhaleOFIMomentum(BaseOrderFlowAlpha):
    """Captures institutional whale clip alignment with broad market taker aggression."""

    alpha_id = "ALPHA_02"
    name = "ALPHA_02_WHALE_OFI_MOMENTUM"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.lambda_w: float = float(self.params.get("lambda_w", 2.0 / (8.0 + 1.0)))
        self.lambda_i: float = float(self.params.get("lambda_i", 2.0 / (8.0 + 1.0)))
        self.kappa_w: float = float(self.params.get("kappa_w", 1.5))
        self.L_v: int = int(self.params.get("L_v", 60))
        self.tau_w: float = float(self.params.get("tau_w", 0.20))
        self.tau_2: float = float(self.params.get("tau_2", 0.45))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        eps = 1e-6
        lvol = X[..., 1]
        ofi = X[..., 2]
        imb = X[..., 3]
        w_delta = X[..., 10]
        w_ratio = X[..., 11]
        avg_sz = X[..., 14]

        w_ema = causal_gap_ema(w_delta * (1.0 + self.kappa_w * w_ratio), lam=self.lambda_w, gap_reset_mask=gap_reset_mask)
        i_ema = causal_gap_ema(ofi + 0.25 * imb, lam=self.lambda_i, gap_reset_mask=gap_reset_mask)

        v_act = torch.sigmoid(
            causal_robust_zscore(lvol, window=self.L_v, eps=eps)
            + 0.5 * causal_robust_zscore(avg_sz, window=self.L_v, eps=eps)
        )
        align_mask = ((torch.sign(w_ema) == torch.sign(i_ema)) & (w_ema.abs() > eps)).to(dtype=torch.float32)

        raw_2d = torch.tanh(align_mask * v_act * (0.6 * w_ema + 0.4 * i_ema) / self.tau_w)
        raw_score = raw_2d.unsqueeze(-1).contiguous()
        signal = self._discretize(raw_2d, self.tau_2)
        aux_features = torch.stack([w_ema, i_ema, v_act], dim=-1).contiguous()
        return AlphaOutput(raw_score=raw_score, signal=signal, aux_features=aux_features)
