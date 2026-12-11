"""ALPHA_05: Microstructure Block-Size Impulse & Non-Absorbed Delta Continuation (`src/alphas/alpha_05.py`)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_gap_ema, causal_robust_zscore, rolling_mean


class Alpha05BlockSizeImpulse(BaseOrderFlowAlpha):
    """Captures clean low-absorption directional delta continuation driven by elevated clip sizes."""

    alpha_id = "ALPHA_05"
    name = "ALPHA_05_BLOCK_SIZE_IMPULSE"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.lambda_5: float = float(self.params.get("lambda_5", 2.0 / (6.0 + 1.0)))
        self.tau_5: float = float(self.params.get("tau_5", 0.40))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        eps = 1e-6
        abs_sc = X[..., 12]
        avg_sz = X[..., 14]
        vpin = X[..., 15]
        vol = P[..., 4]
        delta = P[..., 5]

        bsz_z = causal_robust_zscore(avg_sz, window=60, eps=eps)
        delta_norm = delta / (rolling_mean(vol, window=60) + eps)
        clean_path = 1.0 / (1.0 + abs_sc / 10.0)

        impulse_ema = causal_gap_ema(
            delta_norm * F.relu(0.5 + bsz_z),
            lam=self.lambda_5,
            gap_reset_mask=gap_reset_mask,
        )
        raw_2d = torch.tanh(clean_path * impulse_ema * (1.0 - 0.5 * vpin))
        raw_score = raw_2d.unsqueeze(-1).contiguous()
        signal = self._discretize(raw_2d, self.tau_5)
        aux_features = torch.stack([bsz_z, delta_norm, clean_path], dim=-1).contiguous()
        return AlphaOutput(raw_score=raw_score, signal=signal, aux_features=aux_features)
