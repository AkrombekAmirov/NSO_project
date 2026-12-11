"""ALPHA_07: Perp-Spot Basis Dislocation + Absorption (`src/alphas/alpha_07_basis_absorption.py`).

Fades extreme `basis_zscore_60` dislocation (D[..., 9]) confirmed by `absorption_score`
(X[..., 12]) and opposing `cvd_zscore_60` (X[..., 6]).

Strictly causal, zero raw `cvd` (index 4) dependency, CPU/GPU `float32` parity.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_robust_zscore


class Alpha07BasisAbsorption(BaseOrderFlowAlpha):
    """Mean-reversion alpha fading Perp-Spot basis dislocations confirmed by Order Flow absorption."""

    alpha_id = "ALPHA_07"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params=params)
        self.z_window = int(self.params.get("z_window", 60))
        self.theta = float(self.params.get("theta", 0.35))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
        D: Optional[torch.Tensor] = None,
    ) -> AlphaOutput:
        cvd_z60 = X[..., 6]                     # (B, T) — causal CVD z-score (NOT raw cvd index 4)
        absorption = X[..., 12].clamp(min=0.0)  # (B, T)
        eps = 1e-6

        if D is None:
            zero = torch.zeros_like(cvd_z60)
            return AlphaOutput(
                raw_score=zero.unsqueeze(-1),
                signal=torch.zeros(cvd_z60.shape + (1,), dtype=torch.int8, device=X.device),
                aux_features=torch.zeros(cvd_z60.shape + (3,), dtype=torch.float32, device=X.device),
            )

        basis_z = D[..., 9]  # basis_zscore_60
        abs_z = causal_robust_zscore(torch.log1p(absorption), window=self.z_window, eps=eps)

        # Fade extreme basis dislocation: basis_z > 0 (perp rich vs spot) -> short (-1)
        # Amplified when absorption is elevated and CVD is stretched in the same overbought direction
        abs_weight = 0.50 + 0.50 * torch.sigmoid(abs_z)
        dislocation = -0.70 * basis_z - 0.30 * cvd_z60
        raw_score = torch.tanh(0.65 * dislocation * abs_weight)
        raw_score = torch.where(gap_reset_mask, torch.zeros_like(raw_score), raw_score)
        raw_score = torch.nan_to_num(raw_score, nan=0.0, posinf=0.0, neginf=0.0)

        sig = torch.zeros(raw_score.shape, dtype=torch.int8, device=X.device)
        sig = torch.where(raw_score >= self.theta, torch.ones_like(sig), sig)
        sig = torch.where(raw_score <= -self.theta, -torch.ones_like(sig), sig)

        aux = torch.stack([-basis_z, abs_z, -cvd_z60], dim=-1)
        aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
        return AlphaOutput(
            raw_score=raw_score.unsqueeze(-1).contiguous(),
            signal=sig.unsqueeze(-1).contiguous(),
            aux_features=aux.contiguous(),
        )
