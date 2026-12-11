"""ALPHA_06: OI Crowding + Whale/CVD Squeeze (`src/alphas/alpha_06_oi_squeeze.py`).

Triggers against crowded leverage (`crowding_index` extreme + `funding_zscore_90` stretched)
when `whale_delta` (X[..., 10]) and `ofi_ratio` (X[..., 2]) flip direction, capturing
multi-hour forced liquidation cascades on `1h` / `4h` horizons.

Strictly causal, zero raw `cvd` (index 4) dependency, CPU/GPU `float32` parity.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_robust_zscore, rolling_mean

# Derivatives tensor D indices (matching `DERIVATIVES_FEATURE_COLUMNS`):
# 7: oi_zscore_60, 8: funding_zscore_90, 9: basis_zscore_60, 10: crowding_index


class Alpha06OISqueeze(BaseOrderFlowAlpha):
    """Contra-crowding squeeze alpha combining Open Interest, Funding, Whale Delta & OFI flip."""

    alpha_id = "ALPHA_06"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params=params)
        self.flow_window = int(self.params.get("flow_window", 4))
        self.z_window = int(self.params.get("z_window", 60))
        self.theta = float(self.params.get("theta", 0.35))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
        D: Optional[torch.Tensor] = None,
    ) -> AlphaOutput:
        ofi_ratio = X[..., 2]      # (B, T)
        whale_delta = X[..., 10]   # (B, T)
        eps = 1e-6

        if D is None:
            zero = torch.zeros_like(ofi_ratio)
            return AlphaOutput(
                raw_score=zero.unsqueeze(-1),
                signal=torch.zeros(ofi_ratio.shape + (1,), dtype=torch.int8, device=X.device),
                aux_features=torch.zeros(ofi_ratio.shape + (3,), dtype=torch.float32, device=X.device),
            )

        oi_z = D[..., 7]           # oi_zscore_60
        funding_z = D[..., 8]      # funding_zscore_90
        crowding = D[..., 10]      # funding_zscore_90 * oi_zscore_60

        # Causal whale & OFI directional impulse (short-horizon flip)
        whale_z = causal_robust_zscore(whale_delta, window=self.z_window, eps=eps)
        ofi_ma = rolling_mean(ofi_ratio, window=self.flow_window)
        ofi_z = causal_robust_zscore(ofi_ma, window=self.z_window, eps=eps)
        flow_flip = 0.55 * whale_z + 0.45 * ofi_z

        # Contrarian squeeze direction: fade stretched funding when OI is expanding (crowding > 0)
        # Positive funding + rising OI -> longs crowded -> short squeeze bias (-1)
        # Negative funding + rising OI -> shorts crowded -> long squeeze bias (+1)
        squeeze_pressure = -torch.tanh(0.65 * funding_z) * (0.40 + 0.60 * torch.sigmoid(oi_z))
        # Confirm with flow flip or high crowding dislocation
        crowding_boost = 1.0 + 0.25 * torch.tanh(crowding.abs() / 3.0)
        composite = crowding_boost * (0.65 * squeeze_pressure + 0.35 * torch.tanh(0.5 * flow_flip))

        raw_score = torch.tanh(1.5 * composite)
        raw_score = torch.where(gap_reset_mask, torch.zeros_like(raw_score), raw_score)
        raw_score = torch.nan_to_num(raw_score, nan=0.0, posinf=0.0, neginf=0.0)

        sig = torch.zeros(raw_score.shape, dtype=torch.int8, device=X.device)
        sig = torch.where(raw_score >= self.theta, torch.ones_like(sig), sig)
        sig = torch.where(raw_score <= -self.theta, -torch.ones_like(sig), sig)

        aux = torch.stack([squeeze_pressure, flow_flip, crowding], dim=-1)
        aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
        return AlphaOutput(
            raw_score=raw_score.unsqueeze(-1).contiguous(),
            signal=sig.unsqueeze(-1).contiguous(),
            aux_features=aux.contiguous(),
        )
