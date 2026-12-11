"""ALPHA_03: VPIN Toxicity & Realized Volatility Compression-to-Expansion Breakout (`src/alphas/alpha_03.py`)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F

from .base import AlphaOutput, BaseOrderFlowAlpha
from .ops import causal_gap_ema, rolling_mean


class Alpha03VPINVolBreakout(BaseOrderFlowAlpha):
    """Detects prior volatility compression releasing with informed VPIN & CVD directional flow."""

    alpha_id = "ALPHA_03"
    name = "ALPHA_03_VPIN_VOL_BREAKOUT"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.M: int = int(self.params.get("M", 12))
        self.theta_sq: float = float(self.params.get("theta_sq", 0.65))
        self.theta_rel: float = float(self.params.get("theta_rel", 0.90))
        self.c_min: float = float(self.params.get("c_min", 0.50))
        self.lambda_p: float = float(self.params.get("lambda_p", 2.0 / (30.0 + 1.0)))
        self.theta_tox: float = float(self.params.get("theta_tox", 0.55))
        self.gamma_3: float = float(self.params.get("gamma_3", 2.0))
        self.tau_3: float = float(self.params.get("tau_3", 0.35))

    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        eps = 1e-6
        ret1 = X[..., 0]
        ofi = X[..., 2]
        cvd_z60 = X[..., 8]
        vpin = X[..., 15]
        rv15 = X[..., 16]
        rv60 = X[..., 17]

        vol_ratio = rv15 / (rv60 + eps)
        sq_flag = (vol_ratio < self.theta_sq).to(dtype=torch.float32)
        # Strictly shift by 1 bar before trailing mean so bar t checks prior compression t-M..t-1
        sq_prev = F.pad(sq_flag[:, :-1], (1, 0), mode="constant", value=0.0)
        comp_frac = rolling_mean(sq_prev, window=self.M)

        exp_val = F.relu(vol_ratio - self.theta_rel)
        vpin_ema = causal_gap_ema(vpin, lam=self.lambda_p, gap_reset_mask=gap_reset_mask)
        dvpin = vpin - vpin_ema
        tox_cap = (vpin < self.theta_tox).to(dtype=torch.float32)

        dir_score = torch.tanh(0.5 * cvd_z60 + 1.5 * ofi + (ret1 / (rv15 + eps)))
        comp_gate = (comp_frac >= self.c_min).to(dtype=torch.float32)

        raw_2d = torch.tanh(
            self.gamma_3 * tox_cap * comp_gate * exp_val * (1.0 + F.relu(5.0 * dvpin)) * dir_score
        )
        raw_score = raw_2d.unsqueeze(-1).contiguous()
        signal = self._discretize(raw_2d, self.tau_3)
        aux_features = torch.stack([vol_ratio, comp_frac, dvpin], dim=-1).contiguous()
        return AlphaOutput(raw_score=raw_score, signal=signal, aux_features=aux_features)
