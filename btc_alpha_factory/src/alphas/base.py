"""Base abstract interface and output contract for Layer 1 Order Flow Alpha Families."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict

import torch


@dataclass(frozen=True)
class AlphaOutput:
    """Standardized Layer 1 Alpha output contract."""

    raw_score: torch.Tensor      # (B, T, 1) torch.float32 in [-1, +1]
    signal: torch.Tensor         # (B, T, 1) torch.int8 in {-1, 0, +1}
    aux_features: torch.Tensor   # (B, T, K_aux) torch.float32


class BaseOrderFlowAlpha(ABC):
    """Abstract base class for all Layer 1 Order Flow Alpha Families.

    Hard Invariant:
      - NEVER read raw cumulative `cvd` (`X[..., 4]`).
      - Strictly causal (`<= t`), contiguous `float32` CPU/GPU parity.
    """

    alpha_id: str = "ALPHA_BASE"
    name: str = "BaseOrderFlowAlpha"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params: Dict[str, Any] = dict(params or {})

    @abstractmethod
    def forward(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        """Compute causal alpha score, discrete entry signal, and auxiliary features."""

    def __call__(
        self,
        X: torch.Tensor,
        P: torch.Tensor,
        gap_reset_mask: torch.Tensor,
    ) -> AlphaOutput:
        return self.forward(X, P, gap_reset_mask)

    @staticmethod
    def _discretize(raw_score_2d: torch.Tensor, threshold: float) -> torch.Tensor:
        sig = torch.where(
            raw_score_2d.abs() >= float(threshold),
            torch.sign(raw_score_2d),
            torch.zeros_like(raw_score_2d),
        )
        return sig.to(dtype=torch.int8).unsqueeze(-1).contiguous()
