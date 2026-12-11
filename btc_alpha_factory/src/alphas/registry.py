"""Layer 1 Alpha Family Registry and Batch Evaluator (`src/alphas/registry.py`)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Type

import torch

from .alpha_01 import Alpha01AbsorptionReversal
from .alpha_02 import Alpha02WhaleOFIMomentum
from .alpha_03 import Alpha03VPINVolBreakout
from .alpha_04 import Alpha04CVDDivergenceVWAP
from .alpha_05 import Alpha05BlockSizeImpulse
from .base import BaseOrderFlowAlpha

ALPHA_ORDER: Tuple[str, ...] = (
    "ALPHA_01",
    "ALPHA_02",
    "ALPHA_03",
    "ALPHA_04",
    "ALPHA_05",
)

ALPHA_REGISTRY: Dict[str, Type[BaseOrderFlowAlpha]] = {
    "ALPHA_01": Alpha01AbsorptionReversal,
    "ALPHA_02": Alpha02WhaleOFIMomentum,
    "ALPHA_03": Alpha03VPINVolBreakout,
    "ALPHA_04": Alpha04CVDDivergenceVWAP,
    "ALPHA_05": Alpha05BlockSizeImpulse,
}


def compute_all_alphas(
    X: torch.Tensor,
    P: torch.Tensor,
    gap_reset_mask: torch.Tensor,
    params_by_alpha: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Evaluate all 5 orthogonal Layer 1 alpha families in canonical order.

    Returns:
      - `raw_scores`: `(B, T, 5)` `torch.float32`
      - `signals`: `(B, T, 5)` `torch.int8`
      - `aux_by_alpha`: mapping `alpha_id -> (B, T, 3)` `torch.float32`
    """
    p_map = params_by_alpha or {}
    scores_list = []
    signals_list = []
    aux_by_alpha: Dict[str, torch.Tensor] = {}

    for alpha_id in ALPHA_ORDER:
        cls = ALPHA_REGISTRY[alpha_id]
        model = cls(params=p_map.get(alpha_id))
        out = model.forward(X, P, gap_reset_mask)
        scores_list.append(out.raw_score)
        signals_list.append(out.signal)
        aux_by_alpha[alpha_id] = out.aux_features

    raw_scores = torch.cat(scores_list, dim=-1).contiguous()
    signals = torch.cat(signals_list, dim=-1).contiguous()
    return raw_scores, signals, aux_by_alpha
