"""Layer 1 Alpha Family Registry and Batch Evaluator (`src/alphas/registry.py`)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Type

import torch

from .alpha_01 import Alpha01AbsorptionReversal
from .alpha_02 import Alpha02WhaleOFIMomentum
from .alpha_03 import Alpha03VPINVolBreakout
from .alpha_04 import Alpha04CVDDivergenceVWAP
from .alpha_05 import Alpha05BlockSizeImpulse
from .alpha_06_oi_squeeze import Alpha06OISqueeze
from .alpha_07_basis_absorption import Alpha07BasisAbsorption
from .base import BaseOrderFlowAlpha

ALPHA_ORDER: Tuple[str, ...] = (
    "ALPHA_01",
    "ALPHA_02",
    "ALPHA_03",
    "ALPHA_04",
    "ALPHA_05",
)

EXTENDED_ALPHA_ORDER: Tuple[str, ...] = (
    "ALPHA_01",
    "ALPHA_02",
    "ALPHA_03",
    "ALPHA_04",
    "ALPHA_05",
    "ALPHA_06",
    "ALPHA_07",
)

MEAN_REVERSION_ALPHAS: Tuple[str, ...] = ("ALPHA_01", "ALPHA_04", "ALPHA_07")

ALPHA_REGISTRY: Dict[str, Type[BaseOrderFlowAlpha]] = {
    "ALPHA_01": Alpha01AbsorptionReversal,
    "ALPHA_02": Alpha02WhaleOFIMomentum,
    "ALPHA_03": Alpha03VPINVolBreakout,
    "ALPHA_04": Alpha04CVDDivergenceVWAP,
    "ALPHA_05": Alpha05BlockSizeImpulse,
    "ALPHA_06": Alpha06OISqueeze,
    "ALPHA_07": Alpha07BasisAbsorption,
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


def compute_extended_alphas(
    X: torch.Tensor,
    P: torch.Tensor,
    gap_reset_mask: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    params_by_alpha: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Evaluate all 7 Phase 2.5 alpha families (`ALPHA_01..ALPHA_07`) with optional derivatives tensor `D`."""
    p_map = params_by_alpha or {}
    scores_list = []
    signals_list = []
    aux_by_alpha: Dict[str, torch.Tensor] = {}

    for alpha_id in EXTENDED_ALPHA_ORDER:
        cls = ALPHA_REGISTRY[alpha_id]
        model = cls(params=p_map.get(alpha_id))
        if alpha_id in ("ALPHA_06", "ALPHA_07"):
            out = model.forward(X, P, gap_reset_mask, D=D)  # type: ignore[call-arg]
        else:
            out = model.forward(X, P, gap_reset_mask)
        scores_list.append(out.raw_score)
        signals_list.append(out.signal)
        aux_by_alpha[alpha_id] = out.aux_features

    raw_scores = torch.cat(scores_list, dim=-1).contiguous()
    signals = torch.cat(signals_list, dim=-1).contiguous()
    return raw_scores, signals, aux_by_alpha


def causal_quantile_trigger(
    score_1d: torch.Tensor,
    window: int = 240,
    q_pct: float = 0.10,
    p_toxic: Optional[torch.Tensor] = None,
    tox_cutoff: float = 0.85,
    min_abs_score: float = 1e-4,
) -> torch.Tensor:
    """Strictly causal rolling quantile trigger replacing destructive multiplicative damping.

    For every bar `t`, computes `[q_pct, 1 - q_pct]` strictly over trailing window `[t-window+1 .. t]`:
      - `+1` if `score[t] >= max(q_hi[t], min_abs_score)`
      - `-1` if `score[t] <= min(q_lo[t], -min_abs_score)`
      - Hard toxic circuit-breaker zeroes signals ONLY when `P(S_t = 3) >= tox_cutoff` (0.85).
    """
    import torch.nn.functional as F

    s = score_1d.contiguous().to(dtype=torch.float32)
    T = int(s.shape[0])
    dev = s.device
    if T == 0:
        return torch.empty(0, dtype=torch.int8, device=dev)

    w = max(10, min(int(window), T))
    padded = F.pad(s.view(1, 1, -1), (w - 1, 0), mode="replicate").view(-1)
    win = padded.unfold(0, w, 1)  # (T, w) strictly causal: row t contains [t-w+1 .. t]

    q_hi = torch.quantile(win, 1.0 - float(q_pct), dim=-1)
    q_lo = torch.quantile(win, float(q_pct), dim=-1)

    hi_thr = torch.clamp(q_hi, min=float(min_abs_score))
    lo_thr = torch.clamp(q_lo, max=-float(min_abs_score))

    sig = torch.zeros(T, dtype=torch.int8, device=dev)
    sig = torch.where(s >= hi_thr, torch.ones_like(sig), sig)
    sig = torch.where(s <= lo_thr, -torch.ones_like(sig), sig)

    # Warmup guard for first min(20, w//4) bars
    warmup = min(20, max(1, w // 4))
    sig[:warmup] = 0

    if p_toxic is not None:
        tox = p_toxic.to(device=dev, dtype=torch.float32).view(-1)[:T]
        sig = torch.where(tox >= float(tox_cutoff), torch.zeros_like(sig), sig)

    return sig.contiguous()
