"""Strictly causal PyTorch CPU/GPU (`float32`) rolling & gap-aware primitives (`src/alphas/ops.py`).

All operators depend strictly on bars <= t, preserve `(B, T)` shape, and maintain
CPU/GPU float32 parity (`max_abs_diff < 1e-5`).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


def _ensure_2d(u: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if u.ndim == 1:
        return u.unsqueeze(0).contiguous().to(dtype=torch.float32), True
    if u.ndim == 2:
        return u.contiguous().to(dtype=torch.float32), False
    raise ValueError(f"Expected 1D or 2D tensor, got shape {tuple(u.shape)}")


def rolling_sum(u: torch.Tensor, window: int) -> torch.Tensor:
    """Strictly causal trailing sum over `window` bars (zero-padded on the left)."""
    x, squeezed = _ensure_2d(u)
    L = int(window)
    if L <= 1:
        return x.squeeze(0) if squeezed else x
    padded = F.pad(x, (L - 1, 0), mode="constant", value=0.0)
    out = padded.unfold(-1, L, 1).sum(dim=-1)
    return out.squeeze(0) if squeezed else out


def rolling_mean(u: torch.Tensor, window: int) -> torch.Tensor:
    """Strictly causal trailing mean over `window` bars with exact expanding warmup count."""
    x, squeezed = _ensure_2d(u)
    L = int(window)
    T = x.shape[-1]
    if L <= 1:
        return x.squeeze(0) if squeezed else x
    s = rolling_sum(x, L)
    counts = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).clamp(max=float(L))
    out = s / counts.unsqueeze(0)
    return out.squeeze(0) if squeezed else out


def rolling_std(u: torch.Tensor, window: int, eps: float = 1e-6) -> torch.Tensor:
    """Strictly causal trailing standard deviation over `window` bars."""
    x, squeezed = _ensure_2d(u)
    L = int(window)
    T = x.shape[-1]
    if L <= 1:
        out = torch.zeros_like(x)
        return out.squeeze(0) if squeezed else out
    padded = F.pad(x, (L - 1, 0), mode="constant", value=0.0)
    wins = padded.unfold(-1, L, 1)  # (B, T, L)
    counts = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).clamp(max=float(L))
    mean = wins.sum(dim=-1) / counts.unsqueeze(0)
    # Mask left-padded entries so warmup variance only averages valid observations
    idx = torch.arange(L, device=x.device)
    t_idx = torch.arange(T, device=x.device)
    # For bar t, valid entries in window are those where idx >= max(0, L - 1 - t)
    valid_mask = idx.unsqueeze(0) >= (L - 1 - t_idx).clamp(min=0).unsqueeze(1)  # (T, L)
    diff = (wins - mean.unsqueeze(-1)) * valid_mask.unsqueeze(0).to(dtype=torch.float32)
    var = (diff * diff).sum(dim=-1) / counts.unsqueeze(0)
    out = torch.sqrt(var.clamp(min=0.0) + eps)
    return out.squeeze(0) if squeezed else out


def causal_robust_zscore(u: torch.Tensor, window: int, eps: float = 1e-6) -> torch.Tensor:
    """Strictly causal trailing Median/MAD robust Z-score clipped to [-4.0, +4.0]."""
    x, squeezed = _ensure_2d(u)
    L = int(window)
    if L <= 1:
        out = torch.zeros_like(x)
        return out.squeeze(0) if squeezed else out
    # F.pad with mode='replicate' requires 3D input for 1D padding
    padded = F.pad(x.unsqueeze(1), (L - 1, 0), mode="replicate").squeeze(1)
    wins = padded.unfold(-1, L, 1)  # (B, T, L)
    med = wins.median(dim=-1).values
    mad = (wins - med.unsqueeze(-1)).abs().median(dim=-1).values
    out = ((x - med) / (1.4826 * mad + eps)).clamp(-4.0, 4.0)
    return out.squeeze(0) if squeezed else out


def causal_gap_ema(
    u: torch.Tensor,
    lam: float,
    gap_reset_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly causal gap-aware EMA using truncated FIR conv1d + exact gap reset fixup.

    For t=0 or gap_reset_mask[:, t]==True: y_t = u_t; otherwise y_t = lam*u_t + (1-lam)*y_{t-1}.
    """
    x, squeezed = _ensure_2d(u)
    B, T = x.shape
    alpha = float(lam)
    if T == 0 or alpha >= 1.0:
        return x.squeeze(0) if squeezed else x

    # Truncated causal FIR length K such that (1 - alpha)^K < 1e-5
    K = min(T, max(2, int(math.ceil(12.0 / max(alpha, 1e-4)))))
    exponents = torch.arange(K - 1, -1, -1, device=x.device, dtype=torch.float32)
    decay = 1.0 - alpha
    weights = alpha * (decay ** exponents)
    # Absorb tail weight into the oldest tap so constant signals have exact unity gain
    weights[0] = weights[0] + (decay ** K)
    kernel = weights.view(1, 1, K)

    # Left-pad with replicate (u[:, 0]) so y_0 == u_0 identically
    padded = F.pad(x.unsqueeze(1), (K - 1, 0), mode="replicate")
    out = F.conv1d(padded, kernel).squeeze(1)  # (B, T)

    if gap_reset_mask is not None:
        mask = gap_reset_mask.unsqueeze(0) if gap_reset_mask.ndim == 1 else gap_reset_mask
        mask = mask.to(device=x.device, dtype=torch.bool)
        if T > 1 and bool(mask[:, 1:].any().item()):
            out = out.clone()
            for b in range(B):
                gap_indices = torch.nonzero(mask[b, 1:], as_tuple=False).flatten() + 1
                gap_set = set(int(g.item()) for g in gap_indices)
                for g_t in gap_indices:
                    g = int(g_t.item())
                    out[b, g] = x[b, g]
                    end_fix = min(T, g + K)
                    for t in range(g + 1, end_fix):
                        if t in gap_set:
                            break
                        out[b, t] = alpha * x[b, t] + decay * out[b, t - 1]

    return out.squeeze(0) if squeezed else out
