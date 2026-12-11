"""Causal 33-Feature Meta-Labeling Assembler (`src/meta/features.py`).

Strictly excludes raw cumulative `cvd` (index 4 of `FEATURE_COLUMNS`).
"""

from __future__ import annotations

from typing import Tuple

import torch

from src.features import FEATURE_COLUMNS

# All 17 base microstructure features EXCEPT index 4 (`cvd`)
BASE_NO_CVD_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)

META_FEATURE_NAMES: Tuple[str, ...] = (
    tuple(FEATURE_COLUMNS[i] for i in BASE_NO_CVD_INDICES)
    + ("s_gated_01", "s_gated_02", "s_gated_03", "s_gated_04", "s_gated_05")
    + ("regime_p0", "regime_p1", "regime_p2", "regime_p3")
    + (
        "primary_dir",
        "primary_abs_score",
        "alpha_consensus",
        "alpha_dispersion",
        "dir_x_whale_delta",
        "dir_x_ofi_ratio",
        "vol_compression_ratio",
    )
)

assert len(META_FEATURE_NAMES) == 33, f"Expected 33 meta features, got {len(META_FEATURE_NAMES)}"
assert "cvd" not in META_FEATURE_NAMES


def assemble_meta_features(
    X: torch.Tensor,
    gated_scores: torch.Tensor,
    regime_probs: torch.Tensor,
    primary_dir: torch.Tensor,
    primary_alpha_idx: int = 0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Assemble exact `(B, T, 33)` `torch.float32` strictly causal meta-feature tensor.

    Args:
      - `X`: `(B, T, 18)` base features (`X[..., 4]` raw `cvd` is NEVER read)
      - `gated_scores`: `(B, T, 5)` Layer 1+2 regime-gated alpha scores
      - `regime_probs`: `(B, T, 4)` Layer 2 causal HMM probabilities
      - `primary_dir`: `(B, T)` or `(B, T, 1)` primary direction in `{-1, 0, +1}`
      - `primary_alpha_idx`: index `0..4` of the primary alpha family
    """
    dev = X.device
    idx_t = torch.tensor(BASE_NO_CVD_INDICES, dtype=torch.long, device=dev)
    base_17 = X.index_select(dim=-1, index=idx_t).to(dtype=torch.float32)  # (B, T, 17)

    d = primary_dir.squeeze(-1) if primary_dir.ndim == 3 else primary_dir
    d_f = d.to(device=dev, dtype=torch.float32)  # (B, T)

    g_f = gated_scores.to(device=dev, dtype=torch.float32)  # (B, T, 5)
    r_f = regime_probs.to(device=dev, dtype=torch.float32)  # (B, T, 4)

    primary_abs = g_f[..., int(primary_alpha_idx)].abs()
    alpha_consensus = (torch.sign(g_f) * d_f.unsqueeze(-1)).mean(dim=-1)
    alpha_dispersion = g_f.std(dim=-1, unbiased=False)
    dir_x_whale = d_f * X[..., 10].to(dtype=torch.float32)
    dir_x_ofi = d_f * X[..., 2].to(dtype=torch.float32)
    vol_comp = X[..., 16].to(dtype=torch.float32) / (X[..., 17].to(dtype=torch.float32) + eps)

    inter_7 = torch.stack(
        [d_f, primary_abs, alpha_consensus, alpha_dispersion, dir_x_whale, dir_x_ofi, vol_comp],
        dim=-1,
    )
    out = torch.cat([base_17, g_f, r_f, inter_7], dim=-1).contiguous()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
