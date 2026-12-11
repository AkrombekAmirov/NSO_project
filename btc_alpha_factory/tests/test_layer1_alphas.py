"""MILESTONE_01 Verification Suite: Data Gap Guard & Layer 1 Order Flow Alpha Families."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.alphas.registry import ALPHA_ORDER, compute_all_alphas
from src.dataloader import load_contiguous_gpu_bundle, load_orderflow_df


def test_gap_reset_mask_detects_oct27_halt() -> None:
    """Verify exact detection of the 2026-10-27 00:02->00:30 UTC exchange halt without synthetic bars."""
    bundle = load_contiguous_gpu_bundle(timeframe="1m", device="cpu")
    df = bundle["df"]
    ts_ms = bundle["ts_ms"][0]
    gap_mask = bundle["gap_reset_mask"][0]

    assert df.height == 538_533, f"Expected 538,533 contiguous 1m bars, got {df.height}"
    assert bool(gap_mask[0].item()) is True

    # Find interior gaps (t > 0)
    interior_gaps = (torch.nonzero(gap_mask[1:], as_tuple=False).flatten() + 1).tolist()
    assert len(interior_gaps) == 1, f"Expected exactly 1 interior halt on 2026-10-27, got {interior_gaps}"

    g_idx = interior_gaps[0]
    resume_ts_ms = int(ts_ms[g_idx].item())
    prev_ts_ms = int(ts_ms[g_idx - 1].item())
    resume_dt = dt.datetime.fromtimestamp(resume_ts_ms / 1000.0, tz=dt.timezone.utc)
    prev_dt = dt.datetime.fromtimestamp(prev_ts_ms / 1000.0, tz=dt.timezone.utc)

    assert prev_dt == dt.datetime(2026, 10, 27, 0, 2, tzinfo=dt.timezone.utc)
    assert resume_dt == dt.datetime(2026, 10, 27, 0, 30, tzinfo=dt.timezone.utc)


def test_all_five_alphas_zero_lookahead() -> None:
    """Future perturbation at (0.35, 0.55, 0.75) yields max_abs_diff == 0.0 on CPU and <= 1e-6 on CUDA."""
    bundle_cpu = load_contiguous_gpu_bundle(timeframe="15m", device="cpu")
    # Use a 2,000-bar slice for fast deterministic perturbation across all 3 probe points
    X_cpu = bundle_cpu["X"][:, :2000, :].contiguous()
    P_cpu = bundle_cpu["P"][:, :2000, :].contiguous()
    G_cpu = bundle_cpu["gap_reset_mask"][:, :2000].contiguous()

    base_scores_cpu, base_sigs_cpu, _ = compute_all_alphas(X_cpu, P_cpu, G_cpu)
    T = X_cpu.shape[1]

    gen = torch.Generator(device="cpu").manual_seed(1234)
    for frac in (0.35, 0.55, 0.75):
        cut = int(T * frac)
        X_shock = X_cpu.clone()
        P_shock = P_cpu.clone()
        X_shock[:, cut + 1 :, :] = torch.randn(X_shock[:, cut + 1 :, :].shape, generator=gen) * 10.0
        P_shock[:, cut + 1 :, :] = P_shock[:, cut + 1 :, :].abs() * 10.0 + 1.0

        sh_scores_cpu, sh_sigs_cpu, _ = compute_all_alphas(X_shock, P_shock, G_cpu)
        diff_cpu = float((base_scores_cpu[:, : cut + 1, :] - sh_scores_cpu[:, : cut + 1, :]).abs().max().item())
        assert diff_cpu == 0.0, f"CPU lookahead violation at frac={frac}: diff={diff_cpu}"
        assert torch.equal(base_sigs_cpu[:, : cut + 1, :], sh_sigs_cpu[:, : cut + 1, :])

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            base_gpu, _, _ = compute_all_alphas(X_cpu.to(dev), P_cpu.to(dev), G_cpu.to(dev))
            sh_gpu, _, _ = compute_all_alphas(X_shock.to(dev), P_shock.to(dev), G_cpu.to(dev))
            diff_gpu = float((base_gpu[:, : cut + 1, :] - sh_gpu[:, : cut + 1, :]).abs().max().item())
            assert diff_gpu <= 1e-6, f"CUDA lookahead violation at frac={frac}: diff={diff_gpu}"


def test_all_five_alphas_cpu_gpu_parity() -> None:
    """Verify CPU/GPU float32 parity and zero NaN/Inf across all 35,903 real 15m bars."""
    bundle_cpu = load_contiguous_gpu_bundle(timeframe="15m", device="cpu")
    X_cpu, P_cpu, G_cpu = bundle_cpu["X"], bundle_cpu["P"], bundle_cpu["gap_reset_mask"]
    assert X_cpu.shape == (1, 35_903, 18)

    scores_cpu, sigs_cpu, aux_cpu = compute_all_alphas(X_cpu, P_cpu, G_cpu)
    assert scores_cpu.shape == (1, 35_903, 5)
    assert sigs_cpu.shape == (1, 35_903, 5)
    assert sigs_cpu.dtype == torch.int8
    assert torch.isfinite(scores_cpu).all()
    assert float(scores_cpu.abs().max().item()) <= 1.0 + 1e-6
    for aid in ALPHA_ORDER:
        assert torch.isfinite(aux_cpu[aid]).all()

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        scores_gpu, sigs_gpu, _ = compute_all_alphas(X_cpu.to(dev), P_cpu.to(dev), G_cpu.to(dev))
        torch.cuda.synchronize()
        assert torch.isfinite(scores_gpu).all()
        assert torch.allclose(scores_cpu, scores_gpu.cpu(), atol=1e-5, rtol=1e-4)
        max_diff = float((scores_cpu - scores_gpu.cpu()).abs().max().item())
        assert max_diff < 1e-5, f"Layer 1 CPU/GPU parity max_diff={max_diff}"


def test_no_raw_cvd_index4_dependency() -> None:
    """Mutating X[..., 4] (raw cumulative cvd) MUST leave all 5 alpha outputs bit-identical."""
    bundle = load_contiguous_gpu_bundle(timeframe="15m", device="cpu")
    X = bundle["X"][:, :1000, :].contiguous()
    P = bundle["P"][:, :1000, :].contiguous()
    G = bundle["gap_reset_mask"][:, :1000].contiguous()

    scores_orig, sigs_orig, aux_orig = compute_all_alphas(X, P, G)

    X_mut = X.clone()
    X_mut[..., 4] = 9.99e12  # Extreme mutation of prohibited raw cvd column
    scores_mut, sigs_mut, aux_mut = compute_all_alphas(X_mut, P, G)

    assert float((scores_orig - scores_mut).abs().max().item()) == 0.0
    assert torch.equal(sigs_orig, sigs_mut)
    for aid in ALPHA_ORDER:
        assert float((aux_orig[aid] - aux_mut[aid]).abs().max().item()) == 0.0
