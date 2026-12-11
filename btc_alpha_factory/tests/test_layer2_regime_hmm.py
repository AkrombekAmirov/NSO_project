"""MILESTONE_01 Verification Suite: Layer 2 Strictly Causal 4-State Online Hamilton HMM."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.alphas.registry import compute_all_alphas
from src.dataloader import load_contiguous_gpu_bundle
from src.regime.online_hmm import OnlineMicrostructureHMM, build_regime_observations


def test_hmm_forward_only_and_simplex_invariant() -> None:
    """Verify simplex invariant, zero lookahead, deterministic state alignment, toxic cutoff, and CPU/GPU parity."""
    bundle = load_contiguous_gpu_bundle(timeframe="15m", device="cpu")
    X = bundle["X"][:, :3000, :].contiguous()
    P = bundle["P"][:, :3000, :].contiguous()
    G = bundle["gap_reset_mask"][:, :3000].contiguous()

    obs = build_regime_observations(X, window=240)
    assert obs.shape == (1, 3000, 4)
    assert torch.isfinite(obs).all()
    assert float(obs.abs().max().item()) <= 4.0 + 1e-6

    # 1. Deterministic state ordering across different random seeds on IS slice
    obs_is = obs[:, :1500, :]
    hmm_a = OnlineMicrostructureHMM(device="cpu").fit_in_sample(obs_is, n_iter=20, seed=42)
    hmm_b = OnlineMicrostructureHMM(device="cpu").fit_in_sample(obs_is, n_iter=20, seed=99)

    # Canonical state 3 (Toxic) must have highest mu[0] + mu[1], state 0 (Dead) lowest mu[0] among {0,1,2}
    for hmm in (hmm_a, hmm_b):
        mu = hmm.mu.cpu()
        s3_score = float((mu[3, 0] + mu[3, 1]).item())
        for k in (0, 1, 2):
            assert s3_score >= float((mu[k, 0] + mu[k, 1]).item()) - 1e-5
        assert float(mu[0, 0].item()) <= float(mu[1, 0].item()) + 1e-5
        assert float(mu[0, 0].item()) <= float(mu[2, 0].item()) + 1e-5
        assert float((mu[1, 3] - mu[1, 2]).item()) >= float((mu[2, 3] - mu[2, 2]).item()) - 1e-5

    # 2. Simplex invariant & zero lookahead under future shock
    probs_orig = hmm_a.forward_filter(obs, gap_reset_mask=G)
    assert probs_orig.shape == (1, 3000, 4)
    assert torch.isfinite(probs_orig).all()
    simplex_err = float((probs_orig.sum(dim=-1) - 1.0).abs().max().item())
    assert simplex_err < 1e-5, f"Simplex invariant violated: {simplex_err}"

    cut = 1800
    obs_shock = obs.clone()
    gen = torch.Generator(device="cpu").manual_seed(777)
    obs_shock[:, cut + 1 :, :] = torch.randn(obs_shock[:, cut + 1 :, :].shape, generator=gen) * 4.0
    probs_shock = hmm_a.forward_filter(obs_shock, gap_reset_mask=G)
    lookahead_diff = float((probs_orig[:, : cut + 1, :] - probs_shock[:, : cut + 1, :]).abs().max().item())
    assert lookahead_diff == 0.0, f"HMM forward_filter lookahead violation: {lookahead_diff}"

    # 3. Hard Toxic Liquidation Circuit-Breaker: tox_scale == 0.0 when P(S_t=3) >= 0.75
    raw_scores, _, _ = compute_all_alphas(X, P, G)
    synth_probs = torch.tensor(
        [[[0.05, 0.10, 0.10, 0.75], [0.00, 0.05, 0.05, 0.90], [0.20, 0.20, 0.20, 0.40]]],
        dtype=torch.float32,
    )
    synth_scores = torch.ones((1, 3, 5), dtype=torch.float32)
    gated_s, _, tox_s = hmm_a.gate_alphas(synth_scores, synth_probs)
    assert float(tox_s[0, 0, 0].item()) == 0.0
    assert float(tox_s[0, 1, 0].item()) == 0.0
    assert float(tox_s[0, 2, 0].item()) == 1.0
    assert float(gated_s[0, 0, :].abs().max().item()) == 0.0
    assert float(gated_s[0, 1, :].abs().max().item()) == 0.0

    # 4. CPU/GPU parity on forward_filter & gate_alphas
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        gated_cpu, _, _ = hmm_a.gate_alphas(raw_scores, probs_orig)
        hmm_gpu = OnlineMicrostructureHMM(device=dev)
        hmm_gpu.pi = hmm_a.pi.to(dev)
        hmm_gpu.A = hmm_a.A.to(dev)
        hmm_gpu.mu = hmm_a.mu.to(dev)
        hmm_gpu.var = hmm_a.var.to(dev)
        probs_gpu = hmm_gpu.forward_filter(obs.to(dev), gap_reset_mask=G.to(dev))
        gated_gpu, _, _ = hmm_gpu.gate_alphas(raw_scores.to(dev), probs_gpu)
        torch.cuda.synchronize()
        assert torch.allclose(probs_orig, probs_gpu.cpu(), atol=1e-5, rtol=1e-4)
        assert torch.allclose(gated_cpu, gated_gpu.cpu(), atol=1e-5, rtol=1e-4)
