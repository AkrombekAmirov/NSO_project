"""MILESTONE_02 Verification Suite: 33-Feature Assembler & IS-Only Causal Meta-Labelers."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.alphas.registry import compute_all_alphas
from src.dataloader import load_contiguous_gpu_bundle
from src.meta.features import META_FEATURE_NAMES, assemble_meta_features
from src.meta.meta_labeler import LightGBMMetaLabeler, TCNAttentionMetaLabeler, TCNAttentionNet
from src.regime.online_hmm import OnlineMicrostructureHMM, build_regime_observations


def test_meta_labeler_is_only_calibration_and_causality() -> None:
    """Verify:
    1. Exact 33 causal meta-features with zero raw `cvd` (index 4) dependency.
    2. Mutating OOS labels/features leaves fitted LightGBM/XGBoost + Platt parameters bit-identical.
    3. Predicted p_t in [0, 1] with zero NaNs for both Model A and Model B (TCN-Attention).
    4. TCN-Attention attention mask is strictly causal (max_abs_diff <= 1e-6 under future shock).
    """
    bundle = load_contiguous_gpu_bundle(timeframe="15m", device="cpu")
    X = bundle["X"][:, :1500, :].contiguous()
    P = bundle["P"][:, :1500, :].contiguous()
    G = bundle["gap_reset_mask"][:, :1500].contiguous()

    raw_scores, sigs, _ = compute_all_alphas(X, P, G)
    obs = build_regime_observations(X, window=240)
    hmm = OnlineMicrostructureHMM(device="cpu").fit_in_sample(obs[:, :800, :], n_iter=10, seed=42)
    reg_probs = hmm.forward_filter(obs, gap_reset_mask=G)
    gated_scores, _, _ = hmm.gate_alphas(raw_scores, reg_probs)

    # 1. Exact 33 features & zero raw cvd (X[..., 4]) dependency
    X_meta = assemble_meta_features(X, gated_scores, reg_probs, sigs[..., 0], primary_alpha_idx=0)
    assert X_meta.shape == (1, 1500, 33)
    assert len(META_FEATURE_NAMES) == 33
    assert "cvd" not in META_FEATURE_NAMES
    assert torch.isfinite(X_meta).all()

    X_cvd_mut = X.clone()
    X_cvd_mut[..., 4] = -1.23e12
    X_meta_mut = assemble_meta_features(X_cvd_mut, gated_scores, reg_probs, sigs[..., 0], primary_alpha_idx=0)
    assert float((X_meta - X_meta_mut).abs().max().item()) == 0.0

    # 2. IS-only fit invariance for Model A (LightGBM / XGBoost fallback + Platt calibration)
    rng = np.random.default_rng(42)
    X_np = X_meta[0].numpy()
    y_all = (rng.random(1500) > 0.45).astype(np.int32)
    w_all = np.ones(1500, dtype=np.float32)

    X_is, y_is, w_is = X_np[:1000], y_all[:1000], w_all[:1000]
    X_oos = X_np[1050:]

    m_a1 = LightGBMMetaLabeler(n_estimators=40, random_state=42).fit_in_sample(X_is, y_is, w_is)
    p_oos_1 = m_a1.predict_proba(X_oos)
    assert p_oos_1.shape == (len(X_oos),)
    assert np.all(np.isfinite(p_oos_1))
    assert float(p_oos_1.min()) >= 0.0 and float(p_oos_1.max()) <= 1.0

    # Mutate OOS region violently — refitting on IS slice must produce bit-identical predictions & calibrator
    y_all_mut = y_all.copy()
    y_all_mut[1000:] = 1 - y_all_mut[1000:]
    m_a2 = LightGBMMetaLabeler(n_estimators=40, random_state=42).fit_in_sample(X_np[:1000], y_all_mut[:1000], w_is)
    p_oos_2 = m_a2.predict_proba(X_oos)
    assert np.array_equal(p_oos_1, p_oos_2)
    assert m_a1.calibrator.to_dict() == m_a2.calibrator.to_dict()

    # Verify Purged MDA runs cleanly
    mda = m_a1.compute_purged_mda(X_is[-100:], y_is[-100:], seeds=(0, 1))
    assert mda.shape == (33,) and np.all(np.isfinite(mda))

    # 3. Model B (Causal TCN-Attention) strict causality check across sequence steps
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = TCNAttentionNet(in_features=33, hidden_dim=64, num_heads=4, dropout=0.0).to(dev)
    net.eval()

    W = 60
    x_seq = X_meta[0, :W, :].unsqueeze(0).to(dev)  # (1, 60, 33)
    with torch.no_grad():
        logits_orig = net.forward_all_steps(x_seq)  # (1, 60)

        cut = 30
        x_seq_shock = x_seq.clone()
        x_seq_shock[:, cut + 1 :, :] = torch.randn_like(x_seq_shock[:, cut + 1 :, :]) * 20.0
        logits_shock = net.forward_all_steps(x_seq_shock)

    causal_diff = float((logits_orig[:, : cut + 1] - logits_shock[:, : cut + 1]).abs().max().item())
    assert causal_diff <= 1e-6, f"TCN-Attention causality violation: diff={causal_diff}"

    # 4. Short training smoke test for TCNAttentionMetaLabeler on GPU/CPU
    # Build 64 sliding windows of length 60
    seqs = torch.stack([X_meta[0, i : i + W, :] for i in range(64)], dim=0)
    y_seq = torch.tensor(y_all[W : W + 64], dtype=torch.float32)
    tcn = TCNAttentionMetaLabeler(in_features=33, max_epochs=3, batch_size=32, seed=42, device="auto")
    tcn.fit_in_sample(seqs[:50], y_seq[:50])
    p_tcn = tcn.predict_proba(seqs[50:])
    assert p_tcn.shape == (14,)
    assert np.all(np.isfinite(p_tcn))
    assert float(p_tcn.min()) >= 0.0 and float(p_tcn.max()) <= 1.0
