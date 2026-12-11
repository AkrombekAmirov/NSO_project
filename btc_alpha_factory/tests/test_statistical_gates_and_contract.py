"""MILESTONE_03 Verification Suite: Statistical Overfitting Gates & Atomic Artifact Contract."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.validation.artifact_exporter import (
    export_leaderboard_atomic,
    sha256_file,
    validate_artifact_contract,
)
from src.validation.gates import evaluate_batch_with_fdr, evaluate_candidate_gates


def test_random_noise_alpha_rejected_by_dsr_pbo() -> None:
    """Synthetic white-noise strategy MUST be rejected (DSR < 0.95 or PBO > 0.30)."""
    rng = np.random.default_rng(42)
    cands = []
    for i in range(4):
        rets = rng.normal(0.0, 0.005, size=2000)
        cands.append(
            {
                "candidate_id": f"NOISE_{i}",
                "alpha_family": "ALPHA_01",
                "oos_bar_returns": rets,
                "oos_trades": 150,
                "oos_pf_base": 1.02,
                "oos_pf_2x": 0.95,
                "oos_max_dd_pct": 14.0,
            }
        )
    res = evaluate_batch_with_fdr(cands, timeframe="15m", n_trials_effective=64)
    for r in res:
        assert r.verdict == "REJECTED"
        assert len(r.failed_gates) >= 1


def test_2x_cost_stress_disqualifies_thin_edge() -> None:
    """Candidate with PF_base = 1.28 and PF_2x = 1.08 MUST be strictly rejected."""
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0015, 0.004, size=2000)  # Strong Sharpe, but fails 2x cost stress
    res = evaluate_candidate_gates(
        candidate_id="THIN_EDGE",
        alpha_family="ALPHA_02",
        timeframe="15m",
        oos_bar_returns=rets,
        oos_trades=200,
        oos_pf_base=1.28,
        oos_pf_2x=1.08,  # < 1.15 threshold!
        oos_max_dd_pct=5.0,
        pbo_cscv=0.10,
        wrc_pvalue=0.01,
        n_trials_effective=32,
        bh_fdr_qvalue=0.02,
    )
    assert res.verdict == "REJECTED"
    assert any("OOS_PF_2X_STRESS" in g for g in res.failed_gates)


def test_atomic_artifact_contract_sha256_integrity(tmp_path: Path) -> None:
    """Verify JSON schema 2.0.0, SHA-256 match for HMM/Meta/PSI files, and single-byte tamper detection."""
    art_dir = tmp_path / "artifacts" / "SA_06_v1"
    art_dir.mkdir(parents=True, exist_ok=True)
    hmm_p = art_dir / "online_hmm.pt"
    meta_p = art_dir / "meta_model.txt"
    psi_p = art_dir / "psi_feature_bins.json"
    hmm_p.write_bytes(b"hmm_blob_v1")
    meta_p.write_bytes(b"meta_blob_v1")
    psi_p.write_text('{"bin_edges": {}, "bin_props": {}}', encoding="utf-8")

    sleeve = {
        "sa_id": "SA_06",
        "magic": 2001,
        "status": "SHADOW_ELIGIBLE",
        "alpha_family": "ALPHA_01_ABSORPTION_REVERSAL",
        "timeframe": "15m",
        "symbol": "BTCUSDT",
        "artifacts": {
            "hmm_weights_path": "artifacts/SA_06_v1/online_hmm.pt",
            "hmm_weights_sha256": sha256_file(hmm_p),
            "meta_weights_path": "artifacts/SA_06_v1/meta_model.txt",
            "meta_weights_sha256": sha256_file(meta_p),
            "psi_baseline_path": "artifacts/SA_06_v1/psi_feature_bins.json",
            "psi_baseline_sha256": sha256_file(psi_p),
        },
    }
    lb_path = export_leaderboard_atomic([sleeve], data_window={"symbol": "BTCUSDT"}, leaderboard_path=tmp_path / "leaderboard.json")
    ok, msg, cnt = validate_artifact_contract(lb_path)
    assert ok is True and cnt == 1

    # Single-byte tamper MUST be caught
    meta_p.write_bytes(b"meta_blob_v2")
    ok2, msg2, _ = validate_artifact_contract(lb_path)
    assert ok2 is False and "tamper" in msg2.lower()
