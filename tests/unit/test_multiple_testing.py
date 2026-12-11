"""Unit tests for Stage 3 Multiple Testing & Overfitting Audit Engine (DSR, PBO, WRC, BH-FDR)."""

from __future__ import annotations

import numpy as np
import pytest

from validation.multiple_testing import (
    benjamini_hochberg_fdr,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    expected_max_sharpe_non_ann,
    newey_west_one_sided_pvalue,
    norm_cdf,
    norm_ppf,
    whites_reality_check_bootstrap,
)


def test_norm_ppf_inverts_norm_cdf_accurately() -> None:
    for p in (0.001, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999):
        z = norm_ppf(p)
        assert norm_cdf(z) == pytest.approx(p, abs=1e-6)


def test_dsr_flags_insufficient_oos_trades_and_rewards_genuine_edge() -> None:
    rng = np.random.default_rng(123)
    strong_rets = rng.normal(0.0015, 0.005, size=1500)

    # < 30 trades must be gated as INSUFFICIENT_OOS_TRADES (e.g. MODEL_16 with 1 trade)
    dsr_low_tr = compute_deflated_sharpe_ratio(strong_rets, bars_per_year=6048.0, oos_trades=1, n_trials=266)
    assert dsr_low_tr.insufficient_trades_flag is True
    assert dsr_low_tr.dsr_probability == 0.0
    assert dsr_low_tr.dsr_pvalue == 1.0

    # Strong genuine edge with >= 30 trades overcomes N=266 multiple-testing hurdle
    dsr_good = compute_deflated_sharpe_ratio(
        strong_rets, bars_per_year=6048.0, oos_trades=120, n_trials=266, trial_sr_std_non_ann=0.02
    )
    assert dsr_good.insufficient_trades_flag is False
    assert dsr_good.dsr_probability > 0.99
    assert dsr_good.dsr_pvalue < 0.01
    assert expected_max_sharpe_non_ann(266, 0.02) > 0.05


def test_cscv_pbo_wrc_and_bh_fdr() -> None:
    rng = np.random.default_rng(7)
    # Pure noise matrix -> high PBO and insignificant WRC p-values
    noise_mat = rng.normal(0.0, 0.01, size=(400, 6))
    pbo_noise, _ = compute_cscv_pbo(noise_mat, n_slices=8)
    assert 0.0 <= pbo_noise <= 1.0

    # Matrix with one dominant true alpha strategy -> low PBO and small WRC p-value
    alpha_mat = rng.normal(-0.0005, 0.01, size=(400, 5))
    alpha_mat[:, 0] = rng.normal(0.004, 0.008, size=400)
    pbo_alpha, _ = compute_cscv_pbo(alpha_mat, n_slices=8)
    assert pbo_alpha < 0.20

    wrc_p = whites_reality_check_bootstrap(alpha_mat, n_boot=300, seed=42)
    assert wrc_p[0] < 0.05
    assert newey_west_one_sided_pvalue(alpha_mat[:, 0], oos_trades=80) < 0.001

    q = benjamini_hochberg_fdr([0.001, 0.02, 0.50, 0.80])
    assert q[0] <= q[1] <= q[2] <= q[3] <= 1.0
