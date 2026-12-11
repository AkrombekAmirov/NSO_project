"""Unit & Anti-Leakage Tests for MODEL 01 — Ornstein-Uhlenbeck Discrete AR(1) Mean Reversion."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import DirectAlphaModel, ModelRole, SignalEngine
from engine.walk_forward import PurgedWalkForwardSplitter
from models.model_01 import (
    Model01OrnsteinUhlenbeck,
    _compute_ou_signals_numba,
    _ou_ar1_fit_slice_numba,
    build_model,
)
from validation.leakage_tests import AntiLeakageGate


def _simulate_ou_bars(
    n: int = 600,
    b_true: float = 0.85,
    mu_true: float = math.log(2000.0),
    sigma_eps: float = 0.004,
    seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a_true = mu_true * (1.0 - b_true)
    y = np.empty(n, dtype=np.float64)
    y[0] = mu_true
    for t in range(1, n):
        y[t] = a_true + b_true * y[t - 1] + rng.normal(0.0, sigma_eps)

    close = np.exp(y)
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    high = np.maximum(open_px, close) * 1.001
    low = np.minimum(open_px, close) * 0.999
    return pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(50, 500, size=n),
            "spread": np.full(n, 10.0),
            "real_volume": np.zeros(n),
            "flag_extreme_move": np.zeros(n, dtype=bool),
            "is_bar_only": np.ones(n, dtype=bool),
        }
    )


def test_ou_ar1_mathematical_parameter_recovery() -> None:
    b_true = 0.85
    mu_true = math.log(2000.0)
    sigma_eps_true = 0.004
    bars = _simulate_ou_bars(n=2000, b_true=b_true, mu_true=mu_true, sigma_eps=sigma_eps_true)

    model = build_model({"L": 120, "z_entry": 2.0, "z_exit": 0.25, "tau_max": 30.0})
    assert isinstance(model, DirectAlphaModel)
    assert model.model_id == "MODEL_01"
    assert model.role == ModelRole.DIRECT_ALPHA

    model.fit_in_sample(bars)
    stats = model.is_ou_stats_
    assert stats is not None
    assert 0.80 < stats.b_is < 0.90
    assert stats.theta_is == pytest.approx(-math.log(stats.b_is), rel=1e-9)
    assert stats.half_life_is == pytest.approx(math.log(2.0) / stats.theta_is, rel=1e-9)
    assert stats.mu_is == pytest.approx(mu_true, abs=0.01)
    assert stats.sigma_eps_is == pytest.approx(sigma_eps_true, abs=0.001)
    assert stats.sigma_eq_is == pytest.approx(
        stats.sigma_eps_is / math.sqrt(1.0 - stats.b_is**2), rel=1e-9
    )


def test_sliding_ou_matches_direct_ols_and_emits_mean_reversion_signals() -> None:
    bars = _simulate_ou_bars(n=400, b_true=0.82, sigma_eps=0.008, seed=7)
    log_c = np.log(bars["close"].to_numpy(dtype=np.float64))
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)

    # Verify _ou_ar1_fit_slice_numba matches numpy polyfit on an arbitrary window
    window = 60
    t = 250
    sub = log_c[t - window : t + 1]  # window + 1 prices -> window transitions
    b_numba, a_numba, _, mu_numba, _, sig_eq_numba, hl_numba = _ou_ar1_fit_slice_numba(sub)
    b_np, a_np = np.polyfit(sub[:-1], sub[1:], 1)
    assert b_numba == pytest.approx(b_np, rel=1e-9)
    assert a_numba == pytest.approx(a_np, rel=1e-9)
    assert hl_numba == pytest.approx(-math.log(2.0) / math.log(b_np), rel=1e-9)
    assert mu_numba == pytest.approx(a_np / (1.0 - b_np), rel=1e-9)
    assert sig_eq_numba > 0.0

    sig, sl_dist = _compute_ou_signals_numba(
        log_c, high, low, close, window=60, z_entry=1.75, z_exit=0.25, tau_max=30.0,
        atr_period=14, atr_sl_mult=2.5,
    )
    assert len(sig) == len(bars)
    assert np.all(sig[:60] == 0.0)
    assert np.any(sig > 0.0) and np.any(sig < 0.0)
    assert np.all(sl_dist >= 0.0)


def test_model_01_passes_anti_leakage_gate_and_cli_resolution() -> None:
    bars = _simulate_ou_bars(n=450)
    split = compute_adaptive_split(len(bars), sample_regime="FULL_SAMPLE", purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))

    model = resolve_model("MODEL_01", {"L": 60, "z_entry": 1.75, "z_exit": 0.25, "tau_max": 30.0})
    report = AntiLeakageGate.validate_or_block(model=model, bars=bars, split=split, wfa_folds=wfa)
    assert report.passed is True

    # Verify Close(t) -> Open(t+1) shift
    sig_out = SignalEngine.generate(model, bars)
    assert sig_out.exec_at_open_t1[0] == 0.0
    assert np.allclose(sig_out.exec_at_open_t1[1:], sig_out.signal_at_close_t[:-1])
