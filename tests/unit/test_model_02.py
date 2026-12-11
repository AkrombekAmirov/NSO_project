"""Unit & Anti-Leakage Tests for MODEL 02 — Kalman Filter Dynamic State-Space Trend & Slope Alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import DirectAlphaModel, ModelRole, SignalEngine
from engine.walk_forward import PurgedWalkForwardSplitter
from models.model_02 import Model02KalmanFilter, _kalman_filter_2d_numba, build_model
from validation.leakage_tests import AntiLeakageGate


def _make_trend_bars(n: int = 300, slope_per_bar: float = 0.002, noise: float = 0.0005, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t_idx = np.arange(n, dtype=np.float64)
    # First half up, second half down if slope_per_bar != 0
    y = np.log(2000.0) + slope_per_bar * t_idx + rng.normal(0.0, noise, size=n)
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


def test_kalman_numba_matches_exact_numpy_matrix_recursion() -> None:
    bars = _make_trend_bars(n=120, slope_per_bar=0.0015, noise=0.002, seed=42)
    close = bars["close"].to_numpy(dtype=np.float64)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    log_c = np.log(close)

    q_lvl, q_slp, r_obs = 1e-4, 1e-5, 1e-3
    sig_nb, sl_nb, z_nb = _kalman_filter_2d_numba(
        log_c, high, low, close, q_lvl, q_slp, r_obs,
        z_min=1.0, kappa=2.5, warmup_bars=10, atr_period=14, atr_sl_mult=2.5,
    )

    # Exact reference 2x2 matrix Kalman filter
    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    Q = np.diag([q_lvl, q_slp])
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    x = np.array([log_c[0], 0.0], dtype=np.float64)
    P = np.diag([1.0, 0.1])
    z_ref = np.zeros(len(log_c), dtype=np.float64)

    for t in range(len(log_c)):
        if t > 0:
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q
        else:
            x_pred = x.copy()
            P_pred = P + Q
        S = (H @ P_pred @ H.T)[0, 0] + r_obs
        K = (P_pred @ H.T)[:, 0] / S
        innov = log_c[t] - (H @ x_pred)[0]
        x = x_pred + K * innov
        P = (np.eye(2) - np.outer(K, H[0])) @ P_pred
        P = 0.5 * (P + P.T)
        z_ref[t] = x[1] / np.sqrt(P[1, 1])

    assert np.allclose(z_nb, z_ref, atol=1e-9, rtol=1e-9)
    assert np.all(sig_nb[:10] == 0.0)
    assert np.all((sig_nb >= -1.0) & (sig_nb <= 1.0))
    assert np.all(sl_nb >= 0.0)


def test_kalman_detects_uptrend_and_downtrend_slopes() -> None:
    up_bars = _make_trend_bars(n=200, slope_per_bar=0.015, noise=0.002, seed=1)
    dn_bars = _make_trend_bars(n=200, slope_per_bar=-0.015, noise=0.002, seed=2)

    m = build_model({"q_level": 1e-4, "q_slope": 1e-5, "r_obs": 1e-3, "z_min": 1.0, "kappa": 3.0})
    assert isinstance(m, DirectAlphaModel)
    assert m.model_id == "MODEL_02"
    assert m.role == ModelRole.DIRECT_ALPHA

    m.fit_in_sample(up_bars.iloc[:120])
    assert m.is_kalman_stats_ is not None

    sig_up, _, _ = m.compute_signal_close(up_bars)
    sig_dn, _, _ = m.compute_signal_close(dn_bars)
    assert np.mean(sig_up[50:]) > 0.3
    assert np.mean(sig_dn[50:]) < -0.3


def test_model_02_passes_anti_leakage_gate_and_cli_resolution() -> None:
    bars = _make_trend_bars(n=400, slope_per_bar=0.0005, noise=0.003, seed=99)
    split = compute_adaptive_split(len(bars), sample_regime="FULL_SAMPLE", purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))

    model = resolve_model("MODEL_02", {"z_min": 1.5, "kappa": 3.0})
    report = AntiLeakageGate.validate_or_block(model=model, bars=bars, split=split, wfa_folds=wfa)
    assert report.passed is True

    sig_out = SignalEngine.generate(model, bars)
    assert sig_out.exec_at_open_t1[0] == 0.0
    assert np.allclose(sig_out.exec_at_open_t1[1:], sig_out.signal_at_close_t[:-1])
