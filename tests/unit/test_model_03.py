"""Unit & Anti-Leakage Tests for MODEL 03 — Volatility-Scaled Multi-Horizon TSMOM Ensemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import DirectAlphaModel, ModelRole, SignalEngine
from engine.walk_forward import PurgedWalkForwardSplitter
from models.model_03 import _compute_tsmom_ensemble_numba, build_model
from validation.leakage_tests import AntiLeakageGate


def _make_tsmom_bars(n: int = 350, drift: float = 0.001, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.003, size=n)
    close = 1000.0 * np.exp(np.cumsum(rets))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    high = np.maximum(open_px, close) * 1.0015
    low = np.minimum(open_px, close) * 0.9985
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


def test_tsmom_exact_formula_and_directional_response() -> None:
    bars = _make_tsmom_bars(n=250, drift=0.0025, seed=5)
    close = bars["close"].to_numpy(dtype=np.float64)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    log_c = np.log(close)

    horizons = np.array([12, 24, 48], dtype=np.int64)
    sig, sl_dist, ewma_vol = _compute_tsmom_ensemble_numba(
        log_c, high, low, close, horizons, ewma_span=30, theta=0.25, c_scale=1.5,
        atr_period=14, atr_sl_mult=2.5,
    )

    # Reference pandas EWMA variance check at t=150
    t = 150
    lam = 2.0 / 31.0
    r = np.diff(log_c)
    v = r[0] ** 2
    for i in range(1, t):
        v = (1.0 - lam) * v + lam * (r[i] ** 2)
    assert ewma_vol[t] == pytest.approx(np.sqrt(v), rel=1e-9)

    # Strong positive drift should produce overwhelmingly +1 signals after warmup
    assert np.all(sig[:48] == 0.0)
    assert np.mean(sig[60:]) > 0.7
    assert np.all(sl_dist >= 0.0)


def test_model_03_passes_anti_leakage_gate_and_cli_resolution() -> None:
    bars = _make_tsmom_bars(n=400, drift=0.0, seed=77)
    split = compute_adaptive_split(len(bars), sample_regime="FULL_SAMPLE", purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))

    model = resolve_model("MODEL_03", {"horizons": [12, 48, 120], "ewma_span": 30, "theta": 0.25, "c": 1.5})
    assert isinstance(model, DirectAlphaModel)
    assert model.model_id == "MODEL_03"
    assert model.role == ModelRole.DIRECT_ALPHA

    model.fit_in_sample(bars.iloc[:240])
    assert model.is_tsmom_stats_ is not None

    report = AntiLeakageGate.validate_or_block(model=model, bars=bars, split=split, wfa_folds=wfa)
    assert report.passed is True

    sig_out = SignalEngine.generate(model, bars)
    assert sig_out.exec_at_open_t1[0] == 0.0
    assert np.allclose(sig_out.exec_at_open_t1[1:], sig_out.signal_at_close_t[:-1])
