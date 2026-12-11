"""Unit & Anti-Leakage Tests for MODEL 17 — One-Sided Causal Polynomial Projection Denoiser."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import FeatureTransformModel, ModelRole
from engine.walk_forward import PurgedWalkForwardSplitter
from models.model_17 import compute_onesided_poly_weights
from validation.leakage_tests import AntiLeakageGate


def _make_bars(n: int = 320, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n)))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    return pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
        "open": open_px, "high": np.maximum(open_px, close) * 1.001,
        "low": np.minimum(open_px, close) * 0.999, "close": close,
        "tick_volume": rng.integers(50, 500, size=n), "spread": np.full(n, 5.0),
        "real_volume": np.zeros(n), "flag_extreme_move": np.zeros(n, dtype=bool),
        "is_bar_only": np.ones(n, dtype=bool),
    })


def test_model_17_poly_and_anti_leakage() -> None:
    w0, w1 = compute_onesided_poly_weights(15, 2)
    assert np.isclose(np.sum(w0), 1.0) and np.isclose(np.sum(w1), 0.0)

    bars = _make_bars()
    m = resolve_model("MODEL_17", {"L": 15, "poly_order": 2})
    assert isinstance(m, FeatureTransformModel) and m.model_id == "MODEL_17" and m.role == ModelRole.FEATURE_TRANSFORMATION
    m.fit_in_sample(bars.iloc[:180])
    df_f = m.transform_causal(bars)
    assert len(df_f) == len(bars) and "poly_denoised" in df_f.columns and "poly_slope" in df_f.columns

    split = compute_adaptive_split(len(bars), purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))
    assert AntiLeakageGate.validate_or_block(m, bars, split, wfa_folds=wfa).passed is True
