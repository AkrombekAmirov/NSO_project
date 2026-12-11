"""Unit & Anti-Leakage Tests for MODEL 18 — Causal Rolling Robust MAD & Winsorized Normalizer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import FeatureTransformModel, ModelRole
from engine.walk_forward import PurgedWalkForwardSplitter
from validation.leakage_tests import AntiLeakageGate


def _make_bars(n: int = 320, seed: int = 18) -> pd.DataFrame:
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


def test_model_18_mad_and_anti_leakage() -> None:
    bars = _make_bars()
    m = resolve_model("MODEL_18", {"L": 60, "c_max": 3.5})
    assert isinstance(m, FeatureTransformModel) and m.model_id == "MODEL_18" and m.role == ModelRole.FEATURE_TRANSFORMATION
    m.fit_in_sample(bars.iloc[:180])
    df_f = m.transform_causal(bars)
    assert len(df_f) == len(bars)
    assert np.all(np.abs(df_f["z_robust_mad"].to_numpy()) <= 3.5 + 1e-12)

    split = compute_adaptive_split(len(bars), purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))
    assert AntiLeakageGate.validate_or_block(m, bars, split, wfa_folds=wfa).passed is True
