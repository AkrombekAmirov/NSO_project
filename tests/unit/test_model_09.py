"""Unit & Anti-Leakage Tests for MODEL 09 — Bulk-Volume-Classified (BVC) Order-Flow Momentum."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import DirectAlphaModel, ModelRole, SignalEngine
from engine.walk_forward import PurgedWalkForwardSplitter
from validation.leakage_tests import AntiLeakageGate


def _make_bars(n: int = 320, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n)))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    return pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC"),
        "open": open_px, "high": np.maximum(open_px, close) * 1.001,
        "low": np.minimum(open_px, close) * 0.999, "close": close,
        "tick_volume": rng.integers(50, 500, size=n), "spread": np.full(n, 5.0),
        "real_volume": np.zeros(n), "flag_extreme_move": np.zeros(n, dtype=bool),
        "is_bar_only": np.ones(n, dtype=bool),
    })


def test_model_09_bvc_and_anti_leakage() -> None:
    bars = _make_bars()
    m = resolve_model("MODEL_09", {"L": 24, "sigma_span": 30, "tau_ofi": 0.20})
    assert isinstance(m, DirectAlphaModel) and m.model_id == "MODEL_09" and m.role == ModelRole.DIRECT_ALPHA
    m.fit_in_sample(bars.iloc[:180])
    sig, sl, _ = m.compute_signal_close(bars)
    assert len(sig) == len(bars) and np.all(sl >= 0.0)

    split = compute_adaptive_split(len(bars), purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))
    assert AntiLeakageGate.validate_or_block(m, bars, split, wfa_folds=wfa).passed is True
    out = SignalEngine.generate(m, bars)
    assert out.exec_at_open_t1[0] == 0.0
