"""Unit & Anti-Leakage Tests for MODEL 04 — Donchian-ATR Structural Breakout."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cli.run_single_model import resolve_model
from engine.data_loader import compute_adaptive_split
from engine.signal_engine import DirectAlphaModel, ModelRole, SignalEngine
from engine.walk_forward import PurgedWalkForwardSplitter
from validation.leakage_tests import AntiLeakageGate


def _make_bars(n: int = 320, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.005, size=n)))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    high = np.maximum(open_px, close) * 1.002
    low = np.minimum(open_px, close) * 0.998
    return pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
        "open": open_px, "high": high, "low": low, "close": close,
        "tick_volume": rng.integers(50, 500, size=n), "spread": np.full(n, 5.0),
        "real_volume": np.zeros(n), "flag_extreme_move": np.zeros(n, dtype=bool),
        "is_bar_only": np.ones(n, dtype=bool),
    })


def test_model_04_breakout_and_anti_leakage() -> None:
    bars = _make_bars()
    m = resolve_model("MODEL_04", {"L": 20, "M": 14, "gamma": 0.95})
    assert isinstance(m, DirectAlphaModel) and m.model_id == "MODEL_04" and m.role == ModelRole.DIRECT_ALPHA
    m.fit_in_sample(bars.iloc[:180])
    sig, sl, tp = m.compute_signal_close(bars)
    assert len(sig) == len(bars) and np.all(sl >= 0.0) and np.all(tp >= 0.0)

    split = compute_adaptive_split(len(bars), purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))
    assert AntiLeakageGate.validate_or_block(m, bars, split, wfa_folds=wfa).passed is True
    out = SignalEngine.generate(m, bars)
    assert out.exec_at_open_t1[0] == 0.0 and np.allclose(out.exec_at_open_t1[1:], out.signal_at_close_t[:-1])
