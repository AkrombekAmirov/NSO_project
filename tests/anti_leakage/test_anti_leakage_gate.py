"""Anti-Leakage Test Suite: Verifies detection and HARD BLOCKING of all 5 lookahead failure modes.

NOTE: Uses synthetic dummy probe fixtures ONLY. Zero MODEL_01..MODEL_20 strategies exist here.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from cli.run_single_model import run_validated_backtest_pipeline
from engine.cost_engine import CostMode
from engine.data_loader import SplitIndices, compute_adaptive_split, load_canonical_dataset
from engine.execution_engine import ExecutionEngine
from engine.cost_engine import CostEngine
from engine.risk_engine import RiskEngine
from engine.signal_engine import (
    DirectAlphaModel,
    FeatureTransformModel,
    FilterOverlayModel,
    VolatilityRiskModel,
)
from engine.walk_forward import PurgedWalkForwardSplitter, WalkForwardFold
from validation.leakage_tests import (
    AntiLeakageGate,
    LeakageViolationError,
    check_execution_shift_contract,
    check_future_perturbation_invariance,
    check_no_full_sample_normalization,
    check_split_and_wfa_no_oos_leakage,
)


def _make_synthetic_bars(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    times = pd.date_range("2026-02-01", periods=n, freq="1h", tz="UTC")
    rets = rng.normal(0.0, 0.002, size=n)
    close = 2000.0 * np.exp(np.cumsum(rets))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.0001, 0.0015, size=n))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.0001, 0.0015, size=n))
    return pd.DataFrame(
        {
            "time": times,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(100, 1000, size=n),
            "spread": np.full(n, 90.0),
            "real_volume": np.zeros(n),
            "flag_extreme_move": np.zeros(n, dtype=bool),
            "is_bar_only": np.zeros(n, dtype=bool),
        }
    )


# --- Clean Causal Synthetic Probes (Strictly for testing infrastructure) ---


class _CleanCausalProbeAlpha(DirectAlphaModel):
    model_id = "TEST_CLEAN_CAUSAL_PROBE"

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        self._is_ret_scale = float(is_bars["close"].pct_change().std() or 1e-3)

    def compute_signal_close(self, bars: pd.DataFrame):
        # Strictly backward difference: Close(t) - Close(t-1)
        diff = bars["close"].diff().fillna(0.0).to_numpy(dtype=np.float64)
        sig = np.sign(diff)
        sl = np.full(len(bars), 5.0, dtype=np.float64)
        tp = np.full(len(bars), 8.0, dtype=np.float64)
        return sig, sl, tp


class _CleanCausalOverlayProbe(FilterOverlayModel):
    model_id = "TEST_CLEAN_OVERLAY_PROBE"

    def compute_gate_close(self, bars: pd.DataFrame) -> np.ndarray:
        vol_ma = bars["tick_volume"].rolling(5, min_periods=1).mean().to_numpy(dtype=np.float64)
        return (bars["tick_volume"].to_numpy(dtype=np.float64) >= vol_ma).astype(np.float64)


class _CleanCausalFeatureProbe(FeatureTransformModel):
    model_id = "TEST_CLEAN_FEATURE_PROBE"

    def transform_causal(self, bars: pd.DataFrame) -> pd.DataFrame:
        log_ret = np.log(bars["close"] / bars["close"].shift(1)).fillna(0.0)
        return pd.DataFrame({"log_ret": log_ret})


class _CleanCausalVolProbe(VolatilityRiskModel):
    model_id = "TEST_CLEAN_VOL_PROBE"

    def forecast_volatility_close(self, bars: pd.DataFrame) -> np.ndarray:
        tr = (bars["high"] - bars["low"]).rolling(10, min_periods=1).mean()
        return tr.to_numpy(dtype=np.float64)


# --- Deliberately Leaky Adversarial Probes (Must ALL be caught and blocked!) ---


class _LeakyFutureShiftAlpha(DirectAlphaModel):
    model_id = "ADVERSARIAL_FUTURE_SHIFT"

    def compute_signal_close(self, bars: pd.DataFrame):
        # BUG: peeks at Close(t+1)!
        future_ret = bars["close"].shift(-1) - bars["close"]
        return np.sign(future_ret.fillna(0.0).to_numpy(dtype=np.float64)), None, None


class _LeakyCenteredWindowAlpha(DirectAlphaModel):
    model_id = "ADVERSARIAL_CENTERED_WINDOW"

    def compute_signal_close(self, bars: pd.DataFrame):
        # BUG: rolling(..., center=True) uses t+1, t+2!
        centered_ma = bars["close"].rolling(5, center=True, min_periods=1).mean()
        sig = np.sign((bars["close"] - centered_ma).to_numpy(dtype=np.float64))
        return sig, None, None


class _LeakyGlobalFullSampleScalerAlpha(DirectAlphaModel):
    model_id = "ADVERSARIAL_FULL_SAMPLE_NORM"

    def __init__(self, leaked_full_df_ref: pd.DataFrame) -> None:
        super().__init__()
        self._leaked_ref = leaked_full_df_ref

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        # BUG: normalizes using full dataset reference instead of passed is_bars!
        self._global_mean = float(self._leaked_ref["close"].mean())
        self._global_std = float(self._leaked_ref["close"].std())

    def compute_signal_close(self, bars: pd.DataFrame):
        z = (bars["close"].to_numpy(dtype=np.float64) - self._global_mean) / max(self._global_std, 1e-9)
        return np.tanh(z), None, None


class _LeakyInlineFullSampleNormFeature(FeatureTransformModel):
    model_id = "ADVERSARIAL_INLINE_FULL_NORM"

    def transform_causal(self, bars: pd.DataFrame) -> pd.DataFrame:
        # BUG: standardizes over entire evaluation series `bars.mean()` including future bars!
        z = (bars["close"] - bars["close"].mean()) / bars["close"].std()
        return pd.DataFrame({"z": z})


# --- Tests ---


def test_clean_causal_probes_pass_anti_leakage_gate() -> None:
    bars = _make_synthetic_bars(240)
    split = compute_adaptive_split(len(bars), sample_regime="FULL_SAMPLE", purge_bars=1, embargo_bars=3)
    wfa = PurgedWalkForwardSplitter(n_folds=4, purge_bars=1, embargo_bars=3).split(len(bars))

    report = AntiLeakageGate.validate_or_block(
        model=_CleanCausalProbeAlpha(),
        bars=bars,
        split=split,
        overlays=[_CleanCausalOverlayProbe()],
        vol_model=_CleanCausalVolProbe(),
        wfa_folds=wfa,
    )
    assert report.passed is True
    check_future_perturbation_invariance(_CleanCausalFeatureProbe(), bars)


def test_future_shift_leakage_is_caught_and_blocks_backtest(tmp_path: Path) -> None:
    bars = _make_synthetic_bars(200)
    leaky = _LeakyFutureShiftAlpha()
    with pytest.raises(LeakageViolationError, match="FUTURE / CENTERED-WINDOW LEAKAGE"):
        check_future_perturbation_invariance(leaky, bars)

    # Also verify full backtest pipeline HARD BLOCKS before executing a single trade
    ds = load_canonical_dataset("SPX500", timeframe="H4")
    with pytest.raises(LeakageViolationError):
        run_validated_backtest_pipeline(
            alpha_model=leaky,
            dataset=ds,
            cost_mode=CostMode.RESEARCH_MODE,
            persist_checkpoint=False,
        )


def test_centered_window_leakage_is_caught_and_blocked() -> None:
    bars = _make_synthetic_bars(200)
    split = compute_adaptive_split(len(bars))
    leaky_centered = _LeakyCenteredWindowAlpha()
    with pytest.raises(LeakageViolationError, match="FUTURE / CENTERED-WINDOW LEAKAGE"):
        AntiLeakageGate.validate_or_block(leaky_centered, bars, split)


def test_full_sample_normalization_leakage_is_caught() -> None:
    bars = _make_synthetic_bars(200)
    # 1. Inline full-sample mean/std inside transform/signal
    with pytest.raises(LeakageViolationError):
        check_future_perturbation_invariance(_LeakyInlineFullSampleNormFeature(), bars)

    # 2. Fit-time full-sample reference leak when OOS changes
    bars_mutated_oos = bars.copy(deep=True)
    bars_mutated_oos.loc[120:, "close"] *= 50.0
    m1 = _LeakyGlobalFullSampleScalerAlpha(bars).fit_in_sample(bars.iloc[:120])
    m2 = _LeakyGlobalFullSampleScalerAlpha(bars_mutated_oos).fit_in_sample(bars_mutated_oos.iloc[:120])
    s1, _, _ = m1.compute_signal_close(bars.iloc[:120])
    s2, _, _ = m2.compute_signal_close(bars_mutated_oos.iloc[:120])
    assert not np.allclose(s1, s2), "Adversarial full-sample scaler leaked OOS shock into IS!"

    # Clean model stays 100% invariant under check_no_full_sample_normalization
    check_no_full_sample_normalization(_CleanCausalProbeAlpha(), bars, is_end_idx=120)


def test_execution_shift_violation_blocked() -> None:
    ds = load_canonical_dataset("SPX500", timeframe="D1")
    bars = ds.bars.iloc[:100].reset_index(drop=True)
    cost_eng = CostEngine.from_loaded_dataset(ds, mode=CostMode.RESEARCH_MODE)
    risk_eng = RiskEngine.from_loaded_dataset(ds)
    exec_eng = ExecutionEngine(cost_eng, risk_eng)

    # Unshifted signal with non-zero action at bar 0 Open MUST be rejected
    bad_unshifted = np.ones(len(bars), dtype=np.float64)
    with pytest.raises(ValueError, match="CAUSAL VIOLATION"):
        exec_eng.run(bars, exec_signal_open_t1=bad_unshifted)

    check_execution_shift_contract(_CleanCausalProbeAlpha(), bars)


def test_oos_partition_and_wfa_boundary_overlap_blocked() -> None:
    bars = _make_synthetic_bars(240)
    # Violate purge+embargo between IS and Val (is_end == val_start)
    bad_split = SplitIndices(
        sample_regime="FULL_SAMPLE",
        total_bars=240,
        purge_bars=1,
        embargo_bars=5,
        is_start=0,
        is_end=144,
        val_start=144,  # NO GAP -> LEAKAGE!
        val_end=192,
        oos_start=198,
        oos_end=240,
    )
    with pytest.raises(LeakageViolationError, match="purge\\+embargo violated"):
        check_split_and_wfa_no_oos_leakage(bars, bad_split)

    good_split = compute_adaptive_split(len(bars), purge_bars=1, embargo_bars=4)
    overlapping_wfa = [
        WalkForwardFold(1, 0, 100, 105, 160, 1, 4),
        WalkForwardFold(2, 50, 150, 155, 220, 1, 4),  # test_start 155 < prev test_end 160!
    ]
    with pytest.raises(LeakageViolationError, match="overlaps previous OOS"):
        check_split_and_wfa_no_oos_leakage(bars, good_split, wfa_folds=overlapping_wfa)
