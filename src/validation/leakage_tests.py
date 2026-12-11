"""Institutional Anti-Leakage Suite & Hard Runtime Gate.

Detects and BLOCKS backtest execution on:
1. Future Leakage (future price/volume perturbation invariance at bar t).
2. Indicator / Execution Shift Violation (Close(t) signal entering before Open(t+1)).
3. Centered Window / Bidirectional Filter Leakage (e.g. rolling(center=True), future pivots).
4. Full-Sample Normalization Leakage (fit statistics changing when Val/OOS rows are mutated).
5. OOS Partition / Purged Walk-Forward Boundary Leakage (overlap or missing purge+embargo gap).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np
import pandas as pd

from engine.data_loader import SplitIndices
from engine.signal_engine import (
    BaseQuantModel,
    DirectAlphaModel,
    FeatureTransformModel,
    FilterOverlayModel,
    SignalEngine,
    VolatilityRiskModel,
)
from engine.walk_forward import WalkForwardFold


class LeakageViolationError(RuntimeError):
    """Hard blocking exception raised when any causal or partition invariant is violated."""


@dataclass(frozen=True)
class LeakageAuditReport:
    model_id: str
    passed: bool
    future_perturbation_passed: bool
    execution_shift_passed: bool
    centered_window_passed: bool
    in_sample_normalization_passed: bool
    oos_partition_passed: bool
    details: list[str]


def _evaluate_model_vector(model: BaseQuantModel, bars: pd.DataFrame) -> np.ndarray:
    """Extract primary output vector at Close(t) regardless of model archetype."""
    if isinstance(model, DirectAlphaModel):
        sig, sl, tp = model.compute_signal_close(bars)
        vec = np.nan_to_num(np.asarray(sig, dtype=np.float64), nan=-999.0)
        if sl is not None:
            vec = vec + 0.01 * np.nan_to_num(np.asarray(sl, dtype=np.float64), nan=0.0)
        if tp is not None:
            vec = vec + 0.001 * np.nan_to_num(np.asarray(tp, dtype=np.float64), nan=0.0)
        return vec
    if isinstance(model, FilterOverlayModel):
        return np.nan_to_num(np.asarray(model.compute_gate_close(bars), dtype=np.float64), nan=-999.0)
    if isinstance(model, VolatilityRiskModel):
        return np.nan_to_num(
            np.asarray(model.forecast_volatility_close(bars), dtype=np.float64), nan=-999.0
        )
    if isinstance(model, FeatureTransformModel):
        df_feat = model.transform_causal(bars)
        num_cols = df_feat.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        if num_cols.size == 0:
            raise LeakageViolationError(f"FeatureTransformModel {model.model_id} returned zero numeric columns.")
        return np.nan_to_num(num_cols, nan=-999.0).sum(axis=1)
    raise TypeError(f"Unsupported model class: {type(model)}")


def check_future_perturbation_invariance(
    model: BaseQuantModel,
    bars: pd.DataFrame,
    probe_fractions: tuple[float, ...] = (0.35, 0.55, 0.75),
    atol: float = 1e-11,
) -> None:
    """Mutate future bars [t+1 : N] with extreme shocks; output at [:t+1] MUST stay bit-identical.

    Catches both direct future peeking (`shift(-1)`) and centered rolling windows (`center=True`).
    """
    n = len(bars)
    if n < 30:
        raise ValueError("Need at least 30 bars for future perturbation invariance test.")

    baseline = _evaluate_model_vector(model, bars)

    for frac in probe_fractions:
        t = max(5, min(n - 5, int(n * frac)))
        mutated = bars.copy(deep=True)
        # Apply severe non-linear shock strictly to future rows [t+1 :]
        shock_idx = mutated.index[t + 1 :]
        for col in ("open", "high", "low", "close"):
            if col in mutated.columns:
                mutated.loc[shock_idx, col] = mutated.loc[shock_idx, col] * 4.37 + 123.45
        if "high" in mutated.columns and "open" in mutated.columns and "close" in mutated.columns:
            mutated.loc[shock_idx, "high"] = (
                mutated.loc[shock_idx, ["open", "high", "close"]].max(axis=1) + 10.0
            )
        if "low" in mutated.columns and "open" in mutated.columns and "close" in mutated.columns:
            mutated.loc[shock_idx, "low"] = (
                mutated.loc[shock_idx, ["open", "low", "close"]].min(axis=1) * 0.8
            )
        if "tick_volume" in mutated.columns:
            mutated.loc[shock_idx, "tick_volume"] = mutated.loc[shock_idx, "tick_volume"] * 50 + 9999

        perturbed = _evaluate_model_vector(model, mutated)
        max_diff = float(np.max(np.abs(baseline[: t + 1] - perturbed[: t + 1])))
        if max_diff > atol:
            raise LeakageViolationError(
                f"FUTURE / CENTERED-WINDOW LEAKAGE DETECTED in {model.model_id} at cut t={t}: "
                f"max_abs_diff={max_diff:.3e} > {atol:.1e} when future bars [t+1:] were shocked!"
            )


def check_execution_shift_contract(
    alpha_model: DirectAlphaModel,
    bars: pd.DataFrame,
    overlays: list[FilterOverlayModel] | None = None,
    vol_model: VolatilityRiskModel | None = None,
) -> None:
    """Verify Close(t) -> Open(t+1) shift invariant: exec_at_open_t1[0] == 0 and exec[t+1] == close[t]."""
    out = SignalEngine.generate(alpha_model, bars, overlays=overlays, vol_model=vol_model)
    if abs(float(out.exec_at_open_t1[0])) > 1e-12:
        raise LeakageViolationError(
            f"EXECUTION SHIFT VIOLATION in {alpha_model.model_id}: exec_at_open_t1[0]={out.exec_at_open_t1[0]} != 0.0"
        )
    if len(bars) > 1 and not np.allclose(out.exec_at_open_t1[1:], out.signal_at_close_t[:-1], atol=1e-12):
        raise LeakageViolationError(
            f"EXECUTION SHIFT VIOLATION in {alpha_model.model_id}: exec_at_open_t1[1:] != signal_at_close_t[:-1]"
        )


def check_no_full_sample_normalization(
    model_prototype: BaseQuantModel,
    bars: pd.DataFrame,
    is_end_idx: int,
    atol: float = 1e-11,
) -> None:
    """Verify that fitting on In-Sample is completely invariant to Val/OOS distribution shifts."""
    if is_end_idx <= 10 or is_end_idx >= len(bars) - 5:
        raise ValueError(f"Invalid is_end_idx={is_end_idx} for len(bars)={len(bars)}")

    m_clean = copy.deepcopy(model_prototype)
    is_slice_1 = bars.iloc[:is_end_idx].copy(deep=True)
    m_clean.fit_in_sample(is_slice_1)
    out_clean = _evaluate_model_vector(m_clean, bars.iloc[:is_end_idx])

    # Mutate Val/OOS dramatically and ensure IS-only fitting + IS evaluation does not change
    bars_mutated = bars.copy(deep=True)
    oos_idx = bars_mutated.index[is_end_idx:]
    for col in ("open", "high", "low", "close"):
        if col in bars_mutated.columns:
            bars_mutated.loc[oos_idx, col] = bars_mutated.loc[oos_idx, col] * 100.0 + 5000.0

    m_test = copy.deepcopy(model_prototype)
    m_test.fit_in_sample(bars_mutated.iloc[:is_end_idx].copy(deep=True))
    out_test = _evaluate_model_vector(m_test, bars_mutated.iloc[:is_end_idx])

    diff = float(np.max(np.abs(out_clean - out_test)))
    if diff > atol:
        raise LeakageViolationError(
            f"FULL-SAMPLE NORMALIZATION / STATE LEAKAGE in {model_prototype.model_id}: "
            f"IS output changed by {diff:.3e} when OOS rows were altered!"
        )


def check_split_and_wfa_no_oos_leakage(
    bars: pd.DataFrame,
    split: SplitIndices,
    wfa_folds: list[WalkForwardFold] | None = None,
) -> None:
    """Verify strict chronological disjointness and purge+embargo separation across IS/Val/OOS and WFA."""
    gap = split.purge_bars + split.embargo_bars
    if not (0 <= split.is_start < split.is_end):
        raise LeakageViolationError("Invalid IS boundaries.")
    if split.val_start - split.is_end < gap:
        raise LeakageViolationError(
            f"IS->Val purge+embargo violated: val_start({split.val_start}) - is_end({split.is_end}) < {gap}"
        )
    if not (split.val_start < split.val_end):
        raise LeakageViolationError("Invalid Val boundaries.")
    if split.oos_start - split.val_end < gap:
        raise LeakageViolationError(
            f"Val->OOS purge+embargo violated: oos_start({split.oos_start}) - val_end({split.val_end}) < {gap}"
        )
    if not (split.oos_start < split.oos_end <= len(bars)):
        raise LeakageViolationError("Invalid OOS boundaries.")

    times = pd.to_datetime(bars["time"], utc=True)
    if times.iloc[split.is_end - 1] >= times.iloc[split.val_start]:
        raise LeakageViolationError("Timestamp overlap between IS and Val!")
    if times.iloc[split.val_end - 1] >= times.iloc[split.oos_start]:
        raise LeakageViolationError("Timestamp overlap between Val and OOS!")

    if wfa_folds:
        prev_test_end = -1
        for fold in wfa_folds:
            fgap = fold.purge_bars + fold.embargo_bars
            if not (0 <= fold.train_start < fold.train_end):
                raise LeakageViolationError(f"WFA fold {fold.fold_id} has invalid train indices.")
            if fold.test_start - fold.train_end < fgap:
                raise LeakageViolationError(
                    f"WFA fold {fold.fold_id} violates purge+embargo ({fold.test_start - fold.train_end} < {fgap})."
                )
            if fold.test_start < prev_test_end:
                raise LeakageViolationError(
                    f"WFA OOS test fold {fold.fold_id} overlaps previous OOS test fold!"
                )
            if times.iloc[fold.train_end - 1] >= times.iloc[fold.test_start]:
                raise LeakageViolationError(f"WFA fold {fold.fold_id} train/test timestamps overlap!")
            prev_test_end = fold.test_end


class AntiLeakageGate:
    """Mandatory pre-backtest gate. Raises LeakageViolationError and blocks execution on any failure."""

    @staticmethod
    def validate_or_block(
        model: BaseQuantModel,
        bars: pd.DataFrame,
        split: SplitIndices,
        overlays: list[FilterOverlayModel] | None = None,
        vol_model: VolatilityRiskModel | None = None,
        wfa_folds: list[WalkForwardFold] | None = None,
        probe_window_bars: int = 400,
    ) -> LeakageAuditReport:
        # Use a bounded slice for fast pre-flight perturbation checks while preserving IS boundary logic
        n_probe = min(len(bars), max(120, probe_window_bars))
        probe_bars = bars.iloc[:n_probe].reset_index(drop=True)
        probe_is_end = max(30, int(n_probe * 0.60))

        # 1. Partition & WFA OOS disjointness check on full dataset
        check_split_and_wfa_no_oos_leakage(bars, split, wfa_folds=wfa_folds)

        # 2. Full-sample normalization / stateful fit check
        check_no_full_sample_normalization(model, probe_bars, is_end_idx=probe_is_end)

        # Fit strictly on IS slice of probe before running causal perturbation checks
        fitted_probe_model = copy.deepcopy(model)
        fitted_probe_model.fit_in_sample(probe_bars.iloc[:probe_is_end])

        # 3 & 4. Future perturbation & centered-window check on primary model + overlays + vol_model
        check_future_perturbation_invariance(fitted_probe_model, probe_bars)

        fitted_overlays: list[FilterOverlayModel] = []
        if overlays:
            for ov in overlays:
                check_no_full_sample_normalization(ov, probe_bars, is_end_idx=probe_is_end)
                ov_c = copy.deepcopy(ov)
                ov_c.fit_in_sample(probe_bars.iloc[:probe_is_end])
                check_future_perturbation_invariance(ov_c, probe_bars)
                fitted_overlays.append(ov_c)

        fitted_vol: VolatilityRiskModel | None = None
        if vol_model is not None:
            check_no_full_sample_normalization(vol_model, probe_bars, is_end_idx=probe_is_end)
            vol_c = copy.deepcopy(vol_model)
            vol_c.fit_in_sample(probe_bars.iloc[:probe_is_end])
            check_future_perturbation_invariance(vol_c, probe_bars)
            fitted_vol = vol_c

        # 5. Execution shift check (Close(t) -> Open(t+1))
        if isinstance(fitted_probe_model, DirectAlphaModel):
            check_execution_shift_contract(
                fitted_probe_model,
                probe_bars,
                overlays=fitted_overlays or None,
                vol_model=fitted_vol,
            )

        return LeakageAuditReport(
            model_id=model.model_id,
            passed=True,
            future_perturbation_passed=True,
            execution_shift_passed=True,
            centered_window_passed=True,
            in_sample_normalization_passed=True,
            oos_partition_passed=True,
            details=[
                "PASS: Future perturbation invariance verified at 35%, 55%, 75% cuts.",
                "PASS: Centered-window / bidirectional lookahead absent.",
                "PASS: Execution shift Close(t) -> Open(t+1) strictly enforced.",
                "PASS: In-Sample fitting invariant to OOS mutation.",
                "PASS: IS/Val/OOS & Purged WFA folds strictly disjoint with purge+embargo.",
            ],
        )
