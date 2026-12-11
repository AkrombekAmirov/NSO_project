"""Standardized Single-Model Execution CLI Template for Stage 2+ (Models 01..20).

Enforces the mandatory institutional pipeline:
1. Verify Phase A BACKTEST_READY gate & SHA-256 hash against `data_manifest.json`.
2. Instantiate registered model plugin (`MODEL_01`..`MODEL_20` to be added in Stage 2+).
3. Run `AntiLeakageGate.validate_or_block(...)` — aborts immediately on any leakage!
4. Fit strictly on In-Sample (`bars[is_start:is_end]`), evaluate IS/Val/OOS + Purged WFA.
5. Run across 0, 1, 2 tick slippage stress scenarios in `FINAL_COST_VERIFIED_MODE` (or `RESEARCH_MODE`).
6. Compute canonical 23 metrics and checkpoint to `ExperimentRegistry` & `EXPERIMENT_LOG.md`.

NOTE: Per Stage 1 Carbon rules, ZERO implementations of MODEL_01..MODEL_20 exist yet.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from engine.cost_engine import CostEngine, CostMode, VALID_SLIPPAGE_STRESS_TICKS
from engine.data_loader import LoadedDataset, load_canonical_dataset, load_preflight_gate
from engine.execution_engine import ExecutionEngine, ExecutionResult
from engine.experiment_registry import ExperimentRecord, ExperimentRegistry
from engine.hardware import detect_hardware_status
from engine.metrics_engine import MetricsEngine, UnifiedMetrics23
from engine.risk_engine import RiskConfig, RiskEngine
from engine.signal_engine import (
    DirectAlphaModel,
    FilterOverlayModel,
    SignalEngine,
    VolatilityRiskModel,
)
from engine.walk_forward import PurgedWalkForwardSplitter
from validation.leakage_tests import AntiLeakageGate

MODEL_REGISTRY: dict[str, Callable[[dict[str, Any]], DirectAlphaModel]] = {}


def register_model(model_id: str, factory_fn: Callable[[dict[str, Any]], DirectAlphaModel]) -> None:
    """Plugin hook for Stage 2+ models (`MODEL_01`..`MODEL_20`)."""
    MODEL_REGISTRY[model_id] = factory_fn


def resolve_model(model_id: str, params: dict[str, Any]) -> DirectAlphaModel:
    """Resolve registered model or dynamically import `models.<model_id_lower>` in Stage 2+."""
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id](params)
    mod_name = f"models.{model_id.lower()}"
    try:
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "build_model"):
            return mod.build_model(params)
    except ModuleNotFoundError:
        pass
    raise LookupError(
        f"Model '{model_id}' is not implemented yet. "
        "Stage 1 (Carbon) prepares infrastructure only; Stage 2 (Hydrogen+) implements MODEL_01..MODEL_20."
    )


def run_validated_backtest_pipeline(
    alpha_model: DirectAlphaModel,
    dataset: LoadedDataset,
    cost_mode: CostMode = CostMode.FINAL_COST_VERIFIED_MODE,
    slippage_ticks: int = 0,
    overlays: list[FilterOverlayModel] | None = None,
    vol_model: VolatilityRiskModel | None = None,
    initial_capital_usd: float = 10_000.0,
    risk_cfg: RiskConfig | None = None,
    persist_checkpoint: bool = True,
    registry: ExperimentRegistry | None = None,
) -> tuple[UnifiedMetrics23, ExecutionResult, ExperimentRecord | None]:
    """Execute the full leakage-gated, IS-fitted, OOS + Purged-WFA backtest pipeline for one model."""
    wfa_splitter = PurgedWalkForwardSplitter(
        n_folds=5,
        purge_bars=dataset.split.purge_bars,
        embargo_bars=dataset.split.embargo_bars,
        sample_regime=dataset.sample_regime,
    )
    wfa_folds = wfa_splitter.split(len(dataset.bars))

    # 1. MANDATORY ANTI-LEAKAGE HARD GATE (raises LeakageViolationError on failure)
    leakage_report = AntiLeakageGate.validate_or_block(
        model=alpha_model,
        bars=dataset.bars,
        split=dataset.split,
        overlays=overlays,
        vol_model=vol_model,
        wfa_folds=wfa_folds,
    )

    # 2. Fit strictly on In-Sample slice ONLY
    model_run = copy.deepcopy(alpha_model)
    is_bars = dataset.bars.iloc[dataset.split.is_start : dataset.split.is_end]
    model_run.fit_in_sample(is_bars)

    ov_runs: list[FilterOverlayModel] | None = None
    if overlays:
        ov_runs = []
        for ov in overlays:
            ov_c = copy.deepcopy(ov)
            ov_c.fit_in_sample(is_bars)
            ov_runs.append(ov_c)

    vol_run: VolatilityRiskModel | None = None
    if vol_model is not None:
        vol_run = copy.deepcopy(vol_model)
        vol_run.fit_in_sample(is_bars)

    # 3. Generate causal signals on full series and OOS slice
    cost_eng = CostEngine.from_loaded_dataset(
        dataset, mode=cost_mode, slippage_ticks=slippage_ticks
    )
    risk_eng = RiskEngine.from_loaded_dataset(dataset)
    exec_eng = ExecutionEngine(cost_eng, risk_eng, initial_capital_usd=initial_capital_usd)

    full_sig = SignalEngine.generate(model_run, dataset.bars, overlays=ov_runs, vol_model=vol_run)
    full_res = exec_eng.run(
        bars=dataset.bars,
        exec_signal_open_t1=full_sig.exec_at_open_t1,
        sl_distance_open_t1=full_sig.sl_distance_price_at_open_t1,
        tp_distance_open_t1=full_sig.tp_distance_price_at_open_t1,
        volatility_open_t1=full_sig.volatility_at_open_t1,
        risk_cfg=risk_cfg,
    )

    # Dedicated OOS slice evaluation (zero carry-over from IS/Val)
    oos_bars = dataset.bars.iloc[dataset.split.oos_start : dataset.split.oos_end].reset_index(drop=True)
    oos_sig = SignalEngine.generate(model_run, oos_bars, overlays=ov_runs, vol_model=vol_run)
    oos_res = exec_eng.run(
        bars=oos_bars,
        exec_signal_open_t1=oos_sig.exec_at_open_t1,
        sl_distance_open_t1=oos_sig.sl_distance_price_at_open_t1,
        tp_distance_open_t1=oos_sig.tp_distance_price_at_open_t1,
        volatility_open_t1=oos_sig.volatility_at_open_t1,
        risk_cfg=risk_cfg,
    )

    # 4. Purged Walk-Forward Analysis across folds
    wfa_results: list[ExecutionResult] = []
    for fold in wfa_folds:
        f_train = dataset.bars.iloc[fold.train_start : fold.train_end]
        f_test = dataset.bars.iloc[fold.test_start : fold.test_end].reset_index(drop=True)

        f_model = copy.deepcopy(alpha_model)
        f_model.fit_in_sample(f_train)
        f_ovs = None
        if overlays:
            f_ovs = [copy.deepcopy(o).fit_in_sample(f_train) for o in overlays]  # type: ignore[misc]
        f_vol = copy.deepcopy(vol_model).fit_in_sample(f_train) if vol_model is not None else None  # type: ignore[assignment]

        f_sig = SignalEngine.generate(f_model, f_test, overlays=f_ovs, vol_model=f_vol)
        f_res = exec_eng.run(
            bars=f_test,
            exec_signal_open_t1=f_sig.exec_at_open_t1,
            sl_distance_open_t1=f_sig.sl_distance_price_at_open_t1,
            tp_distance_open_t1=f_sig.tp_distance_price_at_open_t1,
            volatility_open_t1=f_sig.volatility_at_open_t1,
            risk_cfg=risk_cfg,
        )
        wfa_results.append(f_res)

    # 5. Compute canonical 23 metrics
    metrics23 = MetricsEngine.compute(
        full_result=full_res,
        bars_time_utc=dataset.bars["time"],
        timeframe=dataset.timeframe,
        oos_result=oos_res,
        wfa_fold_results=wfa_results,
    )

    rec: ExperimentRecord | None = None
    if persist_checkpoint:
        gate = load_preflight_gate()
        reg = registry or ExperimentRegistry()
        rec = reg.register(
            model_id=alpha_model.model_id,
            model_role=alpha_model.role.value,
            canonical_instrument=dataset.canonical_instrument,
            mt5_symbol=dataset.mt5_symbol,
            timeframe=dataset.timeframe,
            sample_regime=dataset.sample_regime,
            cost_mode=cost_mode.value,
            slippage_ticks=slippage_ticks,
            params=alpha_model.params,
            dataset_sha256=dataset.sha256,
            data_manifest_sha256=str(gate["data_manifest_sha256"]),
            anti_leakage_passed=leakage_report.passed,
            metrics=metrics23,
        )

    return metrics23, full_res, rec


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Institutional Single-Model Backtest CLI Runner (Stage 1 Carbon Infrastructure)"
    )
    p.add_argument("--model-id", required=False, default="NONE", help="e.g. MODEL_01 (Stage 2+)")
    p.add_argument("--instrument", default="XAUUSD", help="Canonical instrument (XAUUSD, EURUSD, etc.)")
    p.add_argument("--timeframe", default="H1", choices=["M1", "M5", "M15", "M30", "H1", "H4", "D1"])
    p.add_argument(
        "--cost-mode",
        default=CostMode.FINAL_COST_VERIFIED_MODE.value,
        choices=[m.value for m in CostMode],
    )
    p.add_argument(
        "--slippage-ticks",
        type=int,
        default=0,
        choices=list(VALID_SLIPPAGE_STRESS_TICKS),
        help="Adverse slippage stress scenario per side (0, 1, or 2 ticks)",
    )
    p.add_argument("--params-json", default="{}", help="JSON dict of model parameters")
    p.add_argument(
        "--check-infra",
        action="store_true",
        help="Verify hardware, preflight gate, and dataset SHA-256 without running a model",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    hw = detect_hardware_status()
    ds = load_canonical_dataset(args.instrument, timeframe=args.timeframe, verify_hash=True)

    if args.check_infra:
        info = {
            "status": "INFRASTRUCTURE_READY",
            "hardware_backend": hw.active_backend,
            "numba_available": hw.numba_available,
            "gpu_name": hw.gpu_name,
            "vram_cap_gb": hw.vram_cap_bytes / (1024**3),
            "instrument": ds.canonical_instrument,
            "mt5_symbol": ds.mt5_symbol,
            "timeframe": ds.timeframe,
            "sample_regime": ds.sample_regime,
            "bars_loaded": len(ds.bars),
            "sha256_verified": ds.sha256,
        }
        print(json.dumps(info, indent=2))
        return 0

    params = json.loads(args.params_json)
    model = resolve_model(args.model_id, params)
    metrics, _, rec = run_validated_backtest_pipeline(
        alpha_model=model,
        dataset=ds,
        cost_mode=CostMode(args.cost_mode),
        slippage_ticks=args.slippage_ticks,
    )
    print(
        json.dumps(
            {
                "experiment_id": rec.experiment_id if rec else None,
                "model_id": model.model_id,
                "metrics": metrics.to_dict(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
