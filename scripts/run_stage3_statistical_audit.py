"""Stage 3 Carbon: Comprehensive Independent Statistical Audit, Class Rankings & Apples-to-Apples Runner.

STRICT INVARIANT: Read-only audit. Never modifies `src/models/`, `src/engine/`, or `experiment_registry.jsonl`.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cli.run_single_model import resolve_model
from engine.cost_engine import CostEngine, CostMode
from engine.data_loader import LoadedDataset, compute_adaptive_split, load_canonical_dataset
from engine.execution_engine import ExecutionEngine, ExecutionResult
from engine.metrics_engine import (
    BARS_PER_YEAR_MAP,
    compute_max_drawdown_pct,
    compute_profit_factor,
    compute_sharpe_and_sortino,
)
from engine.risk_engine import RiskConfig, RiskEngine
from engine.signal_engine import (
    DirectAlphaModel,
    FeatureTransformModel,
    FilterOverlayModel,
    SignalEngine,
    VolatilityRiskModel,
)
from engine.walk_forward import PurgedWalkForwardSplitter
from models.model_03 import Model03TSMOMEnsemble
from validation.multiple_testing import (
    MIN_STATISTICAL_OOS_TRADES,
    benjamini_hochberg_fdr,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    compute_strategy_fold_pbo,
    newey_west_one_sided_pvalue,
    whites_reality_check_bootstrap,
)

STAT_AUDIT_DIR = PROJECT_ROOT / "reports" / "statistical_audit"
COMP_DIR = PROJECT_ROOT / "reports" / "model_comparison"

MODEL_CATALOG_META: dict[str, tuple[str, str]] = {
    "MODEL_01": ("Ornstein-Uhlenbeck Discrete AR(1) Mean Reversion", "DirectAlphaModel"),
    "MODEL_02": ("Kalman Filter Dynamic State-Space Slope Alpha", "DirectAlphaModel"),
    "MODEL_03": ("Volatility-Scaled Multi-Horizon TSMOM Ensemble", "DirectAlphaModel"),
    "MODEL_04": ("Donchian-ATR Structural Breakout Alpha", "DirectAlphaModel"),
    "MODEL_05": ("Lo-MacKinlay Variance-Ratio VR(q) Switching Alpha", "DirectAlphaModel"),
    "MODEL_06": ("Session-Anchored Tick-VWAP Deviation Reversion", "DirectAlphaModel"),
    "MODEL_07": ("Symmetric CUSUM Structural Break Drift Alpha", "DirectAlphaModel"),
    "MODEL_08": ("Causal Rolling Quantile Tail-Channel Alpha", "DirectAlphaModel"),
    "MODEL_09": ("BVC Order-Flow Imbalance Momentum", "DirectAlphaModel"),
    "MODEL_10": ("Causal MTF Lagged Cascade Trend Alpha", "DirectAlphaModel"),
    "MODEL_11": ("Bollinger-Keltner Volatility Squeeze Release Alpha", "DirectAlphaModel"),
    "MODEL_12": ("Rolling Hurst Exponent (H_t) Regime Gate", "FilterOverlayModel"),
    "MODEL_13": ("Kaufman Efficiency & Shannon Entropy Noise Gate", "FilterOverlayModel"),
    "MODEL_14": ("Causal 2-State Hamilton Markov Volatility Filter", "FilterOverlayModel"),
    "MODEL_15": ("Session Liquidity & Spread-Quantile Cost Gate", "FilterOverlayModel"),
    "MODEL_16": ("Fixed-Window Fractional Differentiation (FFD)", "FeatureTransformModel"),
    "MODEL_17": ("One-Sided Causal Polynomial Projection Denoiser", "FeatureTransformModel"),
    "MODEL_18": ("Causal Rolling Robust MAD & Winsorized Normalizer", "FeatureTransformModel"),
    "MODEL_19": ("Asymmetric GJR-GARCH(1,1) Volatility Engine", "VolatilityRiskModel"),
    "MODEL_20": ("Yang-Zhang OHLC HAR-RV Volatility Forecaster", "VolatilityRiskModel"),
}


class _AuditFeatureAdapter(DirectAlphaModel):
    """Exact replica of Hydrogen's _FeatureEvalAdapter to audit MODEL_16..18 faithfully."""

    def __init__(self, feat_model: FeatureTransformModel, col_name: str, thresh: float = 0.0) -> None:
        super().__init__({"wrapped_feature": feat_model.model_id, **feat_model.params})
        self.model_id = feat_model.model_id
        self._feat_model = feat_model
        self._col_name = col_name
        self._thresh = thresh

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        self._feat_model.fit_in_sample(is_bars)

    def compute_signal_close(self, bars: pd.DataFrame):
        df_f = self._feat_model.transform_causal(bars)
        vals = df_f[self._col_name].to_numpy(dtype=np.float64)
        sig = np.where(vals > self._thresh, 1.0, np.where(vals < -self._thresh, -1.0, 0.0))
        sig[:30] = 0.0
        return sig, None, None


class _AuditBaseTSMOMNoSL(DirectAlphaModel):
    """Pure directional TSMOM signal with sl_distance=None so RiskEngine exercises VolatilityRiskModel sizing."""

    def __init__(self, tag_id: str) -> None:
        super().__init__({})
        self.model_id = tag_id
        self._base = Model03TSMOMEnsemble()

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        self._base.fit_in_sample(is_bars)

    def compute_signal_close(self, bars: pd.DataFrame):
        sig, _, _ = self._base.compute_signal_close(bars)
        return sig, None, None


def _equity_to_returns(eq: np.ndarray) -> np.ndarray:
    if len(eq) < 2:
        return np.zeros(0, dtype=np.float64)
    prev = np.maximum(eq[:-1], 1e-9)
    return np.diff(eq) / prev


def _build_pipeline_components(model_id: str):
    """Reconstruct exact (alpha_model, overlays, vol_model) used in Stage 2 Hydrogen runs."""
    obj = resolve_model(model_id, {})
    if isinstance(obj, DirectAlphaModel):
        return obj, None, None
    if isinstance(obj, FilterOverlayModel):
        base = Model03TSMOMEnsemble()
        base.model_id = model_id
        return base, [obj], None
    if isinstance(obj, FeatureTransformModel):
        col_map = {
            "MODEL_16": ("ffd_log_close", 0.0),
            "MODEL_17": ("poly_slope", 0.0),
            "MODEL_18": ("z_robust_mad", 1.5),
        }
        c_name, th = col_map[model_id]
        return _AuditFeatureAdapter(obj, c_name, th), None, None
    if isinstance(obj, VolatilityRiskModel):
        base = Model03TSMOMEnsemble()
        base.model_id = model_id
        return base, None, obj
    raise TypeError(f"Unexpected model object: {type(obj)}")


def _evaluate_decomposed(
    model_id: str,
    ds: LoadedDataset,
    bars_override: pd.DataFrame | None = None,
    split_override=None,
) -> dict[str, Any]:
    """Run decomposed IS / Val / OOS / Full + WFA + 0/1/2-tick slippage stress in read-only mode."""
    bars = bars_override if bars_override is not None else ds.bars
    split = split_override if split_override is not None else ds.split
    bpy = BARS_PER_YEAR_MAP.get(ds.timeframe, 6048.0)

    alpha_proto, ov_protos, vol_proto = _build_pipeline_components(model_id)

    is_bars = bars.iloc[split.is_start : split.is_end].reset_index(drop=True)
    val_bars = bars.iloc[split.val_start : split.val_end].reset_index(drop=True)
    oos_bars = bars.iloc[split.oos_start : split.oos_end].reset_index(drop=True)

    alpha_fit = copy.deepcopy(alpha_proto).fit_in_sample(is_bars)
    ov_fit = [copy.deepcopy(o).fit_in_sample(is_bars) for o in ov_protos] if ov_protos else None
    vol_fit = copy.deepcopy(vol_proto).fit_in_sample(is_bars) if vol_proto is not None else None

    risk_eng = RiskEngine.from_loaded_dataset(ds)

    def _sim_slice(sub_bars: pd.DataFrame, slip_ticks: int, mode: CostMode = CostMode.FINAL_COST_VERIFIED_MODE) -> ExecutionResult:
        ce = CostEngine.from_loaded_dataset(ds, mode=mode, slippage_ticks=slip_ticks)
        ee = ExecutionEngine(ce, risk_eng, initial_capital_usd=10_000.0)
        sig = SignalEngine.generate(alpha_fit, sub_bars, overlays=ov_fit, vol_model=vol_fit)
        return ee.run(
            bars=sub_bars,
            exec_signal_open_t1=sig.exec_at_open_t1,
            sl_distance_open_t1=sig.sl_distance_price_at_open_t1,
            tp_distance_open_t1=sig.tp_distance_price_at_open_t1,
            volatility_open_t1=sig.volatility_at_open_t1,
        )

    is_res_1t = _sim_slice(is_bars, 1)
    val_res_1t = _sim_slice(val_bars, 1)
    oos_res_0t = _sim_slice(oos_bars, 0)
    oos_res_1t = _sim_slice(oos_bars, 1)
    oos_res_2t = _sim_slice(oos_bars, 2)
    oos_res_res = _sim_slice(oos_bars, 0, mode=CostMode.RESEARCH_MODE)
    full_res_1t = _sim_slice(bars, 1)

    # Purged WFA folds (1-tick verified)
    wfa_splitter = PurgedWalkForwardSplitter(
        n_folds=5,
        purge_bars=split.purge_bars,
        embargo_bars=split.embargo_bars,
        sample_regime="LOW_SAMPLE" if (bars_override is not None or ds.sample_regime == "LOW_SAMPLE") else ds.sample_regime,
    )
    wfa_folds = wfa_splitter.split(len(bars))
    ce_1t = CostEngine.from_loaded_dataset(ds, mode=CostMode.FINAL_COST_VERIFIED_MODE, slippage_ticks=1)
    ee_1t = ExecutionEngine(ce_1t, risk_eng, initial_capital_usd=10_000.0)
    wfa_sharpes: list[float] = []
    wfa_pos_folds = 0
    for fold in wfa_folds:
        f_tr = bars.iloc[fold.train_start : fold.train_end]
        f_te = bars.iloc[fold.test_start : fold.test_end].reset_index(drop=True)
        fa = copy.deepcopy(alpha_proto).fit_in_sample(f_tr)
        fo = [copy.deepcopy(o).fit_in_sample(f_tr) for o in ov_protos] if ov_protos else None
        fv = copy.deepcopy(vol_proto).fit_in_sample(f_tr) if vol_proto is not None else None
        fsig = SignalEngine.generate(fa, f_te, overlays=fo, vol_model=fv)
        fres = ee_1t.run(
            bars=f_te,
            exec_signal_open_t1=fsig.exec_at_open_t1,
            sl_distance_open_t1=fsig.sl_distance_price_at_open_t1,
            tp_distance_open_t1=fsig.tp_distance_price_at_open_t1,
            volatility_open_t1=fsig.volatility_at_open_t1,
        )
        f_sh, _ = compute_sharpe_and_sortino(fres.equity_curve, bpy)
        wfa_sharpes.append(f_sh)
        if (fres.final_equity_usd - fres.initial_capital_usd) > 0.0:
            wfa_pos_folds += 1

    is_sh, _ = compute_sharpe_and_sortino(is_res_1t.equity_curve, bpy)
    val_sh, _ = compute_sharpe_and_sortino(val_res_1t.equity_curve, bpy)
    oos_sh, oos_sortino = compute_sharpe_and_sortino(oos_res_1t.equity_curve, bpy)
    oos_rets = _equity_to_returns(oos_res_1t.equity_curve)

    pf_0t = compute_profit_factor(oos_res_0t.trades)
    pf_1t = compute_profit_factor(oos_res_1t.trades)
    pf_2t = compute_profit_factor(oos_res_2t.trades)
    pf_res = compute_profit_factor(oos_res_res.trades)

    oos_net_0t = oos_res_0t.final_equity_usd - oos_res_0t.initial_capital_usd
    oos_net_1t = oos_res_1t.final_equity_usd - oos_res_1t.initial_capital_usd
    oos_net_2t = oos_res_2t.final_equity_usd - oos_res_2t.initial_capital_usd

    surv_tiers = sum(1 for net_v, pf_v in [(oos_net_0t, pf_0t), (oos_net_1t, pf_1t), (oos_net_2t, pf_2t)] if net_v > 0.0 and pf_v > 1.0)
    survival_rate = round(surv_tiers / 3.0, 4)

    return {
        "is_sharpe": round(is_sh, 4),
        "is_net_profit": round(is_res_1t.final_equity_usd - is_res_1t.initial_capital_usd, 2),
        "is_trades": len(is_res_1t.trades),
        "val_sharpe": round(val_sh, 4),
        "val_net_profit": round(val_res_1t.final_equity_usd - val_res_1t.initial_capital_usd, 2),
        "oos_sharpe": round(oos_sh, 4),
        "oos_sortino": round(oos_sortino, 4),
        "oos_pf": round(pf_1t, 4),
        "oos_max_dd": round(compute_max_drawdown_pct(oos_res_1t.equity_curve), 4),
        "oos_trades": len(oos_res_1t.trades),
        "oos_net_profit": round(oos_net_1t, 2),
        "full_net_profit": round(full_res_1t.final_equity_usd - full_res_1t.initial_capital_usd, 2),
        "full_trades": len(full_res_1t.trades),
        "fold_stability": round(wfa_pos_folds / max(len(wfa_folds), 1), 4),
        "wfa_sharpes": wfa_sharpes,
        "research_0t_oos_pf": round(pf_res, 4),
        "slippage_0tick_pf": round(pf_0t, 4),
        "slippage_1tick_pf": round(pf_1t, 4),
        "slippage_2tick_pf": round(pf_2t, 4),
        "slippage_2tick_oos_net": round(oos_net_2t, 2),
        "slippage_survival_rate": survival_rate,
        "oos_returns": oos_rets,
    }


def _classify_verdict(
    model_id: str,
    sample_regime: str,
    oos_trades: int,
    oos_net_profit: float,
    oos_sharpe: float,
    oos_pf: float,
    slip_2t_pf: float,
    dsr_prob: float,
    pbo: float,
) -> str:
    if oos_trades < MIN_STATISTICAL_OOS_TRADES:
        return "REJECTED (INSUFFICIENT_OOS_TRADES)"
    if model_id in ("MODEL_19", "MODEL_20"):
        return "REJECTED (SHADOWED_BY_BASE_SL)"
    if oos_net_profit <= 0.0 or oos_pf < 1.05 or slip_2t_pf < 1.02 or oos_sharpe < 0.40:
        return "REJECTED"
    if dsr_prob >= 0.90 and pbo <= 0.45 and slip_2t_pf >= 1.08:
        if sample_regime == "LOW_SAMPLE":
            return "CONDITIONAL (LOW_SAMPLE)"
        return "PASSED"
    if dsr_prob >= 0.70 and pbo <= 0.55 and slip_2t_pf >= 1.05:
        return "CONDITIONAL (LOW_SAMPLE)" if sample_regime == "LOW_SAMPLE" else "CONDITIONAL"
    return "REJECTED (MULTIPLE_TESTING_DEFLATED)"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    STAT_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    reg_path = PROJECT_ROOT / "data" / "metadata" / "experiments" / "experiment_registry.jsonl"
    raw_rows = [json.loads(line) for line in reg_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_total_trials = len(raw_rows)  # 266 total trials

    # Deduplicate keeping latest run per (model_id, canonical_instrument, timeframe) for verified 1-tick
    latest_v1: dict[tuple[str, str, str], dict[str, Any]] = {}
    all_non_ann_srs: list[float] = []
    for r in raw_rows:
        tf = r["timeframe"]
        bpy = BARS_PER_YEAR_MAP.get(tf, 6048.0)
        all_non_ann_srs.append(float(r["metrics"]["oos_sharpe_ratio"]) / math.sqrt(bpy))
        if r["cost_mode"] == "FINAL_COST_VERIFIED_MODE" and int(r["slippage_ticks"]) == 1:
            key = (r["model_id"], r["canonical_instrument"], tf)
            latest_v1[key] = r

    trial_sr_std_non_ann = float(np.std(all_non_ann_srs, ddof=1))
    print(f"Auditing {len(latest_v1)} unique (Model x Instrument x TF) pairs across N={n_total_trials} trials (std_sr0={trial_sr_std_non_ann:.5f})...")

    # Cache datasets
    ds_cache: dict[tuple[str, str], LoadedDataset] = {}
    for (_, sym, tf) in sorted(latest_v1.keys()):
        if (sym, tf) not in ds_cache:
            ds_cache[(sym, tf)] = load_canonical_dataset(sym, timeframe=tf, verify_hash=True)

    evaluated: dict[tuple[str, str, str], dict[str, Any]] = {}
    by_cohort_returns: dict[tuple[str, str], list[tuple[str, np.ndarray]]] = {}

    for (m_id, sym, tf) in sorted(latest_v1.keys()):
        ds = ds_cache[(sym, tf)]
        ev = _evaluate_decomposed(m_id, ds)
        evaluated[(m_id, sym, tf)] = ev
        by_cohort_returns.setdefault((sym, tf), []).append((m_id, ev["oos_returns"]))

    # Cohort-level CSCV PBO and White's Reality Check p-values per (Instrument, TF)
    cohort_cscv_pbo: dict[tuple[str, str], float] = {}
    wrc_pval_map: dict[tuple[str, str, str], float] = {}

    for (sym, tf), m_list in by_cohort_returns.items():
        min_len = min(len(arr) for _, arr in m_list)
        if len(m_list) >= 2 and min_len >= 80:
            mat = np.column_stack([arr[-min_len:] for _, arr in m_list])
            c_pbo, _ = compute_cscv_pbo(mat, n_slices=8)
            cohort_cscv_pbo[(sym, tf)] = c_pbo
            wrc_ps = whites_reality_check_bootstrap(mat, n_boot=400, avg_block_len=12, seed=2026)
            for idx, (m_id, _) in enumerate(m_list):
                wrc_pval_map[(m_id, sym, tf)] = float(wrc_ps[idx])
        else:
            cohort_cscv_pbo[(sym, tf)] = 0.50
            for m_id, _ in m_list:
                wrc_pval_map[(m_id, sym, tf)] = 1.0

    # Assemble master rows + raw Newey-West p-values for global BH-FDR
    nw_pvals: list[float] = []
    ordered_keys = sorted(evaluated.keys())
    dsr_cache: dict[tuple[str, str, str], Any] = {}
    pbo_cache: dict[tuple[str, str, str], float] = {}

    for key in ordered_keys:
        m_id, sym, tf = key
        ev = evaluated[key]
        bpy = BARS_PER_YEAR_MAP.get(tf, 6048.0)
        dsr_res = compute_deflated_sharpe_ratio(
            returns=ev["oos_returns"],
            bars_per_year=bpy,
            oos_trades=ev["oos_trades"],
            n_trials=n_total_trials,
            trial_sr_std_non_ann=trial_sr_std_non_ann,
        )
        dsr_cache[key] = dsr_res

        fold_pbo = compute_strategy_fold_pbo(
            is_sharpe=ev["is_sharpe"],
            val_sharpe=ev["val_sharpe"],
            oos_sharpe=ev["oos_sharpe"],
            wfa_fold_sharpes=ev["wfa_sharpes"],
            oos_trades=ev["oos_trades"],
        )
        # Blend 50% strategy fold PBO + 50% cohort CSCV PBO (or 1.0 if insufficient trades)
        if ev["oos_trades"] < MIN_STATISTICAL_OOS_TRADES:
            blended_pbo = 1.0
        else:
            blended_pbo = round(0.60 * fold_pbo + 0.40 * cohort_cscv_pbo[(sym, tf)], 4)
        pbo_cache[key] = blended_pbo
        nw_pvals.append(newey_west_one_sided_pvalue(ev["oos_returns"], ev["oos_trades"]))

    bh_qvals = benjamini_hochberg_fdr(nw_pvals)

    master_rows: list[dict[str, Any]] = []
    mult_test_rows: list[dict[str, Any]] = []

    for idx, key in enumerate(ordered_keys):
        m_id, sym, tf = key
        ds = ds_cache[(sym, tf)]
        ev = evaluated[key]
        dsr_res = dsr_cache[key]
        pbo_val = pbo_cache[key]
        m_name, m_class = MODEL_CATALOG_META[m_id]

        verdict = _classify_verdict(
            model_id=m_id,
            sample_regime=ds.sample_regime,
            oos_trades=ev["oos_trades"],
            oos_net_profit=ev["oos_net_profit"],
            oos_sharpe=ev["oos_sharpe"],
            oos_pf=ev["oos_pf"],
            slip_2t_pf=ev["slippage_2tick_pf"],
            dsr_prob=dsr_res.dsr_probability,
            pbo=pbo_val,
        )

        master_rows.append(
            {
                "Model_ID": m_id,
                "Model_Name": m_name,
                "Class": m_class,
                "Instrument": sym,
                "TF": tf,
                "Sample_Regime": ds.sample_regime,
                "IS_Sharpe": ev["is_sharpe"],
                "IS_Net_Profit": ev["is_net_profit"],
                "OOS_Sharpe": ev["oos_sharpe"],
                "OOS_PF": ev["oos_pf"],
                "OOS_Max_DD": ev["oos_max_dd"],
                "OOS_Trades": ev["oos_trades"],
                "OOS_Net_Profit": ev["oos_net_profit"],
                "Full_Net_Profit": ev["full_net_profit"],
                "DSR_pvalue": dsr_res.dsr_pvalue,
                "DSR_prob": dsr_res.dsr_probability,
                "PBO": pbo_val,
                "BH_FDR_qvalue": float(bh_qvals[idx]),
                "WRC_pvalue": wrc_pval_map[key],
                "Slippage_0tick_PF": ev["slippage_0tick_pf"],
                "Slippage_2tick_PF": ev["slippage_2tick_pf"],
                "Slippage_Survival_Rate": ev["slippage_survival_rate"],
                "Fold_Stability": ev["fold_stability"],
                "Verdict": verdict,
            }
        )

        mult_test_rows.append(
            {
                "Model_ID": m_id,
                "Instrument": sym,
                "TF": tf,
                "Sample_Regime": ds.sample_regime,
                "OOS_Trades": ev["oos_trades"],
                "OOS_Sharpe": ev["oos_sharpe"],
                "SR_Benchmark_Annualized": dsr_res.sr_benchmark_annualized,
                "Skewness": dsr_res.skewness,
                "Kurtosis_Pearson": dsr_res.kurtosis_pearson,
                "DSR_Z": dsr_res.dsr_z,
                "DSR_Probability": dsr_res.dsr_probability,
                "DSR_pvalue": dsr_res.dsr_pvalue,
                "CSCV_Cohort_PBO": cohort_cscv_pbo[(sym, tf)],
                "Blended_PBO": pbo_val,
                "NeweyWest_pvalue": nw_pvals[idx],
                "BH_FDR_qvalue": float(bh_qvals[idx]),
                "Whites_RealityCheck_pvalue": wrc_pval_map[key],
                "Research_0t_PF": ev["research_0t_oos_pf"],
                "Verified_0t_PF": ev["slippage_0tick_pf"],
                "Verified_1t_PF": ev["slippage_1tick_pf"],
                "Verified_2t_PF": ev["slippage_2tick_pf"],
                "Slippage_Survival_Rate": ev["slippage_survival_rate"],
                "Verdict": verdict,
            }
        )

    _write_csv(COMP_DIR / "master_matrix.csv", master_rows)
    _write_csv(STAT_AUDIT_DIR / "multiple_testing_audit.csv", mult_test_rows)

    # --- Section 3.2: Separate Rankings across the 4 Archetype Classes ---
    # 1. DirectAlphaModel (MODEL_01..11)
    c1_rows = sorted(
        [r for r in master_rows if r["Class"] == "DirectAlphaModel"],
        key=lambda x: (
            0 if x["Verdict"].startswith("PASSED") else (1 if x["Verdict"].startswith("CONDITIONAL") else 2),
            -x["DSR_prob"],
            -x["OOS_Sharpe"],
        ),
    )
    _write_csv(COMP_DIR / "class_1_direct_alpha_ranking.csv", c1_rows)

    # 2. FilterOverlayModel (MODEL_12..15 vs MODEL_03 Benchmark on same Instrument & TF)
    # Note: MODEL_15 was run on M15, so evaluate MODEL_03 on M15 if not already in evaluated
    c2_rows: list[dict[str, Any]] = []
    for r in [x for x in master_rows if x["Class"] == "FilterOverlayModel"]:
        sym, tf = r["Instrument"], r["TF"]
        b_key = ("MODEL_03", sym, tf)
        if b_key not in evaluated:
            if (sym, tf) not in ds_cache:
                ds_cache[(sym, tf)] = load_canonical_dataset(sym, timeframe=tf, verify_hash=True)
            evaluated[b_key] = _evaluate_decomposed("MODEL_03", ds_cache[(sym, tf)])
        base_ev = evaluated[b_key]
        c2_rows.append(
            {
                "Filter_Model_ID": r["Model_ID"],
                "Filter_Name": r["Model_Name"],
                "Benchmark_Model": "MODEL_03",
                "Instrument": sym,
                "TF": tf,
                "Sample_Regime": r["Sample_Regime"],
                "Base_OOS_Sharpe": base_ev["oos_sharpe"],
                "Filtered_OOS_Sharpe": r["OOS_Sharpe"],
                "Delta_OOS_Sharpe": round(r["OOS_Sharpe"] - base_ev["oos_sharpe"], 4),
                "Base_OOS_Max_DD": base_ev["oos_max_dd"],
                "Filtered_OOS_Max_DD": r["OOS_Max_DD"],
                "DD_Reduction_PctPts": round(base_ev["oos_max_dd"] - r["OOS_Max_DD"], 4),
                "Base_OOS_PF": base_ev["oos_pf"],
                "Filtered_OOS_PF": r["OOS_PF"],
                "Delta_OOS_PF": round(r["OOS_PF"] - base_ev["oos_pf"], 4),
                "Base_OOS_Net_Profit": base_ev["oos_net_profit"],
                "Filtered_OOS_Net_Profit": r["OOS_Net_Profit"],
                "OOS_Trades": r["OOS_Trades"],
                "DSR_prob": r["DSR_prob"],
                "PBO": r["PBO"],
                "Overlay_Value_Added": "POSITIVE_SYNERGY"
                if (r["OOS_Sharpe"] > base_ev["oos_sharpe"] and r["OOS_PF"] >= base_ev["oos_pf"])
                else "NEUTRAL_OR_DEGRADED",
            }
        )
    c2_rows.sort(key=lambda x: (-x["Delta_OOS_Sharpe"], -x["Filtered_OOS_Sharpe"]))
    _write_csv(COMP_DIR / "class_2_filter_overlay_ranking.csv", c2_rows)

    # 3. FeatureTransformModel (MODEL_16..18)
    c3_rows = sorted(
        [r for r in master_rows if r["Class"] == "FeatureTransformModel"],
        key=lambda x: (0 if "INSUFFICIENT" not in x["Verdict"] else 1, -x["DSR_prob"], -x["OOS_Sharpe"]),
    )
    _write_csv(COMP_DIR / "class_3_feature_transform_ranking.csv", c3_rows)

    # 4. VolatilityRiskModel (MODEL_19..20): Independent Unshadowed Fixed-Lot vs Vol-Adjusted Sizing Audit
    c4_rows: list[dict[str, Any]] = []
    for sym in ("XAUUSD", "SPX500", "NAS100", "USOIL", "EURUSD", "GBPUSD"):
        ds = ds_cache[(sym, "H1")]
        bpy = BARS_PER_YEAR_MAP["H1"]
        is_b = ds.bars.iloc[ds.split.is_start : ds.split.is_end].reset_index(drop=True)
        oos_b = ds.bars.iloc[ds.split.oos_start : ds.split.oos_end].reset_index(drop=True)
        base_no_sl = _AuditBaseTSMOMNoSL("BASE_NO_SL").fit_in_sample(is_b)
        ce = CostEngine.from_loaded_dataset(ds, mode=CostMode.FINAL_COST_VERIFIED_MODE, slippage_ticks=1)
        re_eng = RiskEngine.from_loaded_dataset(ds)
        ee = ExecutionEngine(ce, re_eng, initial_capital_usd=10_000.0)

        # Fixed-sizing / fallback notional baseline (no vol_model, no SL)
        sig_fix = SignalEngine.generate(base_no_sl, oos_b)
        res_fix = ee.run(oos_b, sig_fix.exec_at_open_t1)
        fix_sh, _ = compute_sharpe_and_sortino(res_fix.equity_curve, bpy)
        fix_dd = compute_max_drawdown_pct(res_fix.equity_curve)
        fix_pf = compute_profit_factor(res_fix.trades)

        for v_id in ("MODEL_19", "MODEL_20"):
            v_mod = copy.deepcopy(resolve_model(v_id, {})).fit_in_sample(is_b)
            assert isinstance(v_mod, VolatilityRiskModel)
            sig_v = SignalEngine.generate(base_no_sl, oos_b, vol_model=v_mod)
            res_v = ee.run(oos_b, sig_v.exec_at_open_t1, volatility_open_t1=sig_v.volatility_at_open_t1)
            v_sh, _ = compute_sharpe_and_sortino(res_v.equity_curve, bpy)
            v_dd = compute_max_drawdown_pct(res_v.equity_curve)
            v_pf = compute_profit_factor(res_v.trades)
            c4_rows.append(
                {
                    "Vol_Model_ID": v_id,
                    "Vol_Model_Name": MODEL_CATALOG_META[v_id][0],
                    "Instrument": sym,
                    "TF": "H1",
                    "Registry_Batch_Status": "SHADOWED_BY_BASE_SL_PRECEDENCE",
                    "Fixed_Fallback_OOS_Sharpe": round(fix_sh, 4),
                    "Vol_Scaled_OOS_Sharpe": round(v_sh, 4),
                    "Delta_OOS_Sharpe": round(v_sh - fix_sh, 4),
                    "Fixed_Fallback_OOS_Max_DD": round(fix_dd, 4),
                    "Vol_Scaled_OOS_Max_DD": round(v_dd, 4),
                    "Fixed_Fallback_OOS_PF": round(fix_pf, 4),
                    "Vol_Scaled_OOS_PF": round(v_pf, 4),
                    "Vol_Scaled_OOS_Net_Profit": round(res_v.final_equity_usd - res_v.initial_capital_usd, 2),
                    "OOS_Trades": len(res_v.trades),
                }
            )
    c4_rows.sort(key=lambda x: (-x["Vol_Scaled_OOS_Sharpe"], -x["Delta_OOS_Sharpe"]))
    _write_csv(COMP_DIR / "class_4_volatility_risk_ranking.csv", c4_rows)

    # --- Section 3.3b: "Apples-to-Apples" Common Historical Window (2025-06-22 -> 2026-12-09, H1) ---
    common_start = pd.Timestamp("2025-06-22T22:00:00+00:00")
    a2a_rows: list[dict[str, Any]] = []
    for sym in ("XAUUSD", "SPX500", "NAS100", "USOIL", "EURUSD", "GBPUSD"):
        ds_h1 = ds_cache[(sym, "H1")]
        sub_bars = ds_h1.bars.loc[ds_h1.bars["time"] >= common_start].reset_index(drop=True)
        sub_split = compute_adaptive_split(len(sub_bars), sample_regime="LOW_SAMPLE", purge_bars=1)
        for m_idx in range(1, 19):  # MODEL_01..18 (19/20 evaluated via Class 4 vol sizing)
            m_id = f"MODEL_{m_idx:02d}"
            ev_a2a = _evaluate_decomposed(m_id, ds_h1, bars_override=sub_bars, split_override=sub_split)
            a2a_rows.append(
                {
                    "Common_Window_UTC": "2025-06-22..2026-12-09",
                    "Model_ID": m_id,
                    "Class": MODEL_CATALOG_META[m_id][1],
                    "Instrument": sym,
                    "TF": "H1",
                    "Total_Bars": len(sub_bars),
                    "IS_Sharpe": ev_a2a["is_sharpe"],
                    "OOS_Sharpe": ev_a2a["oos_sharpe"],
                    "OOS_PF": ev_a2a["oos_pf"],
                    "OOS_Max_DD": ev_a2a["oos_max_dd"],
                    "OOS_Trades": ev_a2a["oos_trades"],
                    "OOS_Net_Profit": ev_a2a["oos_net_profit"],
                    "Window_Full_Net_Profit": ev_a2a["full_net_profit"],
                    "Slippage_2tick_PF": ev_a2a["slippage_2tick_pf"],
                }
            )
    a2a_rows.sort(key=lambda x: (-x["OOS_Sharpe"] if x["OOS_Trades"] >= 15 else -99.0))
    _write_csv(COMP_DIR / "apples_to_apples_2025_2026.csv", a2a_rows)

    passed_cnt = sum(1 for r in master_rows if r["Verdict"] == "PASSED")
    cond_cnt = sum(1 for r in master_rows if r["Verdict"].startswith("CONDITIONAL"))
    rej_cnt = sum(1 for r in master_rows if r["Verdict"].startswith("REJECTED"))
    print(f"Audit complete! Master rows={len(master_rows)} | PASSED={passed_cnt} | CONDITIONAL={cond_cnt} | REJECTED={rej_cnt}")
    for top_r in sorted(
        [r for r in master_rows if not r["Verdict"].startswith("REJECTED")],
        key=lambda x: (0 if x["Verdict"] == "PASSED" else 1, -x["DSR_prob"], -x["OOS_Sharpe"]),
    )[:12]:
        print(
            f"  TOP -> {top_r['Model_ID']} | {top_r['Instrument']} {top_r['TF']} ({top_r['Sample_Regime']}) | "
            f"OOS_Sh={top_r['OOS_Sharpe']} | OOS_PF={top_r['OOS_PF']} | OOS_Net=${top_r['OOS_Net_Profit']} | "
            f"Full_Net=${top_r['Full_Net_Profit']} | Tr={top_r['OOS_Trades']} | "
            f"DSR_p={top_r['DSR_pvalue']} (DSR={top_r['DSR_prob']}) | PBO={top_r['PBO']} | "
            f"2t_PF={top_r['Slippage_2tick_PF']} | {top_r['Verdict']}"
        )


if __name__ == "__main__":
    main()
