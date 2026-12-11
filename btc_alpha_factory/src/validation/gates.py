"""Layer 3C: Hard OOS Statistical Rejection Gates bridging `src/validation/multiple_testing.py`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

# Bridge directly to root `src/validation/multiple_testing.py`
REPO_ROOT = Path(__file__).resolve().parents[3]
ROOT_SRC = REPO_ROOT / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from validation.multiple_testing import (
    benjamini_hochberg_fdr,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    newey_west_one_sided_pvalue,
    whites_reality_check_bootstrap,
)

MIN_OOS_TRADES_BY_TF: Dict[str, int] = {
    "1m": 150,
    "5m": 100,
    "15m": 100,
    "30m": 50,
    "1h": 50,
    "4h": 30,
    "1d": 20,
}

BARS_PER_YEAR_BY_TF: Dict[str, float] = {
    "1m": 525_600.0,
    "5m": 105_120.0,
    "15m": 35_040.0,
    "30m": 17_520.0,
    "1h": 8_760.0,
    "4h": 2_190.0,
    "1d": 365.0,
}


@dataclass
class GateEvaluationResult:
    candidate_id: str
    alpha_family: str
    timeframe: str
    oos_trades: int
    oos_sharpe: float
    oos_pf_base_cost: float
    oos_pf_2x_stress: float
    oos_max_dd_pct: float
    dsr_prob: float
    pbo_cscv: float
    wrc_pvalue: float
    newey_west_pvalue: float
    bh_fdr_qvalue: float
    n_trials_effective: int
    verdict: str  # "PROMOTED" or "REJECTED"
    failed_gates: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_psi_reference_bins(
    X_is: np.ndarray,
    feature_names: Sequence[str],
    top_indices: Sequence[int],
    n_bins: int = 10,
) -> Dict[str, Dict[str, List[float]]]:
    """Compute In-Sample decile bin edges and proportions for live Feature PSI monitoring."""
    edges_map: Dict[str, List[float]] = {}
    props_map: Dict[str, List[float]] = {}
    q_grid = np.linspace(0.0, 1.0, int(n_bins) + 1)

    for idx in top_indices:
        name = str(feature_names[idx])
        vals = np.asarray(X_is[:, idx], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) < n_bins * 2:
            edges = np.linspace(-4.0, 4.0, n_bins + 1).tolist()
            props = [1.0 / n_bins] * n_bins
        else:
            edges_arr = np.quantile(vals, q_grid)
            # Ensure strictly increasing edges for np.histogram
            for i in range(1, len(edges_arr)):
                if edges_arr[i] <= edges_arr[i - 1]:
                    edges_arr[i] = edges_arr[i - 1] + 1e-6
            edges_arr[0] = -1e9
            edges_arr[-1] = 1e9
            counts, _ = np.histogram(vals, bins=edges_arr)
            props = (counts.astype(np.float64) / max(float(counts.sum()), 1.0)).tolist()
            edges = edges_arr.tolist()
        edges_map[name] = [round(float(x), 6) for x in edges]
        props_map[name] = [round(float(x), 6) for x in props]

    return {"bin_edges": edges_map, "bin_props": props_map}


def evaluate_candidate_gates(
    candidate_id: str,
    alpha_family: str,
    timeframe: str,
    oos_bar_returns: np.ndarray,
    oos_trades: int,
    oos_pf_base: float,
    oos_pf_2x: float,
    oos_max_dd_pct: float,
    pbo_cscv: float,
    wrc_pvalue: float,
    n_trials_effective: int = 64,
    bh_fdr_qvalue: float = 1.0,
) -> GateEvaluationResult:
    """Apply all 8 NON-NEGOTIABLE OOS rejection gates from `architecture.md` Section 6 Invariant 4."""
    min_tr = int(MIN_OOS_TRADES_BY_TF.get(timeframe, 100))
    bpy = float(BARS_PER_YEAR_BY_TF.get(timeframe, 35_040.0))

    r = np.asarray(oos_bar_returns, dtype=np.float64)
    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    # Time-invariant False Strategy benchmark std ~ 1 / sqrt(T_oos)
    trial_sr_std = 1.0 / max(np.sqrt(float(max(len(r), 30))), 1.0)

    dsr_res = compute_deflated_sharpe_ratio(
        returns=r,
        bars_per_year=bpy,
        oos_trades=int(oos_trades),
        n_trials=int(max(n_trials_effective, 2)),
        trial_sr_std_non_ann=trial_sr_std,
        min_oos_trades=min_tr,
    )
    nw_p = newey_west_one_sided_pvalue(r, oos_trades=int(oos_trades), max_lag=5)

    failed: List[str] = []
    if int(oos_trades) < min_tr:
        failed.append(f"MIN_OOS_TRADES ({oos_trades} < {min_tr})")
    if float(oos_pf_base) < 1.25:
        failed.append(f"OOS_PF_1X ({oos_pf_base:.3f} < 1.25)")
    if float(oos_pf_2x) < 1.15:
        failed.append(f"OOS_PF_2X_STRESS ({oos_pf_2x:.3f} < 1.15)")
    if float(oos_max_dd_pct) > 12.0:
        failed.append(f"OOS_MAX_DD ({oos_max_dd_pct:.2f}% > 12.0%)")
    if float(dsr_res.dsr_probability) < 0.95:
        failed.append(f"DSR ({dsr_res.dsr_probability:.4f} < 0.95)")
    if float(pbo_cscv) > 0.30:
        failed.append(f"PBO_CSCV ({pbo_cscv:.4f} > 0.30)")
    if float(wrc_pvalue) > 0.05:
        failed.append(f"WRC_P ({wrc_pvalue:.4f} > 0.05)")
    if float(nw_p) > 0.05:
        failed.append(f"NEWEY_WEST_P ({nw_p:.4f} > 0.05)")
    if float(bh_fdr_qvalue) > 0.10:
        failed.append(f"BH_FDR_Q ({bh_fdr_qvalue:.4f} > 0.10)")

    verdict = "PROMOTED" if len(failed) == 0 else "REJECTED"
    return GateEvaluationResult(
        candidate_id=candidate_id,
        alpha_family=alpha_family,
        timeframe=timeframe,
        oos_trades=int(oos_trades),
        oos_sharpe=round(float(dsr_res.sr_annualized), 4),
        oos_pf_base_cost=round(float(oos_pf_base), 4),
        oos_pf_2x_stress=round(float(oos_pf_2x), 4),
        oos_max_dd_pct=round(float(oos_max_dd_pct), 4),
        dsr_prob=round(float(dsr_res.dsr_probability), 4),
        pbo_cscv=round(float(pbo_cscv), 4),
        wrc_pvalue=round(float(wrc_pvalue), 4),
        newey_west_pvalue=round(float(nw_p), 6),
        bh_fdr_qvalue=round(float(bh_fdr_qvalue), 4),
        n_trials_effective=int(n_trials_effective),
        verdict=verdict,
        failed_gates=failed,
    )


def evaluate_batch_with_fdr(
    candidates: List[Dict[str, Any]],
    timeframe: str,
    n_trials_effective: int = 64,
) -> List[GateEvaluationResult]:
    """Compute CSCV PBO, White's Reality Check, and BH-FDR jointly across a candidate batch."""
    if not candidates:
        return []

    ret_cols = [np.asarray(c["oos_bar_returns"], dtype=np.float64) for c in candidates]
    min_len = min(len(x) for x in ret_cols)
    mat = np.column_stack([x[-min_len:] for x in ret_cols])  # (T, K)

    if mat.shape[1] >= 2:
        pbo_batch, _ = compute_cscv_pbo(mat, n_slices=8)
        wrc_pvals = whites_reality_check_bootstrap(mat, n_boot=300, avg_block_len=12, seed=2026)
    else:
        pbo_batch = 1.0
        wrc_pvals = np.array([1.0], dtype=np.float64)

    # First pass to collect Newey-West p-values for BH-FDR
    nw_pvals = [
        newey_west_one_sided_pvalue(c["oos_bar_returns"], oos_trades=int(c["oos_trades"]), max_lag=5)
        for c in candidates
    ]
    q_vals = benjamini_hochberg_fdr(nw_pvals)

    results: List[GateEvaluationResult] = []
    for i, c in enumerate(candidates):
        pbo_val = float(c.get("pbo_override", pbo_batch))
        res = evaluate_candidate_gates(
            candidate_id=str(c["candidate_id"]),
            alpha_family=str(c["alpha_family"]),
            timeframe=timeframe,
            oos_bar_returns=c["oos_bar_returns"],
            oos_trades=int(c["oos_trades"]),
            oos_pf_base=float(c["oos_pf_base"]),
            oos_pf_2x=float(c["oos_pf_2x"]),
            oos_max_dd_pct=float(c["oos_max_dd_pct"]),
            pbo_cscv=pbo_val,
            wrc_pvalue=float(wrc_pvals[i]),
            n_trials_effective=n_trials_effective,
            bh_fdr_qvalue=float(q_vals[i]),
        )
        results.append(res)
    return results
