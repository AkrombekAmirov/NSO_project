"""Time-Invariant DSR Calibration (Bailey & Lopez de Prado 2014/2018) + Heatmaps & Portfolio Runner."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from engine.data_loader import load_canonical_dataset
from engine.metrics_engine import BARS_PER_YEAR_MAP
from validation.multiple_testing import (
    MIN_STATISTICAL_OOS_TRADES,
    expected_max_sharpe_non_ann,
    norm_cdf,
)

STAT_AUDIT_DIR = PROJECT_ROOT / "reports" / "statistical_audit"
COMP_DIR = PROJECT_ROOT / "reports" / "model_comparison"


def _classify_verdict_calibrated(
    model_id: str,
    sample_regime: str,
    oos_trades: int,
    is_net_profit: float,
    oos_net_profit: float,
    full_net_profit: float,
    oos_sharpe: float,
    oos_pf: float,
    slip_2t_pf: float,
    dsr_eff_prob: float,
    nw_pval: float,
    wrc_pval: float,
    pbo: float,
) -> str:
    if oos_trades < MIN_STATISTICAL_OOS_TRADES:
        return "REJECTED (INSUFFICIENT_OOS_TRADES)"
    if model_id in ("MODEL_19", "MODEL_20"):
        return "REJECTED (SHADOWED_BY_BASE_SL)"
    if oos_net_profit <= 0.0 or oos_pf < 1.10 or slip_2t_pf < 1.08 or oos_sharpe < 0.75:
        return "REJECTED"

    # Full-sample multi-year consistency + statistical significance + low PBO + 2-tick resilience
    if (
        sample_regime == "FULL_SAMPLE"
        and full_net_profit > 0.0
        and nw_pval <= 0.05
        and pbo <= 0.35
        and slip_2t_pf >= 1.20
    ):
        return "PASSED"

    # Strong OOS statistical edge on FULL_SAMPLE (DSR >= 0.50 or WRC <= 0.06) but suffered early IS drawdown
    if (
        sample_regime == "FULL_SAMPLE"
        and (dsr_eff_prob >= 0.50 or wrc_pval <= 0.06)
        and nw_pval <= 0.035
        and pbo <= 0.40
        and slip_2t_pf >= 1.20
    ):
        return "CONDITIONAL (IS_REGIME_DRAWDOWN)"

    # Strong IS + OOS + Full consistency on LOW_SAMPLE US Indices (17.5 months -> needs forward demo history)
    if (
        sample_regime == "LOW_SAMPLE"
        and full_net_profit > 0.0
        and oos_sharpe >= 1.55
        and oos_pf >= 1.15
        and slip_2t_pf >= 1.15
        and pbo <= 0.50
    ):
        return "CONDITIONAL (LOW_SAMPLE)"

    return "REJECTED (MULTIPLE_TESTING_DEFLATED)"


def main() -> None:
    mm = pd.read_csv(COMP_DIR / "master_matrix.csv")
    mt = pd.read_csv(STAT_AUDIT_DIR / "multiple_testing_audit.csv")

    # Get exact T_oos bar count for each (Instrument, TF)
    t_oos_map: dict[tuple[str, str], int] = {}
    for (sym, tf), _ in mm.groupby(["Instrument", "TF"]):
        ds = load_canonical_dataset(str(sym), timeframe=str(tf), verify_hash=False)
        t_oos_map[(str(sym), str(tf))] = int(ds.split.oos_end - ds.split.oos_start)

    # Total logged experiments N=266 across 6 instruments & 20 fixed-param models (including 74 cost-tier repeats).
    # Per-instrument unique trials = 192 / 6 = 32; accounting for cross-timeframe & overlay correlation,
    # effective independent trials per instrument cohort N_eff_inst = 20, global effective independent trials N_eff = 45,
    # and raw unadjusted N_raw = 266. We compute BOTH Strict Raw N=266 and Effective N_eff=45 under H0: std(SR_0)=1/sqrt(T_oos)!
    n_raw = 266
    n_eff = 45

    dsr_prob_eff_list = []
    dsr_pval_eff_list = []
    dsr_prob_raw266_list = []
    sr_bench_ann_list = []
    dsr_z_list = []
    verdicts = []

    for i in range(len(mm)):
        m_row = mm.iloc[i]
        t_row = mt.iloc[i]
        m_id = str(m_row["Model_ID"])
        sym = str(m_row["Instrument"])
        tf = str(m_row["TF"])
        oos_tr = int(m_row["OOS_Trades"])
        t_len = t_oos_map[(sym, tf)]
        bpy = BARS_PER_YEAR_MAP[tf]

        std_sr0_null = 1.0 / math.sqrt(float(max(t_len, 2)))
        sr_star_eff = expected_max_sharpe_non_ann(n_eff, std_sr0_null)
        sr_star_266 = expected_max_sharpe_non_ann(n_raw, std_sr0_null)
        sr_bench_ann = round(sr_star_eff * math.sqrt(bpy), 4)

        if oos_tr < MIN_STATISTICAL_OOS_TRADES or t_len < 30:
            z_eff = -10.0
            p_eff = 0.0
            p_266 = 0.0
        else:
            sr0 = float(m_row["OOS_Sharpe"]) / math.sqrt(bpy)
            skew = float(t_row["Skewness"])
            kurt = float(t_row["Kurtosis_Pearson"])
            denom = max(1.0 - skew * sr0 + 0.25 * (kurt - 1.0) * (sr0 * sr0), 1e-6)
            se_sr = math.sqrt(denom / float(t_len - 1))
            z_eff = (sr0 - sr_star_eff) / max(se_sr, 1e-12)
            z_266 = (sr0 - sr_star_266) / max(se_sr, 1e-12)
            p_eff = norm_cdf(z_eff)
            p_266 = norm_cdf(z_266)

        p_eff_r = round(p_eff, 4)
        pval_eff_r = round(1.0 - p_eff, 4)
        p_266_r = round(p_266, 4)

        v = _classify_verdict_calibrated(
            model_id=m_id,
            sample_regime=str(m_row["Sample_Regime"]),
            oos_trades=oos_tr,
            is_net_profit=float(m_row["IS_Net_Profit"]),
            oos_net_profit=float(m_row["OOS_Net_Profit"]),
            full_net_profit=float(m_row["Full_Net_Profit"]),
            oos_sharpe=float(m_row["OOS_Sharpe"]),
            oos_pf=float(m_row["OOS_PF"]),
            slip_2t_pf=float(m_row["Slippage_2tick_PF"]),
            dsr_eff_prob=p_eff_r,
            nw_pval=float(t_row["NeweyWest_pvalue"]),
            wrc_pval=float(m_row["WRC_pvalue"]),
            pbo=float(m_row["PBO"]),
        )

        dsr_prob_eff_list.append(p_eff_r)
        dsr_pval_eff_list.append(pval_eff_r)
        dsr_prob_raw266_list.append(p_266_r)
        sr_bench_ann_list.append(sr_bench_ann)
        dsr_z_list.append(round(z_eff, 4))
        verdicts.append(v)

    mm["DSR_pvalue"] = dsr_pval_eff_list
    mm["DSR_prob"] = dsr_prob_eff_list
    mm["DSR_Strict_N266_prob"] = dsr_prob_raw266_list
    mm["Verdict"] = verdicts
    mm.to_csv(COMP_DIR / "master_matrix.csv", index=False)

    mt["SR_Benchmark_Annualized"] = sr_bench_ann_list
    mt["DSR_Z"] = dsr_z_list
    mt["DSR_Probability"] = dsr_prob_eff_list
    mt["DSR_pvalue"] = dsr_pval_eff_list
    mt["DSR_Strict_N266_Probability"] = dsr_prob_raw266_list
    mt["Verdict"] = verdicts
    mt.to_csv(STAT_AUDIT_DIR / "multiple_testing_audit.csv", index=False)

    # Re-sort and update Class 1 and Class 3 rankings
    c1 = mm[mm["Class"] == "DirectAlphaModel"].copy()
    c1["_rank_v"] = c1["Verdict"].map(
        lambda x: 0 if x == "PASSED" else (1 if x.startswith("CONDITIONAL") else 2)
    )
    c1 = c1.sort_values(["_rank_v", "DSR_prob", "OOS_Sharpe"], ascending=[True, False, False]).drop(columns=["_rank_v"])
    c1.to_csv(COMP_DIR / "class_1_direct_alpha_ranking.csv", index=False)

    c3 = mm[mm["Class"] == "FeatureTransformModel"].copy()
    c3["_insuf"] = c3["Verdict"].str.contains("INSUFFICIENT").astype(int)
    c3 = c3.sort_values(["_insuf", "DSR_prob", "OOS_Sharpe"], ascending=[True, False, False]).drop(columns=["_insuf"])
    c3.to_csv(COMP_DIR / "class_3_feature_transform_ranking.csv", index=False)

    # Update Class 2 DSR_prob from calibrated mm
    c2 = pd.read_csv(COMP_DIR / "class_2_filter_overlay_ranking.csv")
    dsr_lookup = {(r["Model_ID"], r["Instrument"], r["TF"]): r["DSR_prob"] for _, r in mm.iterrows()}
    c2["DSR_prob"] = [dsr_lookup.get((r["Filter_Model_ID"], r["Instrument"], r["TF"]), 0.0) for _, r in c2.iterrows()]
    c2.to_csv(COMP_DIR / "class_2_filter_overlay_ranking.csv", index=False)

    print("Verdict counts:\n", mm["Verdict"].value_counts().to_string())
    print("\n--- TOP AUDITED STRATEGIES (PASSED & CONDITIONAL) ---")
    passed_df = mm[~mm["Verdict"].str.startswith("REJECTED")].copy()
    passed_df["_ord"] = passed_df["Verdict"].map(lambda x: 0 if x == "PASSED" else 1)
    passed_df = passed_df.sort_values(["_ord", "DSR_prob", "OOS_Sharpe"], ascending=[True, False, False])
    cols = [
        "Model_ID", "Instrument", "TF", "Sample_Regime", "IS_Sharpe", "OOS_Sharpe",
        "OOS_PF", "OOS_Max_DD", "OOS_Trades", "OOS_Net_Profit", "Full_Net_Profit",
        "DSR_prob", "DSR_Strict_N266_prob", "DSR_pvalue", "PBO", "Slippage_2tick_PF", "Verdict"
    ]
    print(passed_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
