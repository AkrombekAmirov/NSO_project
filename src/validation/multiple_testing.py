"""Institutional Multiple Testing & Overfitting Audit Engine (Stage 3 Carbon).

Implements:
1. Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Ratio (PSR) — Bailey & Lopez de Prado (2014),
   explicitly accounting for N=266 trials, sample skewness, and sample kurtosis.
2. Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric Cross-Validation (CSCV)
   — Bailey, Borwein, Lopez de Prado & Zhu (2017), plus Walk-Forward Fold Overfitting Probability.
3. White's Reality Check (2000) Stationary Block Bootstrap & Newey-West HAC p-values.
4. Benjamini-Hochberg (1995) False Discovery Rate (BH-FDR) adjusted q-values.
5. Slippage & Cost Survival Analytics (0 tick -> 1 tick -> 2 tick stress retention).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np

EULER_MASCHERONI = 0.5772156649015329
MIN_STATISTICAL_OOS_TRADES = 30


def norm_cdf(x: float) -> float:
    """Exact standard normal CDF via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam's high-precision rational approximation of standard normal inverse CDF (error < 1.15e-9)."""
    if p <= 0.0:
        return -12.0
    if p >= 1.0:
        return 12.0
    if abs(p - 0.5) < 1e-15:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


@dataclass(frozen=True)
class DSRResult:
    sr_non_ann: float
    sr_annualized: float
    sr_benchmark_non_ann: float
    sr_benchmark_annualized: float
    skewness: float
    kurtosis_pearson: float
    dsr_z: float
    dsr_probability: float  # DSR in [0, 1]; > 0.95 indicates statistically significant after N trials
    dsr_pvalue: float  # 1 - DSR
    insufficient_trades_flag: bool


def expected_max_sharpe_non_ann(n_trials: int, std_sr_non_ann: float) -> float:
    """False Strategy Theorem expected maximum non-annualized Sharpe across N independent/effective trials."""
    if n_trials <= 1 or std_sr_non_ann <= 0.0:
        return 0.0
    n_eff = float(max(n_trials, 2))
    z1 = norm_ppf(1.0 - 1.0 / n_eff)
    z2 = norm_ppf(1.0 - 1.0 / (n_eff * math.e))
    return float(std_sr_non_ann * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    bars_per_year: float,
    oos_trades: int,
    n_trials: int = 266,
    trial_sr_std_non_ann: float = 0.015,
    min_oos_trades: int = MIN_STATISTICAL_OOS_TRADES,
) -> DSRResult:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on OOS bar returns."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    ann_mult = math.sqrt(max(bars_per_year, 1.0))

    sr_star = expected_max_sharpe_non_ann(n_trials, max(trial_sr_std_non_ann, 1e-6))

    if oos_trades < min_oos_trades or t_len < 30:
        std_r = float(np.std(r, ddof=1)) if t_len > 2 else 0.0
        sr0 = (float(np.mean(r)) / std_r) if std_r > 1e-12 else 0.0
        return DSRResult(
            sr_non_ann=sr0,
            sr_annualized=sr0 * ann_mult,
            sr_benchmark_non_ann=sr_star,
            sr_benchmark_annualized=sr_star * ann_mult,
            skewness=0.0,
            kurtosis_pearson=3.0,
            dsr_z=-10.0,
            dsr_probability=0.0,
            dsr_pvalue=1.0,
            insufficient_trades_flag=True,
        )

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    if std_r <= 1e-12:
        return DSRResult(
            sr_non_ann=0.0,
            sr_annualized=0.0,
            sr_benchmark_non_ann=sr_star,
            sr_benchmark_annualized=sr_star * ann_mult,
            skewness=0.0,
            kurtosis_pearson=3.0,
            dsr_z=-10.0,
            dsr_probability=0.0,
            dsr_pvalue=1.0,
            insufficient_trades_flag=False,
        )

    sr0 = mean_r / std_r
    z_scores = (r - mean_r) / std_r
    skew = float(np.mean(z_scores**3))
    # Cap extreme kurtosis solely for numerical stability while keeping fat-tail penalty strong
    kurt_pearson = float(np.clip(np.mean(z_scores**4), 1.5, 50.0))

    # Variance of SR estimator under non-normal skewness & kurtosis
    denom_inner = 1.0 - skew * sr0 + 0.25 * (kurt_pearson - 1.0) * (sr0 * sr0)
    denom_inner = max(denom_inner, 1e-6)
    se_sr = math.sqrt(denom_inner / float(t_len - 1))

    z_dsr = (sr0 - sr_star) / max(se_sr, 1e-12)
    prob = norm_cdf(z_dsr)
    return DSRResult(
        sr_non_ann=round(sr0, 6),
        sr_annualized=round(sr0 * ann_mult, 4),
        sr_benchmark_non_ann=round(sr_star, 6),
        sr_benchmark_annualized=round(sr_star * ann_mult, 4),
        skewness=round(skew, 4),
        kurtosis_pearson=round(kurt_pearson, 4),
        dsr_z=round(z_dsr, 4),
        dsr_probability=round(prob, 4),
        dsr_pvalue=round(1.0 - prob, 4),
        insufficient_trades_flag=False,
    )


def compute_cscv_pbo(return_matrix: np.ndarray, n_slices: int = 8) -> tuple[float, float]:
    """Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.

    Args:
        return_matrix: shape (T, K) where T is common bar observations and K >= 2 is candidate strategies.
        n_slices: even integer S (e.g. 8 -> C(8,4) = 70 symmetric train/test splits).

    Returns:
        (pbo_probability, median_logit_lambda)
    """
    mat = np.asarray(return_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2 or mat.shape[0] < n_slices * 10:
        return 1.0, -5.0
    if n_slices % 2 != 0:
        raise ValueError("n_slices must be even for CSCV")

    t_len, k_strats = mat.shape
    slice_len = t_len // n_slices
    if slice_len < 5:
        return 1.0, -5.0

    # Precompute slice mean and sum-of-squares for fast Sharpe evaluation over any S/2 combination
    slices = [mat[i * slice_len : (i + 1) * slice_len] for i in range(n_slices)]
    half = n_slices // 2
    all_idx = set(range(n_slices))

    logits: list[float] = []
    for train_idx in combinations(range(n_slices), half):
        test_idx = tuple(sorted(all_idx - set(train_idx)))
        train_data = np.vstack([slices[i] for i in train_idx])
        test_data = np.vstack([slices[i] for i in test_idx])

        tr_std = np.std(train_data, axis=0, ddof=1)
        te_std = np.std(test_data, axis=0, ddof=1)
        tr_sr = np.where(tr_std > 1e-12, np.mean(train_data, axis=0) / tr_std, -1e-6)
        te_sr = np.where(te_std > 1e-12, np.mean(test_data, axis=0) / te_std, -1e-6)

        best_is_k = int(np.argmax(tr_sr))
        best_oos_val = te_sr[best_is_k]
        # Relative rank omega_bar in (0, 1): rank 1 = worst, K = best
        rank = float(np.sum(te_sr <= best_oos_val))
        omega = np.clip(rank / float(k_strats + 1), 1e-4, 1.0 - 1e-4)
        logits.append(float(math.log(omega / (1.0 - omega))))

    arr_l = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(arr_l <= 0.0))
    return round(pbo, 4), round(float(np.median(arr_l)), 4)


def compute_strategy_fold_pbo(
    is_sharpe: float,
    val_sharpe: float,
    oos_sharpe: float,
    wfa_fold_sharpes: list[float],
    oos_trades: int,
) -> float:
    """Compute individual strategy overfitting probability from IS->Val/OOS & Purged WFA fold decay.

    Combines fraction of non-positive OOS/Val/WFA blocks with IS-inflation penalty when IS >> OOS.
    """
    if oos_trades < MIN_STATISTICAL_OOS_TRADES:
        return 1.0

    eval_blocks = list(wfa_fold_sharpes) + [val_sharpe, oos_sharpe]
    if not eval_blocks:
        return 1.0

    fail_blocks = sum(1 for s in eval_blocks if s <= 0.0)
    base_fail_prob = fail_blocks / float(len(eval_blocks))

    # Penalize severe IS -> OOS Sharpe decay
    if is_sharpe > 0.25 and oos_sharpe < 0.5 * is_sharpe:
        decay_penalty = min(0.35, 0.25 * (is_sharpe - oos_sharpe) / max(abs(is_sharpe), 1.0))
    elif oos_sharpe <= 0.0:
        decay_penalty = 0.25
    else:
        decay_penalty = 0.0

    return round(float(np.clip(base_fail_prob + decay_penalty, 0.0, 1.0)), 4)


def newey_west_one_sided_pvalue(returns: np.ndarray, oos_trades: int, max_lag: int = 5) -> float:
    """One-sided HAC t-test p-value for H0: E[r_OOS] <= 0 against H1: E[r_OOS] > 0."""
    if oos_trades < MIN_STATISTICAL_OOS_TRADES:
        return 1.0
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 30:
        return 1.0
    mu = float(np.mean(r))
    u = r - mu
    gamma0 = float(np.dot(u, u)) / float(n)
    if gamma0 <= 1e-20:
        return 1.0

    l_max = min(max_lag, n // 10)
    lrv = gamma0
    for lag in range(1, l_max + 1):
        w = 1.0 - float(lag) / float(l_max + 1)
        cov = float(np.dot(u[lag:], u[:-lag])) / float(n)
        lrv += 2.0 * w * cov

    lrv = max(lrv, 1e-18)
    se_mu = math.sqrt(lrv / float(n))
    t_stat = mu / se_mu
    return round(float(1.0 - norm_cdf(t_stat)), 6)


def whites_reality_check_bootstrap(
    return_matrix: np.ndarray,
    n_boot: int = 500,
    avg_block_len: int = 12,
    seed: int = 2026,
) -> np.ndarray:
    """White's (2000) Reality Check Stationary Bootstrap step-down p-values across K strategies.

    Args:
        return_matrix: shape (T, K) OOS bar returns for K competing strategies on the same series.
    Returns:
        wrc_pvalues: shape (K,) family-wise reality-check p-values.
    """
    mat = np.asarray(return_matrix, dtype=np.float64)
    t_len, k_strats = mat.shape
    if t_len < 20 or k_strats == 0:
        return np.ones(k_strats, dtype=np.float64)

    rng = np.random.default_rng(seed)
    sqrt_t = math.sqrt(float(t_len))
    obs_means = np.mean(mat, axis=0)
    obs_stats = sqrt_t * obs_means  # shape (K,)
    centered = mat - obs_means[np.newaxis, :]

    p_geom = 1.0 / float(max(avg_block_len, 2))
    max_boot_stats = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        # Politis-Romano stationary block bootstrap index vector of length T
        idx = np.empty(t_len, dtype=np.int64)
        idx[0] = int(rng.integers(0, t_len))
        jumps = rng.random(t_len) < p_geom
        rand_starts = rng.integers(0, t_len, size=t_len)
        for t in range(1, t_len):
            if jumps[t]:
                idx[t] = rand_starts[t]
            else:
                nxt = idx[t - 1] + 1
                idx[t] = nxt if nxt < t_len else 0
        b_means = np.mean(centered[idx], axis=0)
        max_boot_stats[b] = float(np.max(sqrt_t * b_means))

    wrc_pvals = np.array(
        [float(np.mean(max_boot_stats >= s)) for s in obs_stats],
        dtype=np.float64,
    )
    return np.round(wrc_pvals, 4)


def benjamini_hochberg_fdr(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg (1995) step-up False Discovery Rate adjusted q-values."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked_p = p[order]
    q_ranked = np.empty(m, dtype=np.float64)

    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = float(i + 1)
        val = min(1.0, ranked_p[i] * float(m) / rank)
        if val < running_min:
            running_min = val
        q_ranked[i] = running_min

    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = q_ranked
    return np.round(q_out, 4)
