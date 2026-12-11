"""Online Statistical Drift & Model Health Monitor (Page-Hinkley + Rolling Z-Score vs Stage 3 OOS Baseline)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class HealthStatus(str, Enum):
    HEALTHY = "HEALTHY"
    DRIFT_WARNING = "DRIFT_WARNING"
    AUTO_QUARANTINE = "AUTO_QUARANTINE"


@dataclass(frozen=True)
class BaselineOOSPrior:
    """Stage 3 audited OOS per-trade return (in R-multiples / % of sub-equity) prior distribution."""

    expected_mean_pct: float
    expected_std_pct: float
    max_consecutive_losses_warn: int = 5
    max_consecutive_losses_quarantine: int = 8


# Stage 3 OOS priors for SA_01 .. SA_05
STAGE3_OOS_PRIORS: dict[str, BaselineOOSPrior] = {
    "SA_01": BaselineOOSPrior(expected_mean_pct=0.16, expected_std_pct=0.95, max_consecutive_losses_warn=5, max_consecutive_losses_quarantine=8),
    "SA_02": BaselineOOSPrior(expected_mean_pct=0.18, expected_std_pct=0.85, max_consecutive_losses_warn=5, max_consecutive_losses_quarantine=8),
    "SA_03": BaselineOOSPrior(expected_mean_pct=0.14, expected_std_pct=0.90, max_consecutive_losses_warn=5, max_consecutive_losses_quarantine=8),
    "SA_04": BaselineOOSPrior(expected_mean_pct=0.15, expected_std_pct=0.80, max_consecutive_losses_warn=4, max_consecutive_losses_quarantine=7),
    "SA_05": BaselineOOSPrior(expected_mean_pct=0.10, expected_std_pct=0.95, max_consecutive_losses_warn=5, max_consecutive_losses_quarantine=8),
}


@dataclass
class DriftDiagnostics:
    sa_id: str
    status: HealthStatus
    rolling_z_score: float
    page_hinkley_stat: float
    consecutive_losses: int
    trades_observed: int
    reason: str
    psi_max: float = 0.0


class OnlineDriftMonitor:
    """Monitors live sub-account trade returns against Stage 3 OOS baseline using Page-Hinkley & Rolling Z-score."""

    def __init__(
        self,
        priors: dict[str, BaselineOOSPrior] | None = None,
        rolling_window: int = 15,
        ph_delta: float = 0.10,
        ph_warn_lambda: float = 3.5,
        ph_quarantine_lambda: float = 6.5,
        z_warn_threshold: float = -1.96,
        z_quarantine_threshold: float = -2.80,
    ) -> None:
        self.priors = dict(priors or STAGE3_OOS_PRIORS)
        self.rolling_window = int(rolling_window)
        self.ph_delta = float(ph_delta)
        self.ph_warn_lambda = float(ph_warn_lambda)
        self.ph_quarantine_lambda = float(ph_quarantine_lambda)
        self.z_warn_threshold = float(z_warn_threshold)
        self.z_quarantine_threshold = float(z_quarantine_threshold)
        self._history_pct: dict[str, list[float]] = {k: [] for k in self.priors}
        self._psi_max_by_sa: dict[str, float] = {}

    def evaluate_feature_psi(
        self,
        sa_id: str,
        live_values_by_feature: dict[str, list[float] | object],
        is_bin_edges_by_feature: dict[str, list[float]],
        is_bin_props_by_feature: dict[str, list[float]],
        psi_warn_threshold: float = 0.20,
        psi_quarantine_threshold: float = 0.35,
    ) -> DriftDiagnostics:
        """Section 6 Invariant 5: Online Feature Population Stability Index (PSI) merged into HealthStatus."""
        import numpy as np

        psi_scores: list[float] = []
        for feat_name, edges in is_bin_edges_by_feature.items():
            if feat_name not in live_values_by_feature:
                continue
            vals = np.asarray(live_values_by_feature[feat_name], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if len(vals) < 10:
                continue
            e_arr = np.asarray(edges, dtype=np.float64)
            q_arr = np.asarray(is_bin_props_by_feature[feat_name], dtype=np.float64)
            counts, _ = np.histogram(vals, bins=e_arr)
            p_arr = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
            p_safe = np.maximum(p_arr, 1e-4)
            q_safe = np.maximum(q_arr, 1e-4)
            psi_f = float(np.sum((p_arr - q_arr) * np.log(p_safe / q_safe)))
            psi_scores.append(max(0.0, psi_f))

        psi_max = round(max(psi_scores) if psi_scores else 0.0, 4)
        self._psi_max_by_sa[sa_id] = psi_max

        base_diag = self.evaluate(sa_id)
        status = base_diag.status
        reason = base_diag.reason

        if psi_max >= float(psi_quarantine_threshold):
            status = HealthStatus.AUTO_QUARANTINE
            reason = f"PSI_AUTO_QUARANTINE (PSI_max={psi_max:.3f} >= {psi_quarantine_threshold:.2f})"
        elif psi_max >= float(psi_warn_threshold) and status == HealthStatus.HEALTHY:
            status = HealthStatus.DRIFT_WARNING
            reason = f"PSI_DRIFT_WARNING (PSI_max={psi_max:.3f} >= {psi_warn_threshold:.2f})"

        return DriftDiagnostics(
            sa_id=sa_id,
            status=status,
            rolling_z_score=base_diag.rolling_z_score,
            page_hinkley_stat=base_diag.page_hinkley_stat,
            consecutive_losses=base_diag.consecutive_losses,
            trades_observed=base_diag.trades_observed,
            reason=reason,
            psi_max=psi_max,
        )

    def record_trade_return_pct(self, sa_id: str, trade_return_pct: float) -> DriftDiagnostics:
        """Append closed trade return (% of sub-account equity) and compute updated HealthStatus."""
        hist = self._history_pct.setdefault(sa_id, [])
        hist.append(float(trade_return_pct))
        return self.evaluate(sa_id)

    def reset_sub_account(self, sa_id: str) -> None:
        self._history_pct[sa_id] = []

    def evaluate(self, sa_id: str) -> DriftDiagnostics:
        prior = self.priors.get(sa_id, BaselineOOSPrior(0.10, 1.0))
        hist = self._history_pct.get(sa_id, [])
        n = len(hist)
        if n == 0:
            return DriftDiagnostics(sa_id, HealthStatus.HEALTHY, 0.0, 0.0, 0, 0, "NO_TRADES_YET")

        # Count trailing consecutive losses
        consec_loss = 0
        for r in reversed(hist):
            if r < 0.0:
                consec_loss += 1
            else:
                break

        # Rolling Z-score against Stage 3 OOS prior mean/std
        win = hist[-self.rolling_window :]
        m_win = sum(win) / len(win)
        se = prior.expected_std_pct / math.sqrt(float(len(win)))
        z_score = (m_win - prior.expected_mean_pct) / max(se, 1e-6) if n >= 3 else 0.0

        # Downward Page-Hinkley statistic on standardized shortfall u_i = (mu_prior - r_i) / sigma_prior - delta
        cum_u = 0.0
        min_cum_u = 0.0
        ph_stat = 0.0
        for r in hist:
            shortfall = (prior.expected_mean_pct - r) / max(prior.expected_std_pct, 1e-6) - self.ph_delta
            cum_u += shortfall
            if cum_u < min_cum_u:
                min_cum_u = cum_u
            if cum_u - min_cum_u > ph_stat:
                ph_stat = cum_u - min_cum_u

        # Classification: HEALTHY -> DRIFT_WARNING -> AUTO_QUARANTINE
        if (
            consec_loss >= prior.max_consecutive_losses_quarantine
            or (n >= 5 and z_score <= self.z_quarantine_threshold)
            or ph_stat >= self.ph_quarantine_lambda
        ):
            status = HealthStatus.AUTO_QUARANTINE
            reason = f"QUARANTINE (z={z_score:.2f}, PH={ph_stat:.2f}, losses={consec_loss})"
        elif (
            consec_loss >= prior.max_consecutive_losses_warn
            or (n >= 4 and z_score <= self.z_warn_threshold)
            or ph_stat >= self.ph_warn_lambda
        ):
            status = HealthStatus.DRIFT_WARNING
            reason = f"WARNING (z={z_score:.2f}, PH={ph_stat:.2f}, losses={consec_loss})"
        else:
            status = HealthStatus.HEALTHY
            reason = "WITHIN_OOS_DISTRIBUTION"

        return DriftDiagnostics(
            sa_id=sa_id,
            status=status,
            rolling_z_score=round(z_score, 3),
            page_hinkley_stat=round(ph_stat, 3),
            consecutive_losses=consec_loss,
            trades_observed=n,
            reason=reason,
        )
