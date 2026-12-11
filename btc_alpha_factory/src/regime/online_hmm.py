"""Layer 2: Strictly Causal 4-State Online Diagonal-Gaussian HMM (`src/regime/online_hmm.py`).

Implements:
- 4D causal microstructure observation vector from existing 18 `FEATURE_COLUMNS`.
- In-Sample Baum-Welch EM with sticky Dirichlet transition prior (alpha_diag=25, alpha_off=1)
  and variance floor (0.05).
- Deterministic post-fit canonical label alignment (0: Dead, 1: Chop, 2: Trend, 3: Toxic).
- Log-space `float32` strictly forward Hamilton filter (Kim backward smoothing explicitly forbidden)
  with `gap_reset_mask` prior reset.
- Structural Regime-Compatibility Matrix `G_mat` (5x4) and hard Toxic Liquidation Circuit-Breaker.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from src.alphas.ops import causal_robust_zscore

STATE_NAMES: Tuple[str, ...] = (
    "DEAD_COMPRESSION",       # S_t = 0
    "MEAN_REVERTING_CHOP",    # S_t = 1
    "INSTITUTIONAL_TREND",    # S_t = 2
    "TOXIC_LIQUIDATION",      # S_t = 3
)

# Structural Regime-Compatibility Matrix G in [0, 1]^(5 x 4)
# Rows: ALPHA_01..ALPHA_05 | Cols: [0: Dead, 1: Chop, 2: Trend, 3: Toxic]
CANONICAL_G_MATRIX = (
    (0.20, 1.00, 0.35, 0.10),
    (0.15, 0.25, 1.00, 0.20),
    (0.85, 0.35, 0.90, 0.00),
    (0.30, 1.00, 0.20, 0.00),
    (0.20, 0.30, 1.00, 0.15),
)


def build_regime_observations(X: torch.Tensor, window: int = 240, eps: float = 1e-6) -> torch.Tensor:
    """Build causal 4D observable microstructure vector `obs: (B, T, 4)` in `[-4, 4]^4`.

    Strictly uses existing `FEATURE_COLUMNS` (NEVER reads raw `cvd` index 4):
      - o_0: robust Z(ln((rv_15 + 1e-6) / (rv_60 + 1e-6)))
      - o_1: robust Z(vpin_proxy_60)
      - o_2: robust Z(|ofi_ratio|)
      - o_3: robust Z(ln(1 + absorption_score))
    """
    rv15 = X[..., 16]
    rv60 = X[..., 17]
    vpin = X[..., 15]
    ofi_abs = X[..., 2].abs()
    abs_sc = X[..., 12].clamp(min=0.0)

    o0 = causal_robust_zscore(torch.log((rv15 + eps) / (rv60 + eps)), window=window, eps=eps)
    o1 = causal_robust_zscore(vpin, window=window, eps=eps)
    o2 = causal_robust_zscore(ofi_abs, window=window, eps=eps)
    o3 = causal_robust_zscore(torch.log1p(abs_sc), window=window, eps=eps)

    return torch.stack([o0, o1, o2, o3], dim=-1).contiguous().to(dtype=torch.float32)


class OnlineMicrostructureHMM:
    """Strictly causal 4-state diagonal-Gaussian Hamilton HMM with deterministic label alignment."""

    def __init__(
        self,
        n_states: int = 4,
        alpha_diag: float = 25.0,
        alpha_off: float = 1.0,
        var_floor: float = 0.05,
        tox_soft_start: float = 0.50,
        tox_hard_cutoff: float = 0.75,
        device: str | torch.device = "cpu",
    ) -> None:
        if n_states != 4:
            raise ValueError("Canonical OnlineMicrostructureHMM requires n_states == 4.")
        self.K = 4
        self.D = 4
        self.alpha_diag = float(alpha_diag)
        self.alpha_off = float(alpha_off)
        self.var_floor = float(var_floor)
        self.tox_soft_start = float(tox_soft_start)
        self.tox_hard_cutoff = float(tox_hard_cutoff)
        self.device = torch.device(device)

        # Default canonical parameters (overwritten by fit_in_sample)
        self.pi = torch.full((self.K,), 1.0 / self.K, dtype=torch.float32, device=self.device)
        eye = torch.eye(self.K, dtype=torch.float32, device=self.device)
        self.A = 0.92 * eye + (0.08 / (self.K - 1)) * (1.0 - eye)
        self.mu = torch.tensor(
            [
                [-1.2, -0.5, -0.5, 0.0],  # 0: Dead
                [-0.1, -0.1, -0.3, 1.0],  # 1: Chop
                [0.4, 0.2, 1.1, -0.2],    # 2: Trend
                [1.8, 1.8, 1.0, 0.5],     # 3: Toxic
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.var = torch.ones((self.K, self.D), dtype=torch.float32, device=self.device)
        self.G_mat = torch.tensor(CANONICAL_G_MATRIX, dtype=torch.float32, device=self.device)
        self.is_fitted: bool = False

    def to(self, device: str | torch.device) -> "OnlineMicrostructureHMM":
        dev = torch.device(device)
        self.device = dev
        self.pi = self.pi.to(dev)
        self.A = self.A.to(dev)
        self.mu = self.mu.to(dev)
        self.var = self.var.to(dev)
        self.G_mat = self.G_mat.to(dev)
        return self

    def _compute_log_emissions(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute diagonal Gaussian log-likelihoods `log_emit: (B, T, K)` in `float32`."""
        # obs: (B, T, D), mu: (K, D), var: (K, D)
        diff = obs.unsqueeze(-2) - self.mu.view(1, 1, self.K, self.D)  # (B, T, K, D)
        var_safe = self.var.clamp(min=self.var_floor).view(1, 1, self.K, self.D)
        log_norm = torch.log(2.0 * math.pi * var_safe)
        log_emit = -0.5 * (log_norm + (diff * diff) / var_safe).sum(dim=-1)
        return log_emit

    def _align_states_deterministically(
        self,
        pi_np: np.ndarray,
        A_np: np.ndarray,
        mu_np: np.ndarray,
        var_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministically sort fitted states into canonical `[0: Dead, 1: Chop, 2: Trend, 3: Toxic]`."""
        remaining = [0, 1, 2, 3]

        # 1. S_t = 3 (Toxic): max(mu[k, 0] + mu[k, 1])
        s3 = max(remaining, key=lambda k: float(mu_np[k, 0] + mu_np[k, 1]))
        remaining.remove(s3)

        # 2. S_t = 0 (Dead): min(mu[k, 0]) among remaining 3
        s0 = min(remaining, key=lambda k: float(mu_np[k, 0]))
        remaining.remove(s0)

        # 3. S_t = 1 (Chop): max(mu[k, 3] - mu[k, 2]) among remaining 2
        s1 = max(remaining, key=lambda k: float(mu_np[k, 3] - mu_np[k, 2]))
        remaining.remove(s1)

        # 4. S_t = 2 (Trend): final remaining state
        s2 = remaining[0]

        order = [s0, s1, s2, s3]
        return (
            pi_np[order],
            A_np[np.ix_(order, order)],
            mu_np[order],
            var_np[order],
        )

    def fit_in_sample(
        self,
        obs_train: torch.Tensor,
        n_iter: int = 25,
        seed: int = 42,
        tol: float = 1e-4,
    ) -> "OnlineMicrostructureHMM":
        """Fit diagonal-Gaussian HMM strictly on In-Sample observations using Baum-Welch EM.

        Note: Backward messages are used ONLY inside IS training EM parameter estimation;
        inference via `forward_filter(...)` is strictly causal forward-only.
        """
        x = obs_train.detach().cpu().numpy().astype(np.float64)
        if x.ndim == 3:
            x = x.reshape(-1, self.D)
        T = x.shape[0]
        if T < 32:
            raise ValueError(f"Need at least 32 observations for HMM IS fit, got {T}.")

        rng = np.random.default_rng(seed)
        # Seeded k-means++ style initialization for stable convergence across seeds
        centers = np.empty((self.K, self.D), dtype=np.float64)
        idx0 = int(rng.integers(0, T))
        centers[0] = x[idx0]
        for k in range(1, self.K):
            dists = np.min(np.sum((x[:, None, :] - centers[None, :k, :]) ** 2, axis=-1), axis=-1)
            probs = dists / max(float(dists.sum()), 1e-12)
            idx_k = int(rng.choice(T, p=probs))
            centers[k] = x[idx_k]

        mu = centers.copy()
        var = np.full((self.K, self.D), max(float(np.var(x)), self.var_floor), dtype=np.float64)
        pi = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        A = np.full((self.K, self.K), 0.08 / (self.K - 1), dtype=np.float64)
        np.fill_diagonal(A, 0.92)

        dirichlet_prior = np.full((self.K, self.K), self.alpha_off, dtype=np.float64)
        np.fill_diagonal(dirichlet_prior, self.alpha_diag)

        prev_ll = -np.inf
        log_2pi = math.log(2.0 * math.pi)

        for _ in range(int(n_iter)):
            # Log emissions (T, K)
            var_safe = np.maximum(var, self.var_floor)
            diff = x[:, None, :] - mu[None, :, :]
            log_emit = -0.5 * np.sum(log_2pi + np.log(var_safe)[None, :, :] + (diff * diff) / var_safe[None, :, :], axis=-1)

            log_pi = np.log(np.maximum(pi, 1e-12))
            log_A = np.log(np.maximum(A, 1e-12))

            # Forward pass (scaled log-space)
            log_alpha = np.empty((T, self.K), dtype=np.float64)
            log_alpha[0] = log_pi + log_emit[0]
            for t in range(1, T):
                m = np.max(log_alpha[t - 1][:, None] + log_A, axis=0)
                log_alpha[t] = log_emit[t] + m + np.log(np.sum(np.exp(log_alpha[t - 1][:, None] + log_A - m[None, :]), axis=0))

            m_end = float(np.max(log_alpha[-1]))
            ll = m_end + math.log(float(np.sum(np.exp(log_alpha[-1] - m_end))))

            # Backward pass (IS EM parameter estimation only)
            log_beta = np.zeros((T, self.K), dtype=np.float64)
            for t in range(T - 2, -1, -1):
                tmp = log_A + (log_emit[t + 1] + log_beta[t + 1])[None, :]
                m = np.max(tmp, axis=1)
                log_beta[t] = m + np.log(np.sum(np.exp(tmp - m[:, None]), axis=1))

            # Responsibilities gamma (T, K)
            log_gamma = log_alpha + log_beta
            mg = np.max(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma - mg)
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

            # Expected transitions xi_sum (K, K)
            xi_sum = np.zeros((self.K, self.K), dtype=np.float64)
            for t in range(T - 1):
                log_xi_t = log_alpha[t][:, None] + log_A + (log_emit[t + 1] + log_beta[t + 1])[None, :] - ll
                xi_sum += np.exp(np.clip(log_xi_t, -50.0, 0.0))

            # M-step with sticky Dirichlet prior & variance floor
            pi = np.maximum(gamma[0], 1e-6)
            pi /= pi.sum()

            A = xi_sum + dirichlet_prior
            A /= np.maximum(A.sum(axis=1, keepdims=True), 1e-12)

            nk = np.maximum(gamma.sum(axis=0), 1e-6)
            mu = (gamma.T @ x) / nk[:, None]
            for k in range(self.K):
                dk = x - mu[k]
                var[k] = np.maximum((gamma[:, k][:, None] * (dk * dk)).sum(axis=0) / nk[k], self.var_floor)

            if abs(ll - prev_ll) < tol * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll

        pi, A, mu, var = self._align_states_deterministically(pi, A, mu, var)

        self.pi = torch.tensor(pi, dtype=torch.float32, device=self.device)
        self.A = torch.tensor(A, dtype=torch.float32, device=self.device)
        self.mu = torch.tensor(mu, dtype=torch.float32, device=self.device)
        self.var = torch.tensor(var, dtype=torch.float32, device=self.device)
        self.is_fitted = True
        return self

    def forward_filter(
        self,
        obs: torch.Tensor,
        gap_reset_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Strictly causal Hamilton forward filter in log-space `float32`.

        Returns `regime_probs: (B, T, 4)` satisfying `sum_k P(S_t = k | F_t) = 1.0`.
        """
        dev = obs.device
        if self.pi.device != dev:
            self.to(dev)

        x = obs.contiguous().to(dtype=torch.float32)
        B, T, _ = x.shape
        log_emit = self._compute_log_emissions(x)  # (B, T, 4)
        log_pi = torch.log(self.pi.clamp(min=1e-12))  # (4,)
        log_A = torch.log(self.A.clamp(min=1e-12))    # (4, 4)

        mask: Optional[torch.Tensor] = None
        if gap_reset_mask is not None:
            mask = gap_reset_mask.unsqueeze(0) if gap_reset_mask.ndim == 1 else gap_reset_mask
            mask = mask.to(device=dev, dtype=torch.bool)

        probs = torch.empty((B, T, self.K), dtype=torch.float32, device=dev)
        log_xi_prev = log_pi.unsqueeze(0).expand(B, self.K)

        for t in range(T):
            if t == 0:
                log_pred = log_pi.unsqueeze(0).expand(B, self.K)
            else:
                log_step = torch.logsumexp(log_xi_prev.unsqueeze(-1) + log_A.unsqueeze(0), dim=-2)
                if mask is not None and bool(mask[:, t].any().item()):
                    log_pred = torch.where(mask[:, t].unsqueeze(-1), log_pi.unsqueeze(0), log_step)
                else:
                    log_pred = log_step

            log_unnorm = log_pred + log_emit[:, t, :]
            log_xi_t = log_unnorm - torch.logsumexp(log_unnorm, dim=-1, keepdim=True)
            probs[:, t, :] = torch.exp(log_xi_t)
            log_xi_prev = log_xi_t

        return probs.contiguous()

    def compute_toxic_scale(self, regime_probs: torch.Tensor) -> torch.Tensor:
        """Hard Toxic Liquidation Circuit-Breaker `phi_tox(t)` in `[0, 1]`, shape `(B, T, 1)`."""
        p_tox = regime_probs[..., 3:4]
        span = max(self.tox_hard_cutoff - self.tox_soft_start, 1e-6)
        linear_ramp = 1.0 - (p_tox - self.tox_soft_start) / span
        tox_scale = torch.where(
            p_tox >= self.tox_hard_cutoff,
            torch.zeros_like(p_tox),
            torch.where(p_tox > self.tox_soft_start, linear_ramp, torch.ones_like(p_tox)),
        )
        return tox_scale.clamp(0.0, 1.0).contiguous()

    def gate_alphas(
        self,
        raw_scores: torch.Tensor,
        regime_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply structural Regime-Compatibility Matrix `G_mat` and Toxic Circuit-Breaker.

        Args:
          - `raw_scores`: `(B, T, 5)` `float32`
          - `regime_probs`: `(B, T, 4)` `float32`
        Returns:
          - `gated_scores`: `(B, T, 5)` `float32`
          - `gate_weights`: `(B, T, 5)` `float32`
          - `tox_scale`: `(B, T, 1)` `float32`
        """
        dev = raw_scores.device
        if self.G_mat.device != dev:
            self.G_mat = self.G_mat.to(dev)
        gate_weights = torch.einsum("mk,btk->btm", self.G_mat, regime_probs)
        tox_scale = self.compute_toxic_scale(regime_probs)
        gated_scores = (raw_scores * gate_weights * tox_scale).contiguous()
        return gated_scores, gate_weights.contiguous(), tox_scale

    def state_dict(self) -> Dict[str, Any]:
        return {
            "pi": self.pi.detach().cpu(),
            "A": self.A.detach().cpu(),
            "mu": self.mu.detach().cpu(),
            "var": self.var.detach().cpu(),
            "G_mat": self.G_mat.detach().cpu(),
            "is_fitted": self.is_fitted,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Path, device: str | torch.device = "cpu") -> "OnlineMicrostructureHMM":
        payload = torch.load(path, map_location=device, weights_only=False)
        obj = cls(device=device)
        obj.pi = payload["pi"].to(device=obj.device, dtype=torch.float32)
        obj.A = payload["A"].to(device=obj.device, dtype=torch.float32)
        obj.mu = payload["mu"].to(device=obj.device, dtype=torch.float32)
        obj.var = payload["var"].to(device=obj.device, dtype=torch.float32)
        obj.G_mat = payload["G_mat"].to(device=obj.device, dtype=torch.float32)
        obj.is_fitted = bool(payload.get("is_fitted", True))
        return obj
