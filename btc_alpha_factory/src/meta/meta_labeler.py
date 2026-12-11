"""Layer 3B Meta-Labeling Models: Regularized LightGBM/XGBoost + Platt Calibration + Causal TCN-Attention."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lightgbm as lgb

    _HAS_LGBM = True
except Exception:
    lgb = None  # type: ignore[assignment]
    _HAS_LGBM = False

try:
    import xgboost as xgb

    _HAS_XGB = True
except Exception:  # pragma: no cover
    xgb = None  # type: ignore[assignment]
    _HAS_XGB = False


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _logit_np(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def weighted_bce_np(y_true: np.ndarray, p_pred: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    p = np.clip(p_pred.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = y_true.astype(np.float64)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if sample_weight is not None:
        w = sample_weight.astype(np.float64)
        return float(np.sum(loss * w) / max(float(np.sum(w)), 1e-12))
    return float(np.mean(loss))


def brier_score_np(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    return float(np.mean((y_true.astype(np.float64) - p_pred.astype(np.float64)) ** 2))


@dataclass
class PlattCalibrator:
    """Isotonic-free 2-parameter Platt logistic probability calibrator: p = sigmoid(a * logit(p_raw) + b)."""

    a: float = 1.0
    b: float = 0.0
    enabled: bool = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        p = np.asarray(raw_probs, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)
        if len(y) < 20 or len(np.unique(y)) < 2:
            self.a, self.b, self.enabled = 1.0, 0.0, False
            return self

        logits = _logit_np(p)
        base_brier = brier_score_np(y, p)

        def _obj(params: np.ndarray) -> float:
            cal = _sigmoid_np(params[0] * logits + params[1])
            return weighted_bce_np(y, cal) + 1e-3 * ((params[0] - 1.0) ** 2 + params[1] ** 2)

        res = minimize(_obj, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.1, 10.0), (-5.0, 5.0)])
        cal_p = _sigmoid_np(float(res.x[0]) * logits + float(res.x[1]))
        if brier_score_np(y, cal_p) < base_brier:
            self.a = float(res.x[0])
            self.b = float(res.x[1])
            self.enabled = True
        else:
            self.a, self.b, self.enabled = 1.0, 0.0, False
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if not self.enabled:
            return p.astype(np.float32)
        return _sigmoid_np(self.a * _logit_np(p) + self.b).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {"a": self.a, "b": self.b, "enabled": self.enabled}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class LightGBMMetaLabeler:
    """Model A: Regularized LightGBM (with seamless XGBoost hist fallback) + Platt Calibration + Purged MDA."""

    def __init__(
        self,
        max_depth: int = 3,
        num_leaves: int = 7,
        min_child_samples: int = 40,
        learning_rate: float = 0.03,
        n_estimators: int = 300,
        colsample_bytree: float = 0.70,
        subsample: float = 0.80,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        random_state: int = 42,
        use_cuda: bool = False,
    ) -> None:
        self.params = {
            "max_depth": int(max_depth),
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
            "learning_rate": float(learning_rate),
            "n_estimators": int(n_estimators),
            "colsample_bytree": float(colsample_bytree),
            "subsample": float(subsample),
            "reg_alpha": float(reg_alpha),
            "reg_lambda": float(reg_lambda),
            "random_state": int(random_state),
        }
        self.use_cuda = bool(use_cuda and torch.cuda.is_available())
        self.backend: str = "LIGHTGBM" if _HAS_LGBM else "XGBOOST"
        self.model: Any = None
        self.calibrator = PlattCalibrator()
        self.selected_indices: Optional[List[int]] = None
        self.is_fitted: bool = False
        self._constant_prob: Optional[float] = None

    def _build_estimator(self) -> Any:
        if _HAS_LGBM:
            return lgb.LGBMClassifier(
                objective="binary",
                max_depth=self.params["max_depth"],
                num_leaves=self.params["num_leaves"],
                min_child_samples=self.params["min_child_samples"],
                learning_rate=self.params["learning_rate"],
                n_estimators=self.params["n_estimators"],
                colsample_bytree=self.params["colsample_bytree"],
                subsample=self.params["subsample"],
                subsample_freq=1,
                reg_alpha=self.params["reg_alpha"],
                reg_lambda=self.params["reg_lambda"],
                random_state=self.params["random_state"],
                verbosity=-1,
                n_jobs=4,
            )
        if _HAS_XGB:
            return None  # Native xgb.train() + xgb.DMatrix used (zero sklearn dependency)
        raise RuntimeError("Neither lightgbm nor xgboost is installed.")

    def _subset_features(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices is None:
            return X
        return X[:, self.selected_indices]

    def fit_in_sample(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        purge_gap_events: int = 10,
        feature_indices: Optional[Sequence[int]] = None,
    ) -> "LightGBMMetaLabeler":
        """Fit strictly on IS training events with chronological 80/20 purged inner calibration split."""
        X_all = np.nan_to_num(np.asarray(X_train, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y_all = np.asarray(y_train, dtype=np.int32)
        w_all = np.ones(len(y_all), dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)

        self.selected_indices = list(feature_indices) if feature_indices is not None else None
        X_sub = self._subset_features(X_all)
        N = len(y_all)

        if N < 30 or len(np.unique(y_all)) < 2:
            self._constant_prob = float(np.clip(np.mean(y_all) if N > 0 else 0.5, 0.05, 0.95))
            self.is_fitted = True
            return self

        self._constant_prob = None
        split_idx = int(N * 0.80)
        val_start = min(N - 10, split_idx + max(0, int(purge_gap_events)))
        if val_start <= 20 or (N - val_start) < 10:
            split_idx = int(N * 0.80)
            val_start = split_idx

        X_tr, y_tr, w_tr = X_sub[:split_idx], y_all[:split_idx], w_all[:split_idx]
        X_va, y_va, w_va = X_sub[val_start:], y_all[val_start:], w_all[val_start:]

        est = self._build_estimator()
        if _HAS_LGBM:
            est.fit(
                X_tr,
                y_tr,
                sample_weight=w_tr,
                eval_set=[(X_va, y_va)],
                eval_sample_weight=[w_va],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            self.model = est
        else:
            dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
            dval = xgb.DMatrix(X_va, label=y_va, weight=w_va)
            xgb_params = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "device": "cuda" if self.use_cuda else "cpu",
                "max_depth": self.params["max_depth"],
                "max_leaves": self.params["num_leaves"],
                "min_child_weight": float(self.params["min_child_samples"]),
                "eta": self.params["learning_rate"],
                "colsample_bytree": self.params["colsample_bytree"],
                "subsample": self.params["subsample"],
                "alpha": self.params["reg_alpha"],
                "lambda": self.params["reg_lambda"],
                "seed": self.params["random_state"],
                "nthread": 4,
            }
            self.model = xgb.train(
                xgb_params,
                dtrain,
                num_boost_round=self.params["n_estimators"],
                evals=[(dval, "val")],
                early_stopping_rounds=40,
                verbose_eval=False,
            )

        raw_va = self._predict_raw_proba(X_va)
        self.calibrator.fit(raw_va, y_va)
        self.is_fitted = True
        return self

    def _predict_raw_proba(self, X_sub: np.ndarray) -> np.ndarray:
        if self._constant_prob is not None:
            return np.full(len(X_sub), self._constant_prob, dtype=np.float32)
        if _HAS_LGBM:
            p = self.model.predict_proba(X_sub)[:, 1]
        else:
            p = self.model.predict(xgb.DMatrix(X_sub))
        return np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1.0 - 1e-6).astype(np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LightGBMMetaLabeler must be fit_in_sample before predict_proba.")
        X_clean = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw_p = self._predict_raw_proba(self._subset_features(X_clean))
        return self.calibrator.transform(raw_p)

    def compute_purged_mda(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        seeds: Sequence[int] = (0, 1, 2, 3, 4),
    ) -> np.ndarray:
        """Compute Purged Mean Decrease Accuracy (BCE delta) per feature across seeds."""
        X_v = np.nan_to_num(np.asarray(X_val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y_v = np.asarray(y_val, dtype=np.int32)
        base_loss = weighted_bce_np(y_v, self.predict_proba(X_v), sample_weight=sample_weight)
        F_dim = X_v.shape[1]
        mda = np.zeros(F_dim, dtype=np.float32)

        for f in range(F_dim):
            deltas: List[float] = []
            for sd in seeds:
                rng = np.random.default_rng(sd + 1000 * f)
                X_perm = X_v.copy()
                X_perm[:, f] = rng.permutation(X_perm[:, f])
                perm_loss = weighted_bce_np(y_v, self.predict_proba(X_perm), sample_weight=sample_weight)
                deltas.append(perm_loss - base_loss)
            mda[f] = float(np.mean(deltas))
        return mda


class _CausalDilatedResBlock(nn.Module):
    """Strictly causal 1D dilated convolution residual block (left-padding = (k - 1) * d)."""

    def __init__(self, channels: int = 64, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.20) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, C) -> transpose to (B, C, W)
        h = x.transpose(1, 2)
        h = F.pad(h, (self.left_pad, 0), mode="constant", value=0.0)
        h = self.conv(h).transpose(1, 2)
        h = self.drop(F.gelu(self.norm(h)))
        return x + h


class TCNAttentionNet(nn.Module):
    """Model B: Strictly Causal Dilated TCN + Causal Multi-Head Self-Attention."""

    def __init__(
        self,
        in_features: int = 33,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dilations: Tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_features)
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.ModuleList(
            [_CausalDilatedResBlock(hidden_dim, kernel_size=3, dilation=d, dropout=dropout) for d in dilations]
        )
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Forward pass over `(B, W, F)` -> scalar logits `(B,)` at final step `W-1`."""
        x = x_seq.contiguous().to(dtype=torch.float32)
        W = x.shape[1]
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = blk(h)

        # Explicit additive upper-triangular causal attention mask: timestep w only attends to <= w
        causal_mask = torch.triu(
            torch.full((W, W), float("-inf"), dtype=torch.float32, device=x.device),
            diagonal=1,
        )
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        h = self.attn_norm(h + attn_out)
        return self.head(h[:, -1, :]).squeeze(-1)

    def forward_all_steps(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Return causal logits `(B, W)` for every step `0..W-1` (used for strict causality tests)."""
        x = x_seq.contiguous().to(dtype=torch.float32)
        W = x.shape[1]
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = blk(h)
        causal_mask = torch.triu(
            torch.full((W, W), float("-inf"), dtype=torch.float32, device=x.device),
            diagonal=1,
        )
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        h = self.attn_norm(h + attn_out)
        return self.head(h).squeeze(-1)


class TCNAttentionMetaLabeler:
    """Wrapper training `TCNAttentionNet` on `cuda:0` (with CPU fallback) + Platt calibration."""

    def __init__(
        self,
        in_features: int = 33,
        hidden_dim: int = 64,
        num_heads: int = 4,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 256,
        max_epochs: int = 25,
        patience: int = 5,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.device = torch.device(
            "cuda:0" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
        )
        torch.manual_seed(int(seed))
        self.net = TCNAttentionNet(in_features=in_features, hidden_dim=hidden_dim, num_heads=num_heads).to(self.device)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.calibrator = PlattCalibrator()
        self.is_fitted: bool = False

    def fit_in_sample(
        self,
        X_seq_train: torch.Tensor,
        y_train: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
        purge_gap_events: int = 10,
    ) -> "TCNAttentionMetaLabeler":
        torch.manual_seed(self.seed)
        X_all = X_seq_train.contiguous().to(device=self.device, dtype=torch.float32)
        y_all = y_train.contiguous().to(device=self.device, dtype=torch.float32)
        w_all = (
            torch.ones_like(y_all)
            if sample_weight is None
            else sample_weight.contiguous().to(device=self.device, dtype=torch.float32)
        )

        N = X_all.shape[0]
        split_idx = int(N * 0.80)
        val_start = min(N - 8, split_idx + max(0, int(purge_gap_events)))
        if val_start <= 8 or (N - val_start) < 4:
            split_idx = max(1, int(N * 0.80))
            val_start = split_idx

        X_tr, y_tr, w_tr = X_all[:split_idx], y_all[:split_idx], w_all[:split_idx]
        X_va, y_va, w_va = X_all[val_start:], y_all[val_start:], w_all[val_start:]

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.max_epochs))
        bce = nn.BCEWithLogitsLoss(reduction="none")

        best_val = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        no_imp = 0

        for _ in range(self.max_epochs):
            self.net.train()
            for i0 in range(0, X_tr.shape[0], self.batch_size):
                i1 = min(X_tr.shape[0], i0 + self.batch_size)
                opt.zero_grad(set_to_none=True)
                logits = self.net(X_tr[i0:i1])
                loss_vec = bce(logits, y_tr[i0:i1]) * w_tr[i0:i1]
                loss = loss_vec.sum() / w_tr[i0:i1].sum().clamp(min=1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            sched.step()

            self.net.eval()
            with torch.no_grad():
                va_logits = self.net(X_va)
                va_loss = float(
                    ((bce(va_logits, y_va) * w_va).sum() / w_va.sum().clamp(min=1e-6)).item()
                )
            if va_loss < best_val - 1e-5:
                best_val = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= self.patience:
                    break

        self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.net.eval()
        with torch.no_grad():
            raw_va = torch.sigmoid(self.net(X_va)).detach().cpu().numpy()
        self.calibrator.fit(raw_va, y_va.detach().cpu().numpy())
        self.is_fitted = True
        return self

    def predict_proba(self, X_seq: torch.Tensor) -> np.ndarray:
        self.net.eval()
        X_in = X_seq.contiguous().to(device=self.device, dtype=torch.float32)
        probs: List[np.ndarray] = []
        with torch.no_grad():
            for i0 in range(0, X_in.shape[0], self.batch_size):
                i1 = min(X_in.shape[0], i0 + self.batch_size)
                p = torch.sigmoid(self.net(X_in[i0:i1])).detach().cpu().numpy()
                probs.append(p)
        raw_p = np.concatenate(probs, axis=0) if probs else np.empty(0, dtype=np.float32)
        return self.calibrator.transform(raw_p)
