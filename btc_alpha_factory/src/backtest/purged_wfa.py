"""Timeframe-Aware Purged & Embargoed Walk-Forward Splitter & López de Prado Sample Weighting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List

import numpy as np

DEFAULT_PURGE_BARS_BY_TF: Dict[str, int] = {
    "1m": 240,
    "5m": 72,
    "15m": 48,
    "30m": 36,
    "1h": 24,
    "4h": 12,
    "1d": 5,
}


@dataclass(frozen=True)
class WFAFold:
    fold_id: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    purge_bars: int
    embargo_bars: int


class PurgedWFASplitter:
    """Chronological Purged & Embargoed Walk-Forward Splitter (`architecture.md` Invariant 3)."""

    def __init__(
        self,
        timeframe: str = "15m",
        n_folds: int = 5,
        min_train_fraction: float = 0.40,
        anchored: bool = False,
        purge_bars: int | None = None,
    ) -> None:
        self.timeframe = timeframe
        self.n_folds = int(n_folds)
        self.min_train_fraction = float(min_train_fraction)
        self.anchored = bool(anchored)
        self.purge_bars = int(purge_bars) if purge_bars is not None else int(DEFAULT_PURGE_BARS_BY_TF.get(timeframe, 48))

    def split(self, n_bars: int) -> List[WFAFold]:
        N = int(n_bars)
        embargo_bars = max(24, math.ceil(0.01 * N))
        gap = self.purge_bars + embargo_bars
        init_train = int(N * self.min_train_fraction)
        remaining = N - init_train - gap
        if remaining <= self.n_folds * 20:
            raise ValueError(f"Insufficient bars ({N}) for {self.n_folds} purged folds with gap={gap}.")

        fold_step = remaining // self.n_folds
        folds: List[WFAFold] = []
        for k in range(self.n_folds):
            train_end = init_train + k * fold_step
            train_start = 0 if self.anchored else k * fold_step
            test_start = train_end + gap
            test_end = N if k == self.n_folds - 1 else min(N, test_start + fold_step)

            # Hard Invariant 3 assertions
            assert 0 <= train_start < train_end < test_start < test_end <= N
            assert (test_start - train_end) == gap

            folds.append(
                WFAFold(
                    fold_id=k,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    purge_bars=self.purge_bars,
                    embargo_bars=embargo_bars,
                )
            )
        return folds


def purge_overlapping_train_events(
    entry_idx: np.ndarray,
    exit_idx: np.ndarray,
    train_start: int,
    train_end: int,
) -> np.ndarray:
    """Return boolean mask keeping strictly events with `train_start <= entry_idx` and `exit_idx < train_end`."""
    en = np.asarray(entry_idx, dtype=np.int64)
    ex = np.asarray(exit_idx, dtype=np.int64)
    return (en >= int(train_start)) & (ex < int(train_end)) & (ex >= en)


def compute_uniqueness_and_return_weights(
    entry_idx: np.ndarray,
    exit_idx: np.ndarray,
    net_returns: np.ndarray,
    n_bars: int,
) -> np.ndarray:
    """Compute López de Prado average uniqueness * clipped return-magnitude sample weights.

    Normalized so `sum(weights) == len(entry_idx)`.
    """
    en = np.asarray(entry_idx, dtype=np.int64)
    ex = np.asarray(exit_idx, dtype=np.int64)
    rets = np.asarray(net_returns, dtype=np.float64)
    M = len(en)
    if M == 0:
        return np.empty(0, dtype=np.float32)

    # Difference array for O(N + M) bar concurrency c_t
    diff = np.zeros(int(n_bars) + 2, dtype=np.int64)
    en_c = np.clip(en, 0, int(n_bars) - 1)
    ex_c = np.clip(ex, en_c, int(n_bars) - 1)
    np.add.at(diff, en_c, 1)
    np.add.at(diff, ex_c + 1, -1)
    conc = np.cumsum(diff[: int(n_bars)])
    inv_conc = np.where(conc > 0, 1.0 / np.maximum(conc, 1), 0.0)
    inv_prefix = np.concatenate(([0.0], np.cumsum(inv_conc)))

    spans = (ex_c - en_c + 1).astype(np.float64)
    u_bar = (inv_prefix[ex_c + 1] - inv_prefix[en_c]) / np.maximum(spans, 1.0)

    abs_r = np.abs(rets)
    med_r = float(np.median(abs_r)) if np.any(abs_r > 0) else 1e-4
    mag_scale = np.clip(abs_r / max(med_r, 1e-8), 0.25, 3.0)

    w_raw = np.maximum(u_bar * mag_scale, 1e-6)
    w_norm = (float(M) * w_raw) / max(float(w_raw.sum()), 1e-12)
    return w_norm.astype(np.float32)
