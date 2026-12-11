"""Purged Walk-Forward Analysis (WFA) with Embargo Gaps (Anchored & Rolling Modes)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: int
    train_end: int  # exclusive
    test_start: int
    test_end: int  # exclusive
    purge_bars: int
    embargo_bars: int


class PurgedWalkForwardSplitter:
    """Generates non-overlapping chronological Train -> [Purge+Embargo] -> OOS Test folds.

    Automatically adapts fold count when `sample_regime == "LOW_SAMPLE"` (US500r / USTECr).
    """

    def __init__(
        self,
        n_folds: int = 5,
        purge_bars: int = 1,
        embargo_bars: int = 5,
        anchored: bool = False,
        min_train_fraction: float = 0.40,
        sample_regime: str = "FULL_SAMPLE",
    ) -> None:
        if sample_regime == "LOW_SAMPLE":
            n_folds = min(n_folds, 3)
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        self.n_folds = int(n_folds)
        self.purge_bars = max(0, int(purge_bars))
        self.embargo_bars = max(0, int(embargo_bars))
        self.anchored = bool(anchored)
        self.min_train_fraction = float(min_train_fraction)
        self.sample_regime = sample_regime

    def split(self, n_bars: int) -> list[WalkForwardFold]:
        gap = self.purge_bars + self.embargo_bars
        init_train = int(np.floor(n_bars * self.min_train_fraction))
        remaining = n_bars - init_train
        fold_step = remaining // self.n_folds

        if init_train <= gap or fold_step <= gap + 5:
            raise ValueError(
                f"Insufficient bars ({n_bars}) for {self.n_folds} purged WFA folds with gap={gap}."
            )

        folds: list[WalkForwardFold] = []
        for k in range(self.n_folds):
            train_end = init_train + k * fold_step
            train_start = 0 if self.anchored else (k * fold_step)
            test_start = train_end + gap
            test_end = (init_train + (k + 1) * fold_step) if k < self.n_folds - 1 else n_bars

            if not (0 <= train_start < train_end < test_start < test_end <= n_bars):
                raise RuntimeError(f"Invalid fold geometry on fold {k}")

            folds.append(
                WalkForwardFold(
                    fold_id=k + 1,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    purge_bars=self.purge_bars,
                    embargo_bars=self.embargo_bars,
                )
            )
        return folds
