"""MODEL 15 — Session Liquidity & Spread-Quantile Microstructure Gate."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from engine.signal_engine import FilterOverlayModel


class Model15SpreadLiquidityGate(FilterOverlayModel):
    model_id: str = "MODEL_15"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        defaults = {"spread_quantile_cap": 0.90, "block_rollover_hours": True}
        super().__init__({**defaults, **(params or {})})
        self._spread_cap_pts: float = 1e9

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        if "spread" in is_bars.columns and len(is_bars) > 0:
            sp = is_bars["spread"].to_numpy(dtype=np.float64)
            pos = sp[sp > 0.0]
            if len(pos) > 0:
                self._spread_cap_pts = float(np.quantile(pos, float(self.params["spread_quantile_cap"])))
            else:
                self._spread_cap_pts = float(np.quantile(sp, float(self.params["spread_quantile_cap"])))

    def compute_gate_close(self, bars: pd.DataFrame) -> np.ndarray:
        n = len(bars)
        gate = np.ones(n, dtype=np.float64)
        if bool(self.params["block_rollover_hours"]):
            hours = pd.to_datetime(bars["time"], utc=True).dt.hour.to_numpy()
            gate *= np.where((hours == 21) | (hours == 22), 0.0, 1.0)
        if "spread" in bars.columns:
            sp = bars["spread"].to_numpy(dtype=np.float64)
            gate *= np.where(sp <= self._spread_cap_pts, 1.0, 0.0)
        return gate


def build_model(params: dict[str, Any]) -> FilterOverlayModel:
    return Model15SpreadLiquidityGate(params=params)
