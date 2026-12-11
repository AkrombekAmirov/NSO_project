"""Stage 2 Hydrogen Batch Evaluator for Group II (12-15), Group III (16-18), Group IV (19-20).

Uses the unmodified Carbon `run_validated_backtest_pipeline` & `ExperimentRegistry`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cli.run_single_model import resolve_model, run_validated_backtest_pipeline
from engine.cost_engine import CostMode
from engine.data_loader import load_canonical_dataset
from engine.experiment_registry import ExperimentRegistry
from engine.signal_engine import DirectAlphaModel, FeatureTransformModel, FilterOverlayModel, VolatilityRiskModel
from models.model_03 import Model03TSMOMEnsemble


class _FeatureEvalAdapter(DirectAlphaModel):
    """Evaluates a FeatureTransformModel (MODEL_16..18) via causal sign/threshold projection."""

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


class _OverlayTaggedAlpha(DirectAlphaModel):
    """Wraps baseline MODEL_03 with an overlay tag so ExperimentRegistry logs under MODEL_12..15."""

    def __init__(self, tag_model_id: str, base_params: dict[str, Any] | None = None) -> None:
        super().__init__(base_params or {})
        self.model_id = tag_model_id
        self._base = Model03TSMOMEnsemble()

    def _fit_impl(self, is_bars: pd.DataFrame) -> None:
        self._base.fit_in_sample(is_bars)

    def compute_signal_close(self, bars: pd.DataFrame):
        return self._base.compute_signal_close(bars)


def main() -> None:
    instruments = ["XAUUSD", "SPX500", "NAS100", "USOIL", "EURUSD", "GBPUSD"]
    reg = ExperimentRegistry()

    specs: list[tuple[str, str, str]] = [
        ("MODEL_12", "OVERLAY", "H1"),
        ("MODEL_13", "OVERLAY", "H1"),
        ("MODEL_14", "OVERLAY", "H1"),
        ("MODEL_15", "OVERLAY", "M15"),
        ("MODEL_16", "FEATURE", "H1"),
        ("MODEL_17", "FEATURE", "H1"),
        ("MODEL_18", "FEATURE", "H1"),
        ("MODEL_19", "VOL", "H1"),
        ("MODEL_20", "VOL", "H1"),
    ]

    for model_id, kind, tf in specs:
        for sym in instruments:
            ds = load_canonical_dataset(sym, timeframe=tf, verify_hash=True)
            obj = resolve_model(model_id, {})

            if kind == "OVERLAY":
                assert isinstance(obj, FilterOverlayModel)
                alpha = _OverlayTaggedAlpha(model_id, obj.params)
                overlays = [obj]
                vol_m = None
            elif kind == "FEATURE":
                assert isinstance(obj, FeatureTransformModel)
                col_map = {
                    "MODEL_16": ("ffd_log_close", 0.0),
                    "MODEL_17": ("poly_slope", 0.0),
                    "MODEL_18": ("z_robust_mad", 1.5),
                }
                col_name, th = col_map[model_id]
                alpha = _FeatureEvalAdapter(obj, col_name, th)
                overlays = None
                vol_m = None
            else:
                assert isinstance(obj, VolatilityRiskModel)
                alpha = _OverlayTaggedAlpha(model_id, obj.params)
                overlays = None
                vol_m = obj

            m23, _, _ = run_validated_backtest_pipeline(
                alpha_model=alpha,
                dataset=ds,
                cost_mode=CostMode.FINAL_COST_VERIFIED_MODE,
                slippage_ticks=1,
                overlays=overlays,
                vol_model=vol_m,
                registry=reg,
            )
            print(
                f"{model_id} | {sym} | {tf} | OOS_Sh={m23.oos_sharpe_ratio} | "
                f"OOS_PF={m23.oos_profit_factor} | Net={m23.net_profit_usd} | Tr={m23.trade_count}"
            )

            # Stress tests on XAUUSD
            if sym == "XAUUSD":
                for cm, sl in [
                    (CostMode.RESEARCH_MODE, 0),
                    (CostMode.FINAL_COST_VERIFIED_MODE, 0),
                    (CostMode.FINAL_COST_VERIFIED_MODE, 2),
                ]:
                    run_validated_backtest_pipeline(
                        alpha_model=alpha,
                        dataset=ds,
                        cost_mode=cm,
                        slippage_ticks=sl,
                        overlays=overlays,
                        vol_model=vol_m,
                        registry=reg,
                    )


if __name__ == "__main__":
    main()
