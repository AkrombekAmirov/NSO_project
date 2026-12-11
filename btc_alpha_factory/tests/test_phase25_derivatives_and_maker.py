"""Phase 2.5 Verification Suite: Derivatives Causality, Strict MAKER_LIMIT Physics & Signal Calibration."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys

import numpy as np
import polars as pl
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.alphas.registry import (
    EXTENDED_ALPHA_ORDER,
    causal_quantile_trigger,
    compute_extended_alphas,
)
from src.backtest.cost_model import BinanceCostConfig, compute_maker_exit_costs
from src.backtest.gpu_triple_barrier import (
    EXIT_NONE,
    EXIT_SL,
    EXIT_TP,
    evaluate_triple_barrier_batch,
)
from src.dataloader import load_contiguous_gpu_bundle
from src.extensions import DERIVATIVES_FEATURE_COLUMNS, merge_derivatives_causal


def test_derivatives_join_asof_backward_zero_lookahead_and_alpha67_causality() -> None:
    """Verify `merge_derivatives_causal` has zero lookahead (`<= 1e-6`) and ALPHA_06/07 never read raw `cvd`."""
    n = 300
    t0 = dt.datetime(2026, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
    ts = [t0 + dt.timedelta(minutes=15 * i) for i in range(n)]
    rng = np.random.default_rng(42)

    base = pl.DataFrame(
        {
            "timestamp": ts,
            "close": (90_000.0 + np.cumsum(rng.normal(0, 50, n))).tolist(),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    metrics_orig = pl.DataFrame(
        {
            "timestamp": ts,
            "sum_open_interest": (100_000.0 + np.cumsum(rng.normal(0, 150, n))).tolist(),
            "sum_open_interest_value": (9e9 + np.cumsum(rng.normal(0, 1e7, n))).tolist(),
            "count_toptrader_long_short_ratio": (1.2 + rng.normal(0, 0.1, n)).tolist(),
            "sum_taker_long_short_vol_ratio": (1.0 + rng.normal(0, 0.15, n)).tolist(),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    funding_ts = [t0 + dt.timedelta(hours=8 * i) for i in range(n // 32 + 1)]
    funding_orig = pl.DataFrame(
        {
            "timestamp": funding_ts,
            "funding_rate": rng.normal(0.0001, 0.0002, len(funding_ts)).tolist(),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    spot_orig = pl.DataFrame(
        {
            "timestamp": ts,
            "spot_close": (base["close"].to_numpy() - rng.normal(15.0, 20.0, n)).tolist(),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    merged_a = merge_derivatives_causal(base, metrics_orig, funding_orig, spot_orig)

    # Shock strictly AFTER cut index 180
    cut = 180
    metrics_shock = metrics_orig.with_columns(
        pl.when(pl.int_range(0, n) > cut)
        .then(pl.col("sum_open_interest") * 3.5)
        .otherwise(pl.col("sum_open_interest"))
        .alias("sum_open_interest")
    )
    spot_shock = spot_orig.with_columns(
        pl.when(pl.int_range(0, n) > cut)
        .then(pl.col("spot_close") * 0.5)
        .otherwise(pl.col("spot_close"))
        .alias("spot_close")
    )
    merged_b = merge_derivatives_causal(base, metrics_shock, funding_orig, spot_shock)

    for col in DERIVATIVES_FEATURE_COLUMNS:
        a_vals = merged_a[col].to_numpy()[: cut + 1]
        b_vals = merged_b[col].to_numpy()[: cut + 1]
        max_diff = float(np.max(np.abs(a_vals - b_vals)))
        assert max_diff <= 1e-6, f"Lookahead leak detected in {col}: max_diff={max_diff}"

    # Verify ALPHA_06 & ALPHA_07 zero raw `cvd` (index 4) dependency and causality
    bundle = load_contiguous_gpu_bundle(timeframe="1h", device="cpu", include_derivatives=True)
    X = bundle["X"][:, :600, :].clone()
    P = bundle["P"][:, :600, :].clone()
    G = bundle["gap_reset_mask"][:, :600].clone()
    D = bundle["D"][:, :600, :].clone()

    s_orig, _, _ = compute_extended_alphas(X, P, G, D=D)
    X_cvd_poison = X.clone()
    X_cvd_poison[..., 4] = 9.9e12
    s_poison, _, _ = compute_extended_alphas(X_cvd_poison, P, G, D=D)
    assert float((s_orig - s_poison).abs().max().item()) == 0.0, "Raw cvd index 4 dependency detected!"


def test_strict_maker_limit_fill_and_asymmetric_sl_taker_cost() -> None:
    """Verify touch-only does NOT fill, strict cross DOES fill, and SL still pays full Taker cost."""
    # Construct 6 bars:
    # Bar 0: signal bar (+1) -> entry bar is Bar 1 (open=100.0)
    # Case A (touch-only): Bar 1 low == 100.0 (NOT < 100.0) -> MUST NOT FILL (EXIT_NONE)
    P_touch = torch.tensor(
        [
            [100.0, 101.0, 99.0, 100.0, 50.0, 1.0],
            [100.0, 105.0, 100.0, 104.0, 50.0, 1.0],  # low == open (touch only!)
            [104.0, 106.0, 103.0, 105.0, 50.0, 1.0],
            [105.0, 106.0, 104.0, 105.0, 50.0, 1.0],
        ],
        dtype=torch.float32,
    )
    sig = torch.tensor([[1, 0, 0, 0]], dtype=torch.int8)
    sigma = torch.full((4,), 0.005, dtype=torch.float32)
    gmask = torch.zeros((4,), dtype=torch.bool)
    a_tp = torch.tensor([1.0], dtype=torch.float32)
    b_sl = torch.tensor([1.0], dtype=torch.float32)
    vol = P_touch[:, 4]
    mk_tp, mk_sl = compute_maker_exit_costs(vol, sigma, BinanceCostConfig(stress_mult=1.0))

    res_touch = evaluate_triple_barrier_batch(
        P_touch,
        sig,
        sigma,
        gmask,
        a_tp,
        b_sl,
        horizon_H=2,
        round_turn_cost=mk_sl,
        execution_mode="MAKER_LIMIT",
        maker_tp_cost=mk_tp,
        maker_sl_cost=mk_sl,
    )
    assert int(res_touch.exit_codes[0, 0].item()) == EXIT_NONE
    assert float(res_touch.net_returns[0, 0].item()) == 0.0

    # Case B (strict cross + TP hit): Bar 1 low = 99.95 < 100.0 (fills!) and high = 105.0 hits TP
    P_tp = P_touch.clone()
    P_tp[1, 2] = 99.95
    res_tp = evaluate_triple_barrier_batch(
        P_tp,
        sig,
        sigma,
        gmask,
        a_tp,
        b_sl,
        horizon_H=2,
        round_turn_cost=mk_sl,
        execution_mode="MAKER_LIMIT",
        maker_tp_cost=mk_tp,
        maker_sl_cost=mk_sl,
    )
    assert int(res_tp.exit_codes[0, 0].item()) == EXIT_TP
    expected_tp_cost = float(mk_tp[0].item())  # 4.0 bps (2 + 2 maker)
    actual_tp_cost = float(res_tp.gross_returns[0, 0].item() - res_tp.net_returns[0, 0].item())
    assert abs(actual_tp_cost - expected_tp_cost) < 1e-6

    # Case C (strict cross + SL hit): Bar 1 low = 95.0 < p_sl -> fills and hits SL -> MUST pay Taker SL cost!
    P_sl = P_touch.clone()
    P_sl[1, 1] = 100.1
    P_sl[1, 2] = 95.0
    res_sl = evaluate_triple_barrier_batch(
        P_sl,
        sig,
        sigma,
        gmask,
        a_tp,
        b_sl,
        horizon_H=2,
        round_turn_cost=mk_sl,
        execution_mode="MAKER_LIMIT",
        maker_tp_cost=mk_tp,
        maker_sl_cost=mk_sl,
    )
    assert int(res_sl.exit_codes[0, 0].item()) == EXIT_SL
    expected_sl_cost = float(mk_sl[0].item())  # 2 bps maker entry + 4.5 bps taker + spread + impact
    actual_sl_cost = float(res_sl.gross_returns[0, 0].item() - res_sl.net_returns[0, 0].item())
    assert abs(actual_sl_cost - expected_sl_cost) < 1e-6
    assert actual_sl_cost > actual_tp_cost + 0.0002  # SL strictly more expensive than TP


def test_signal_starvation_fixed_and_quantile_trigger_causal() -> None:
    """Verify causal quantile triggers have zero lookahead and generate >= 100 OOS triggers on 15m/1h."""
    bundle = load_contiguous_gpu_bundle(timeframe="1h", device="cpu", include_derivatives=True)
    X, P, G, D = bundle["X"], bundle["P"], bundle["gap_reset_mask"], bundle["D"]
    raw_7, _, _ = compute_extended_alphas(X, P, G, D=D)

    # Zero lookahead check on causal_quantile_trigger
    s0 = raw_7[0, :1000, 0].clone()
    q_orig = causal_quantile_trigger(s0, window=168, q_pct=0.10)
    s0_shock = s0.clone()
    s0_shock[601:] = 999.0
    q_shock = causal_quantile_trigger(s0_shock, window=168, q_pct=0.10)
    assert torch.equal(q_orig[:601], q_shock[:601]), "Quantile trigger lookahead violation!"

    # Verify non-starved trade frequency on 1h OOS half (last 60% of 8,976 bars) for continuous alphas
    oos_start = int(raw_7.shape[1] * 0.40)
    for idx, aid in enumerate(EXTENDED_ALPHA_ORDER):
        if aid == "ALPHA_03":
            continue  # Sparse compression-breakout alpha
        sig = causal_quantile_trigger(raw_7[0, :, idx], window=168, q_pct=0.10)
        n_oos_triggers = int((sig[oos_start:] != 0).sum().item())
        assert n_oos_triggers >= 150, f"{aid} still starved on 1h OOS: only {n_oos_triggers} triggers"
