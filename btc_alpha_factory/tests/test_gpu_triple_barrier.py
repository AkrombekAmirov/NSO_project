"""MILESTONE_02 Verification Suite: GPU Vectorized Triple-Barrier & Purged WFA."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.backtest.cost_model import BinanceCostConfig, compute_round_turn_cost_tensor
from src.backtest.gpu_triple_barrier import (
    EXIT_GAP,
    EXIT_SL,
    EXIT_TP,
    compute_causal_bar_sigma,
    evaluate_triple_barrier_batch,
    simulate_non_overlapping_portfolio_numba,
)
from src.backtest.purged_wfa import (
    PurgedWFASplitter,
    compute_uniqueness_and_return_weights,
    purge_overlapping_train_events,
)
from src.dataloader import load_contiguous_gpu_bundle


def test_worst_case_intrabar_sl_beats_tp() -> None:
    """Engineered engulfing bar touching BOTH TP and SL MUST return EXIT_SL and net_ret < 0 on CPU & CUDA."""
    T = 20
    P = torch.zeros((T, 6), dtype=torch.float32)
    P[:, 0:4] = 100.0
    P[:, 4] = 50.0
    # Signal at t=2 (LONG) -> enters at open[3]=100.0
    # Bar 3 is a massive engulfing candle: high=120 (hits TP), low=80 (hits SL)
    P[3, 0] = 100.0
    P[3, 1] = 120.0
    P[3, 2] = 80.0
    P[3, 3] = 115.0

    # Also test gap force-close: signal at t=10 -> gap at t=12 forces EXIT_GAP at bar 11 close
    P[11, 3] = 100.5
    gap_mask = torch.zeros(T, dtype=torch.bool)
    gap_mask[0] = True
    gap_mask[12] = True

    signals = torch.zeros((1, T), dtype=torch.int8)
    signals[0, 2] = 1
    signals[0, 10] = 1
    sigma_t = torch.full((T,), 0.01, dtype=torch.float32)
    alpha_tp = torch.tensor([1.0], dtype=torch.float32)
    beta_sl = torch.tensor([1.0], dtype=torch.float32)
    rt_cost = torch.full((T,), 0.001, dtype=torch.float32)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    for dev in devices:
        res = evaluate_triple_barrier_batch(
            P.to(dev), signals.to(dev), sigma_t.to(dev), gap_mask.to(dev),
            alpha_tp.to(dev), beta_sl.to(dev), horizon_H=5, round_turn_cost=rt_cost.to(dev),
        )
        assert int(res.exit_codes[0, 2].item()) == EXIT_SL
        assert float(res.net_returns[0, 2].item()) < 0.0
        assert int(res.exit_codes[0, 10].item()) == EXIT_GAP
        assert int(res.exit_indices[0, 10].item()) == 11


def test_execution_shift_open_t_plus_1() -> None:
    """Signal at bar t executes strictly at open[t+1]; mutating open[t] has ZERO effect on trade PnL."""
    T = 30
    P = torch.zeros((T, 6), dtype=torch.float32)
    P[:, 0:4] = 100.0
    P[6:, 0:4] = 101.0  # Gentle move so vertical time barrier exits at close[t+1+H]
    P[:, 4] = 100.0

    signals = torch.zeros((1, T), dtype=torch.int8)
    signals[0, 5] = 1  # Signal at t=5 -> enters strictly at open[6]=101.0
    gap_mask = torch.zeros(T, dtype=torch.bool)
    gap_mask[0] = True
    sigma_t = torch.full((T,), 0.05, dtype=torch.float32)  # Wide barriers -> vertical exit
    alpha_tp = torch.tensor([2.0], dtype=torch.float32)
    beta_sl = torch.tensor([2.0], dtype=torch.float32)
    rt_cost = torch.full((T,), 0.001, dtype=torch.float32)

    res_orig = evaluate_triple_barrier_batch(P, signals, sigma_t, gap_mask, alpha_tp, beta_sl, horizon_H=4, round_turn_cost=rt_cost)

    P_mut = P.clone()
    P_mut[5, 0] = 99999.0  # Mutate open[t] (bar 5) — must NOT affect trade at t=5!
    res_mut = evaluate_triple_barrier_batch(P_mut, signals, sigma_t, gap_mask, alpha_tp, beta_sl, horizon_H=4, round_turn_cost=rt_cost)

    assert float((res_orig.net_returns - res_mut.net_returns).abs().max().item()) == 0.0
    assert torch.equal(res_orig.exit_codes, res_mut.exit_codes)


def test_gpu_batch_1024_configs_vram_and_parity() -> None:
    """1,024 configs on real 15m (35,903 bars) run in < 5.0s, peak VRAM < 1,800 MB, and match CPU within 1e-5."""
    bundle = load_contiguous_gpu_bundle(timeframe="15m", device="cpu")
    X_cpu, P_cpu, G_cpu = bundle["X"][0], bundle["P"][0], bundle["gap_reset_mask"][0]
    T = P_cpu.shape[0]
    assert T == 35_903

    sigma_cpu = compute_causal_bar_sigma(X_cpu)
    cost_cpu = compute_round_turn_cost_tensor(P_cpu[:, 4], sigma_cpu, BinanceCostConfig())

    C = 1024
    gen = torch.Generator(device="cpu").manual_seed(2026)
    # Sparse realistic signals (~5% active bars) across 1,024 configs
    raw_u = torch.rand((C, T), generator=gen)
    sigs_cpu = torch.where(raw_u > 0.975, 1, torch.where(raw_u < 0.025, -1, 0)).to(torch.int8)
    alpha_cpu = torch.linspace(1.0, 3.0, C, dtype=torch.float32)
    beta_cpu = torch.linspace(0.75, 1.75, C, dtype=torch.float32)

    # CPU parity reference on first 16 configs
    ref_cpu = evaluate_triple_barrier_batch(
        P_cpu, sigs_cpu[:16], sigma_cpu, G_cpu, alpha_cpu[:16], beta_cpu[:16],
        horizon_H=48, round_turn_cost=cost_cpu, chunk_size=16,
    )

    # Also verify non-overlapping Numba portfolio simulator on config 0
    tr_cnt, pf, mdd, tot_ret = simulate_non_overlapping_portfolio_numba(
        sigs_cpu[0].numpy(), ref_cpu.net_returns[0].numpy(), ref_cpu.exit_indices[0].numpy()
    )
    assert tr_cnt > 50 and mdd >= 0.0

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        P_g = P_cpu.to(dev)
        sigs_g = sigs_cpu.to(dev)
        sigma_g = sigma_cpu.to(dev)
        G_g = G_cpu.to(dev)
        a_g = alpha_cpu.to(dev)
        b_g = beta_cpu.to(dev)
        c_g = cost_cpu.to(dev)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res_g = evaluate_triple_barrier_batch(
            P_g, sigs_g, sigma_g, G_g, a_g, b_g, horizon_H=48, round_turn_cost=c_g, chunk_size=128
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(dev) / 1e6

        assert elapsed < 5.0, f"1,024-config GPU run too slow: {elapsed:.2f}s"
        assert peak_mb < 1800.0, f"Peak VRAM exceeded 1,800 MB cap: {peak_mb:.1f} MB"
        max_diff = float((ref_cpu.net_returns - res_g.net_returns[:16].cpu()).abs().max().item())
        assert max_diff < 1e-5, f"GPU vs CPU triple-barrier parity diff={max_diff}"
        assert torch.equal(ref_cpu.exit_codes, res_g.exit_codes[:16].cpu())


def test_purged_wfa_zero_label_overlap() -> None:
    """Assert max(train_exit_idx) < train_end and exact purge + embargo gap across all 5 folds."""
    N = 35_903
    splitter = PurgedWFASplitter(timeframe="15m", n_folds=5, min_train_fraction=0.40, anchored=False)
    folds = splitter.split(N)
    assert len(folds) == 5

    entry_idx = np.arange(0, N - 50, 20, dtype=np.int64)
    exit_idx = entry_idx + 48
    net_rets = np.random.default_rng(7).normal(0.001, 0.01, size=len(entry_idx))

    for f in folds:
        assert f.test_start - f.train_end == f.purge_bars + f.embargo_bars
        assert f.purge_bars == 48 and f.embargo_bars == 360
        keep = purge_overlapping_train_events(entry_idx, exit_idx, f.train_start, f.train_end)
        assert keep.any()
        assert int(exit_idx[keep].max()) < f.train_end

        w = compute_uniqueness_and_return_weights(entry_idx[keep], exit_idx[keep], net_rets[keep], n_bars=N)
        assert np.all(np.isfinite(w)) and np.all(w > 0.0)
        assert abs(float(w.sum()) - float(keep.sum())) < 1e-2
