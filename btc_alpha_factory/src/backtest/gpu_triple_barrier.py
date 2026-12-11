"""GPU Vectorized Triple-Barrier Backtester (`src/backtest/gpu_triple_barrier.py`).

Enforces:
- Strict `open[t+1]` execution (signal at bar `t` close -> entry at `open[t+1]`).
- Worst-case intrabar tie-break (`h_sl <= h_tp` -> STOP-LOSS WINS).
- Exchange gap safety (`gap_reset_mask[u] == True` force-closes at `u-1` close).
- VRAM-safe tiling (`C_chunk = 128`, well under `1,800 MB` on 4 GB RTX 3050 Ti).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

from numba import njit
import numpy as np
import torch
import torch.nn.functional as F

EXIT_NONE: int = 0
EXIT_TP: int = 1
EXIT_SL: int = 2
EXIT_TIME: int = 3
EXIT_GAP: int = 4


@dataclass(frozen=True)
class TripleBarrierBatchResult:
    gross_returns: torch.Tensor   # (C, T) float32
    net_returns: torch.Tensor     # (C, T) float32
    exit_codes: torch.Tensor      # (C, T) int8 (0=NONE, 1=TP, 2=SL, 3=TIME, 4=GAP)
    exit_indices: torch.Tensor    # (C, T) int32
    meta_labels: torch.Tensor     # (C, T) int8 (1 if net_return > 0 else 0)


def compute_causal_bar_sigma(X: torch.Tensor, sigma_min: float = 5e-4) -> torch.Tensor:
    """Causal per-bar volatility: max(rv_15 / sqrt(15), 0.5 * rv_60 / sqrt(60), sigma_min)."""
    x2d = X[0] if X.ndim == 3 else X
    rv15_bar = x2d[:, 16] / math.sqrt(15.0)
    rv60_bar = 0.5 * x2d[:, 17] / math.sqrt(60.0)
    floor_t = torch.tensor(float(sigma_min), dtype=torch.float32, device=x2d.device)
    return torch.maximum(torch.maximum(rv15_bar, rv60_bar), floor_t).contiguous()


def evaluate_triple_barrier_batch(
    ohlcv_delta: torch.Tensor,
    signals: torch.Tensor,
    sigma_t: torch.Tensor,
    gap_reset_mask: torch.Tensor,
    alpha_tp: torch.Tensor,
    beta_sl: torch.Tensor,
    horizon_H: int,
    round_turn_cost: torch.Tensor,
    chunk_size: int = 128,
    execution_mode: str = "TAKER",
    maker_tp_cost: Optional[torch.Tensor] = None,
    maker_sl_cost: Optional[torch.Tensor] = None,
    tick_offset_bps: float = 0.0,
) -> TripleBarrierBatchResult:
    """Vectorized GPU/CPU triple-barrier evaluator for `C` configs in parallel with VRAM-safe chunking."""
    P = ohlcv_delta[0] if ohlcv_delta.ndim == 3 else ohlcv_delta
    P = P.contiguous().to(dtype=torch.float32)
    dev = P.device
    T = P.shape[0]
    C = signals.shape[0]
    H = int(horizon_H)

    sig_all = signals.to(device=dev, dtype=torch.int8).contiguous()
    sigma = sigma_t.to(device=dev, dtype=torch.float32).contiguous()
    gmask = (gap_reset_mask[0] if gap_reset_mask.ndim == 2 else gap_reset_mask).to(device=dev, dtype=torch.bool)
    a_tp = alpha_tp.to(device=dev, dtype=torch.float32).contiguous()
    b_sl = beta_sl.to(device=dev, dtype=torch.float32).contiguous()
    rt_cost = round_turn_cost.to(device=dev, dtype=torch.float32).contiguous()

    gross_out = torch.zeros((C, T), dtype=torch.float32, device=dev)
    net_out = torch.zeros((C, T), dtype=torch.float32, device=dev)
    code_out = torch.zeros((C, T), dtype=torch.int8, device=dev)
    exit_out = torch.arange(T, dtype=torch.int32, device=dev).unsqueeze(0).expand(C, T).clone()
    label_out = torch.zeros((C, T), dtype=torch.int8, device=dev)

    if T < 2 or C == 0:
        return TripleBarrierBatchResult(gross_out, net_out, code_out, exit_out, label_out)

    # Valid signal bars are t in [0, T-2] so entry open[t+1] exists
    T_sig = T - 1
    open_next = P[1:, 0].clamp(min=1e-9)  # (T_sig,) = open[t+1]

    # Build unfolded future windows of length W = H + 1 starting at bar u = t + 1
    # Pad tail by H bars with replicate (last bar) so window always has length H + 1
    W = H + 1
    high_fut = F.pad(P[1:, 1].view(1, 1, -1), (0, H), mode="replicate").view(-1).unfold(0, W, 1)    # (T_sig, W)
    low_fut = F.pad(P[1:, 2].view(1, 1, -1), (0, H), mode="replicate").view(-1).unfold(0, W, 1)     # (T_sig, W)
    close_fut = F.pad(P[1:, 3].view(1, 1, -1), (0, H), mode="replicate").view(-1).unfold(0, W, 1)   # (T_sig, W)
    gap_fut = F.pad(gmask[1:].to(torch.uint8).view(1, 1, -1), (0, H), mode="constant", value=0).view(-1).unfold(0, W, 1).bool()

    # First gap offset h_gap in [0..H], or W if no gap in horizon
    no_hit = W
    gap_has = gap_fut.any(dim=-1)
    h_gap = torch.where(gap_has, gap_fut.to(torch.int16).argmax(dim=-1), torch.full((T_sig,), no_hit, dtype=torch.int64, device=dev))  # (T_sig,)

    t_arange = torch.arange(T_sig, dtype=torch.int64, device=dev)
    vert_exit_idx = (t_arange + 1 + H).clamp(max=T - 1)  # (T_sig,)
    vert_close = P[vert_exit_idx, 3].clamp(min=1e-9)     # (T_sig,)
    vert_log_ret_long = torch.log(vert_close / open_next)  # (T_sig,)

    # Gap close price: if h_gap > 0 -> close[t + h_gap] (i.e. u - 1 close); if h_gap == 0 -> open[t+1]
    gap_bar_idx = (t_arange + h_gap.clamp(max=H)).clamp(max=T - 1)
    gap_exit_px = torch.where(h_gap > 0, P[gap_bar_idx, 3].clamp(min=1e-9), open_next)
    gap_log_ret_long = torch.log(gap_exit_px / open_next)  # (T_sig,)

    sigma_sig = sigma[:T_sig] * math.sqrt(float(H))  # (T_sig,)
    cost_sig = rt_cost[:T_sig]                       # (T_sig,)
    is_maker_mode = str(execution_mode).upper() == "MAKER_LIMIT"
    tp_cost_sig = maker_tp_cost.to(device=dev, dtype=torch.float32)[:T_sig] if maker_tp_cost is not None else cost_sig
    sl_cost_sig = maker_sl_cost.to(device=dev, dtype=torch.float32)[:T_sig] if maker_sl_cost is not None else cost_sig
    low_next = P[1:, 2].clamp(min=1e-9)   # (T_sig,) = low[t+1]
    high_next = P[1:, 1].clamp(min=1e-9)  # (T_sig,) = high[t+1]
    offset_frac = float(tick_offset_bps) * 1e-4

    for c0 in range(0, C, int(chunk_size)):
        c1 = min(C, c0 + int(chunk_size))
        d_chunk = sig_all[c0:c1, :T_sig].to(dtype=torch.float32)  # (Cc, T_sig)
        active = d_chunk != 0.0
        is_long = d_chunk > 0.0

        if is_maker_mode:
            # Strict fill condition (Zero Optimism): Buy Limit fills ONLY if low[t+1] < limit_price;
            # Sell Limit fills ONLY if high[t+1] > limit_price. Touch-only does NOT fill.
            limit_px = torch.where(
                is_long,
                open_next.unsqueeze(0) * (1.0 - offset_frac),
                open_next.unsqueeze(0) * (1.0 + offset_frac),
            )
            filled = torch.where(
                is_long,
                low_next.unsqueeze(0) < limit_px,
                high_next.unsqueeze(0) > limit_px,
            )
            active = active & filled
            entry_px = limit_px
        else:
            entry_px = open_next.unsqueeze(0)

        tp_move = a_tp[c0:c1].unsqueeze(1) * sigma_sig.unsqueeze(0)  # (Cc, T_sig)
        sl_move = b_sl[c0:c1].unsqueeze(1) * sigma_sig.unsqueeze(0)  # (Cc, T_sig)

        p_tp = entry_px * torch.exp(d_chunk * tp_move)    # (Cc, T_sig)
        p_sl = entry_px * torch.exp(-d_chunk * sl_move)   # (Cc, T_sig)

        # Hit masks: (Cc, T_sig, W) bool (1 byte/elem -> ~225 MB at Cc=128, T=35903, W=49)
        hit_sl = torch.where(
            is_long.unsqueeze(-1),
            low_fut.unsqueeze(0) <= p_sl.unsqueeze(-1),
            high_fut.unsqueeze(0) >= p_sl.unsqueeze(-1),
        )
        hit_tp = torch.where(
            is_long.unsqueeze(-1),
            high_fut.unsqueeze(0) >= p_tp.unsqueeze(-1),
            low_fut.unsqueeze(0) <= p_tp.unsqueeze(-1),
        )

        sl_any = hit_sl.any(dim=-1)
        tp_any = hit_tp.any(dim=-1)
        h_sl = torch.where(sl_any, hit_sl.to(torch.int16).argmax(dim=-1), torch.full_like(sl_any, no_hit, dtype=torch.int64))
        h_tp = torch.where(tp_any, hit_tp.to(torch.int16).argmax(dim=-1), torch.full_like(tp_any, no_hit, dtype=torch.int64))
        del hit_sl, hit_tp

        h_gap_c = h_gap.unsqueeze(0).expand(c1 - c0, T_sig)

        # Priority 1: Gap encountered before or at SL/TP
        is_gap_exit = active & (h_gap_c <= H) & (h_gap_c <= h_sl) & (h_gap_c <= h_tp)
        # Priority 2: SL hits before or on same bar as TP (WORST-CASE INVARIANT)
        is_sl_exit = active & (~is_gap_exit) & (h_sl <= H) & (h_sl <= h_tp)
        # Priority 3: TP strictly before SL
        is_tp_exit = active & (~is_gap_exit) & (~is_sl_exit) & (h_tp <= H)
        # Priority 4: Vertical time barrier
        is_time_exit = active & (~is_gap_exit) & (~is_sl_exit) & (~is_tp_exit)

        gross_c = torch.zeros((c1 - c0, T_sig), dtype=torch.float32, device=dev)
        gross_c = torch.where(is_gap_exit, d_chunk * gap_log_ret_long.unsqueeze(0), gross_c)
        gross_c = torch.where(is_sl_exit, -sl_move, gross_c)
        gross_c = torch.where(is_tp_exit, tp_move, gross_c)
        gross_c = torch.where(is_time_exit, d_chunk * vert_log_ret_long.unsqueeze(0), gross_c)

        if is_maker_mode:
            eff_cost = torch.where(is_tp_exit, tp_cost_sig.unsqueeze(0), sl_cost_sig.unsqueeze(0))
            net_c = torch.where(active, gross_c - eff_cost, torch.zeros_like(gross_c))
        else:
            net_c = torch.where(active, gross_c - cost_sig.unsqueeze(0), torch.zeros_like(gross_c))

        code_c = torch.zeros((c1 - c0, T_sig), dtype=torch.int8, device=dev)
        code_c = torch.where(is_tp_exit, torch.tensor(EXIT_TP, dtype=torch.int8, device=dev), code_c)
        code_c = torch.where(is_sl_exit, torch.tensor(EXIT_SL, dtype=torch.int8, device=dev), code_c)
        code_c = torch.where(is_time_exit, torch.tensor(EXIT_TIME, dtype=torch.int8, device=dev), code_c)
        code_c = torch.where(is_gap_exit, torch.tensor(EXIT_GAP, dtype=torch.int8, device=dev), code_c)

        t_grid = t_arange.unsqueeze(0).expand(c1 - c0, T_sig)
        ex_idx = t_grid.clone()
        ex_idx = torch.where(is_gap_exit, torch.where(h_gap_c > 0, (t_grid + h_gap_c).clamp(max=T - 1), t_grid + 1), ex_idx)
        ex_idx = torch.where(is_sl_exit, (t_grid + 1 + h_sl).clamp(max=T - 1), ex_idx)
        ex_idx = torch.where(is_tp_exit, (t_grid + 1 + h_tp).clamp(max=T - 1), ex_idx)
        ex_idx = torch.where(is_time_exit, vert_exit_idx.unsqueeze(0).expand(c1 - c0, T_sig), ex_idx)

        gross_out[c0:c1, :T_sig] = gross_c
        net_out[c0:c1, :T_sig] = net_c
        code_out[c0:c1, :T_sig] = code_c
        exit_out[c0:c1, :T_sig] = ex_idx.to(torch.int32)
        label_out[c0:c1, :T_sig] = (active & (net_c > 0.0)).to(torch.int8)

    return TripleBarrierBatchResult(
        gross_returns=gross_out,
        net_returns=net_out,
        exit_codes=code_out,
        exit_indices=exit_out,
        meta_labels=label_out,
    )


@njit(cache=True)
def simulate_non_overlapping_portfolio_numba(
    signals_1d: np.ndarray,
    net_rets_1d: np.ndarray,
    exit_idx_1d: np.ndarray,
) -> Tuple[int, float, float, float]:
    """Single-pass non-overlapping position-lock simulator (`max_concurrent_positions = 1`).

    Returns `(trade_count, profit_factor, max_dd_pct, total_return_pct)`.
    """
    n = len(signals_1d)
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    gross_pos = 0.0
    gross_neg = 0.0
    trades = 0
    next_free_bar = 0

    for t in range(n - 1):
        if t < next_free_bar:
            continue
        if signals_1d[t] != 0:
            r = float(net_rets_1d[t])
            trades += 1
            if r > 0.0:
                gross_pos += r
            elif r < 0.0:
                gross_neg += -r
            equity *= math.exp(r)
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak
            if dd > max_dd:
                max_dd = dd
            ex = int(exit_idx_1d[t])
            next_free_bar = ex + 1 if ex > t else t + 1

    pf = (gross_pos / gross_neg) if gross_neg > 1e-12 else (99.0 if gross_pos > 0.0 else 0.0)
    return trades, pf, max_dd * 100.0, (equity - 1.0) * 100.0
