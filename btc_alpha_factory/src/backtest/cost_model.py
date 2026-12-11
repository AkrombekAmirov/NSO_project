"""Realistic Binance UM Futures Execution Cost & Square-Root Market Impact Model (`src/backtest/cost_model.py`)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.alphas.ops import rolling_mean


@dataclass(frozen=True)
class BinanceCostConfig:
    """Institutional Binance UM Futures friction parameters (100% Taker default)."""

    maker_fee: float = 0.00020        # 2.0 bps
    taker_fee: float = 0.00045        # 4.5 bps
    half_spread: float = 0.00005      # 0.5 bps one-way
    impact_coeff_Y: float = 0.15      # square-root market impact coefficient
    order_qty_btc: float = 0.10       # reference clip size in BTC
    stress_mult: float = 1.0          # 1.0x base verified, 2.0x stress gate
    entry_exec_type: str = "taker"    # "taker" or "maker"
    exit_exec_type: str = "taker"     # "taker" or "maker"


def compute_round_turn_cost_tensor(
    volume: torch.Tensor,
    sigma_bar: torch.Tensor,
    cfg: BinanceCostConfig | None = None,
) -> torch.Tensor:
    """Compute strictly causal round-turn fractional cost `c_RT: (T,)` in `float32`.

    c_1way(t) = fee + half_spread + Y * sigma_bar(t) * sqrt(Q / max(SMA_60(V_t), 1e-6))
    c_RT(t)   = stress_mult * (c_entry(t) + c_exit(t))
    """
    rc = cfg or BinanceCostConfig()
    vol = volume.contiguous().to(dtype=torch.float32)
    sig = sigma_bar.contiguous().to(dtype=torch.float32)

    vol_ma60 = rolling_mean(vol, window=60).clamp(min=1e-6)
    impact_1way = float(rc.impact_coeff_Y) * sig * torch.sqrt(
        torch.tensor(float(rc.order_qty_btc), dtype=torch.float32, device=vol.device) / vol_ma60
    )

    f_entry = rc.maker_fee if rc.entry_exec_type == "maker" else rc.taker_fee
    f_exit = rc.maker_fee if rc.exit_exec_type == "maker" else rc.taker_fee

    c_entry = float(f_entry) + float(rc.half_spread) + impact_1way
    c_exit = float(f_exit) + float(rc.half_spread) + impact_1way
    return (float(rc.stress_mult) * (c_entry + c_exit)).contiguous()


def compute_maker_exit_costs(
    volume: torch.Tensor,
    sigma_bar: torch.Tensor,
    cfg: BinanceCostConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute asymmetric round-turn costs for `MAKER_LIMIT` execution.

    - Maker entry: `maker_fee` (2.0 bps), `0.0` spread, `0.0` market impact.
    - TP exit (limit): `maker_fee` (2.0 bps), `0.0` spread, `0.0` market impact -> `4.0 bps * stress_mult`.
    - SL / Time / Gap exit (stop/market): full Taker (`taker_fee + half_spread + impact_1way`).

    Returns `(maker_tp_rt_cost, maker_sl_rt_cost)` both `(T,)` `float32`.
    """
    rc = cfg or BinanceCostConfig()
    vol = volume.contiguous().to(dtype=torch.float32)
    sig = sigma_bar.contiguous().to(dtype=torch.float32)

    vol_ma60 = rolling_mean(vol, window=60).clamp(min=1e-6)
    impact_1way = float(rc.impact_coeff_Y) * sig * torch.sqrt(
        torch.tensor(float(rc.order_qty_btc), dtype=torch.float32, device=vol.device) / vol_ma60
    )

    maker_entry = torch.full_like(vol, float(rc.maker_fee))
    maker_tp_exit = torch.full_like(vol, float(rc.maker_fee))
    taker_sl_exit = float(rc.taker_fee) + float(rc.half_spread) + impact_1way

    c_tp_rt = float(rc.stress_mult) * (maker_entry + maker_tp_exit)
    c_sl_rt = float(rc.stress_mult) * (maker_entry + taker_sl_exit)
    return c_tp_rt.contiguous(), c_sl_rt.contiguous()
