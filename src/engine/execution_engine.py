"""Numba-Accelerated Causal Execution Engine.

Core guarantees:
1. Signal decided at Close(t) executes strictly at Open(t+1).
2. Zero spread double-counting:
   - Canonical MT5 OHLC bars are BID quotes.
   - Long entries & Short exits fill at ASK = BID + Spread (+ adverse slippage).
   - Long exits & Short entries fill at BID (- adverse slippage).
   - Spread cost is decomposed and recorded for attribution without deducting twice from equity!
3. Intrabar SL/TP resolution:
   - BAR_ONLY period (before 2026-01-13) or bar-level simulation: STRICT CONSERVATIVE RULE —
     if both SL and TP are touched inside the same bar, Stop-Loss ALWAYS triggers first.
   - 2026-01-13+ Real Tick Verification (`resolve_intrabar_with_ticks`): resolves exact chronological
     millisecond sequence (`time_msc`) using real historical Bid/Ask ticks.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .cost_engine import CostEngine, CostMode
from .hardware import njit
from .risk_engine import RiskConfig, RiskEngine


@dataclass(frozen=True)
class TradeRecord:
    trade_id: int
    direction: int  # +1 Long, -1 Short
    lots: float
    entry_bar_idx: int
    exit_bar_idx: int
    entry_time_utc: pd.Timestamp
    exit_time_utc: pd.Timestamp
    entry_fill_price: float
    exit_fill_price: float
    entry_mid_ref: float
    exit_mid_ref: float
    exit_reason: str  # "SIGNAL_FLIP", "SIGNAL_FLAT", "STOP_LOSS", "TAKE_PROFIT", "END_OF_SERIES"
    gross_pnl_usd: float  # pure mid-to-mid price move before transaction friction
    spread_cost_usd: float
    slippage_cost_usd: float
    commission_cost_usd: float
    swap_cost_usd: float
    net_pnl_usd: float


@dataclass(frozen=True)
class ExecutionResult:
    equity_curve: np.ndarray  # mark-to-market equity at Close(t)
    position_lots_series: np.ndarray  # signed lots held during bar t
    trades: list[TradeRecord]
    initial_capital_usd: float
    final_equity_usd: float


@njit(cache=True)
def resolve_intrabar_with_ticks_numba(
    direction: int,
    sl_price: float,
    tp_price: float,
    tick_bids: np.ndarray,
    tick_asks: np.ndarray,
    slip_price: float,
) -> tuple[int, float]:
    """Exact chronological real-tick SL/TP check for 2026-01-13+ tick data.

    Returns (outcome_code, raw_quote_fill_with_slippage):
      0 -> neither hit
      1 -> STOP_LOSS hit first
      2 -> TAKE_PROFIT hit first
    """
    has_sl = sl_price > 0.0
    has_tp = tp_price > 0.0
    n = len(tick_bids)

    for i in range(n):
        if direction == 1:
            # Long exits execute on BID
            q = tick_bids[i]
            if has_sl and q <= sl_price:
                return 1, q - slip_price
            if has_tp and q >= tp_price:
                return 2, q - slip_price
        else:
            # Short exits execute on ASK
            q = tick_asks[i]
            if has_sl and q >= sl_price:
                return 1, q + slip_price
            if has_tp and q <= tp_price:
                return 2, q + slip_price

    return 0, 0.0


@njit(cache=True)
def _check_bar_only_conservative_sl_tp(
    direction: int,
    sl_price: float,
    tp_price: float,
    open_bid: float,
    high_bid: float,
    low_bid: float,
    spread_price: float,
    slip_price: float,
) -> tuple[int, float]:
    """Conservative BAR_ONLY intrabar SL/TP check.

    If BOTH SL and TP lie inside the bar's executable Bid/Ask range, SL ALWAYS wins (code 1).
    If market gaps past SL/TP at Open, fills at actual Open quote (+/- adverse slippage).
    """
    has_sl = sl_price > 0.0
    has_tp = tp_price > 0.0

    if direction == 1:
        # Long exit quotes are BID
        sl_hit = has_sl and (low_bid <= sl_price)
        tp_hit = has_tp and (high_bid >= tp_price)
        if sl_hit:
            # Conservative priority: SL checked FIRST even if tp_hit is also True!
            raw_exit = open_bid if open_bid < sl_price else sl_price
            return 1, raw_exit - slip_price
        if tp_hit:
            raw_exit = open_bid if open_bid > tp_price else tp_price
            return 2, raw_exit - slip_price
    else:
        # Short exit quotes are ASK = BID + spread_price
        open_ask = open_bid + spread_price
        high_ask = high_bid + spread_price
        low_ask = low_bid + spread_price
        sl_hit = has_sl and (high_ask >= sl_price)
        tp_hit = has_tp and (low_ask <= tp_price)
        if sl_hit:
            # Conservative priority: SL checked FIRST even if tp_hit is also True!
            raw_exit = open_ask if open_ask > sl_price else sl_price
            return 1, raw_exit + slip_price
        if tp_hit:
            raw_exit = open_ask if open_ask < tp_price else tp_price
            return 2, raw_exit + slip_price

    return 0, 0.0


class ExecutionEngine:
    """Institutional event-driven bar+tick execution engine without spread double-counting."""

    def __init__(
        self,
        cost_engine: CostEngine,
        risk_engine: RiskEngine,
        initial_capital_usd: float = 10_000.0,
    ) -> None:
        self.cost_engine = cost_engine
        self.risk_engine = risk_engine
        self.initial_capital_usd = float(initial_capital_usd)

    def run(
        self,
        bars: pd.DataFrame,
        exec_signal_open_t1: np.ndarray,
        sl_distance_open_t1: np.ndarray | None = None,
        tp_distance_open_t1: np.ndarray | None = None,
        volatility_open_t1: np.ndarray | None = None,
        ticks_by_bar_idx: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
        risk_cfg: RiskConfig | None = None,
    ) -> ExecutionResult:
        """Simulate execution on bars using pre-shifted `exec_signal_open_t1` (index 0 must be 0.0)."""
        n = len(bars)
        if len(exec_signal_open_t1) != n:
            raise ValueError("exec_signal_open_t1 length must equal len(bars)")
        if n > 0 and abs(float(exec_signal_open_t1[0])) > 1e-12:
            raise ValueError(
                "CAUSAL VIOLATION: exec_signal_open_t1[0] must be 0.0 (no Close(-1) exists before bar 0)."
            )

        cfg = risk_cfg or RiskConfig()
        times = pd.to_datetime(bars["time"], utc=True)
        open_bids = bars["open"].to_numpy(dtype=np.float64)
        high_bids = bars["high"].to_numpy(dtype=np.float64)
        low_bids = bars["low"].to_numpy(dtype=np.float64)
        close_bids = bars["close"].to_numpy(dtype=np.float64)
        bar_spreads_pts = bars["spread"].to_numpy(dtype=np.float64) if "spread" in bars.columns else np.zeros(n)
        is_bar_only_arr = (
            bars["is_bar_only"].to_numpy(dtype=bool)
            if "is_bar_only" in bars.columns
            else (times < pd.Timestamp("2026-01-13T00:00:00+00:00")).to_numpy(dtype=bool)
        )

        equity_curve = np.full(n, self.initial_capital_usd, dtype=np.float64)
        pos_series = np.zeros(n, dtype=np.float64)
        trades: list[TradeRecord] = []

        cash_equity = self.initial_capital_usd
        peak_equity = self.initial_capital_usd

        pos_dir = 0  # +1, -1, or 0
        pos_lots = 0.0
        entry_idx = -1
        entry_fill = 0.0
        entry_mid = 0.0
        entry_spread_usd = 0.0
        entry_slip_usd = 0.0
        active_sl = 0.0
        active_tp = 0.0
        trade_counter = 0

        slip_price = self.cost_engine.slippage_price_per_side()
        usd_per_price_unit_per_lot = self.cost_engine.usd_per_price_unit_per_lot()

        def _close_position(exit_i: int, exit_fill_px: float, exit_mid_px: float, exit_spread_half_usd: float, reason: str) -> None:
            nonlocal cash_equity, pos_dir, pos_lots, entry_idx, entry_fill, entry_mid
            nonlocal entry_spread_usd, entry_slip_usd, active_sl, active_tp, trade_counter

            exit_slip_usd = pos_lots * slip_price * usd_per_price_unit_per_lot
            total_spread_usd = entry_spread_usd + exit_spread_half_usd
            total_slip_usd = entry_slip_usd + exit_slip_usd
            comm_usd = self.cost_engine.round_turn_commission_usd(pos_lots)
            swap_usd = self.cost_engine.compute_swap_usd(
                direction=pos_dir,
                lots=pos_lots,
                entry_time_utc=times.iloc[entry_idx],
                exit_time_utc=times.iloc[exit_i],
            )

            # Mid-to-mid gross PnL (pure alpha move without bid/ask spread or slippage)
            gross_pnl = pos_dir * (exit_mid_px - entry_mid) * pos_lots * usd_per_price_unit_per_lot
            # Actual quote PnL from bid/ask + slippage fill prices ALREADY deducts spread + slippage ONCE:
            quote_pnl = pos_dir * (exit_fill_px - entry_fill) * pos_lots * usd_per_price_unit_per_lot
            # Net PnL deducts ONLY commission + swap from quote_pnl (ZERO double-counting of spread/slippage!)
            net_pnl = quote_pnl - comm_usd - swap_usd

            cash_equity += net_pnl
            trade_counter += 1
            trades.append(
                TradeRecord(
                    trade_id=trade_counter,
                    direction=pos_dir,
                    lots=pos_lots,
                    entry_bar_idx=entry_idx,
                    exit_bar_idx=exit_i,
                    entry_time_utc=times.iloc[entry_idx],
                    exit_time_utc=times.iloc[exit_i],
                    entry_fill_price=entry_fill,
                    exit_fill_price=exit_fill_px,
                    entry_mid_ref=entry_mid,
                    exit_mid_ref=exit_mid_px,
                    exit_reason=reason,
                    gross_pnl_usd=float(gross_pnl),
                    spread_cost_usd=float(total_spread_usd),
                    slippage_cost_usd=float(total_slip_usd),
                    commission_cost_usd=float(comm_usd),
                    swap_cost_usd=float(swap_usd),
                    net_pnl_usd=float(net_pnl),
                )
            )
            pos_dir = 0
            pos_lots = 0.0
            entry_idx = -1
            active_sl = 0.0
            active_tp = 0.0

        for i in range(n):
            spread_px = self.cost_engine.effective_spread_price(
                bar_spread_pts=float(bar_spreads_pts[i]),
                is_bar_only=bool(is_bar_only_arr[i]),
            )
            half_spread_px = 0.5 * spread_px
            open_bid = float(open_bids[i])
            open_ask = open_bid + spread_px
            open_mid = open_bid + half_spread_px

            raw_target = float(exec_signal_open_t1[i])
            target_dir = 1 if raw_target > 1e-9 else (-1 if raw_target < -1e-9 else 0)
            conviction = min(abs(raw_target), 1.0)

            # 1. At Open(i): handle signal-driven exit or reversal BEFORE opening new trade
            if pos_dir != 0 and target_dir != pos_dir:
                if pos_dir == 1:
                    # Long closes at BID - slip
                    ex_fill = open_bid - slip_price
                else:
                    # Short closes at ASK + slip
                    ex_fill = open_ask + slip_price
                ex_sp_half_usd = pos_lots * half_spread_px * usd_per_price_unit_per_lot
                reason = "SIGNAL_FLAT" if target_dir == 0 else "SIGNAL_FLIP"
                _close_position(i, ex_fill, open_mid, ex_sp_half_usd, reason)

            # 2. At Open(i): open new position if flat and target_dir != 0
            if pos_dir == 0 and target_dir != 0 and i < n - 1:
                sl_dist = (
                    float(sl_distance_open_t1[i])
                    if (sl_distance_open_t1 is not None and sl_distance_open_t1[i] > 0)
                    else 0.0
                )
                tp_dist = (
                    float(tp_distance_open_t1[i])
                    if (tp_distance_open_t1 is not None and tp_distance_open_t1[i] > 0)
                    else 0.0
                )
                vol_est = (
                    float(volatility_open_t1[i])
                    if (volatility_open_t1 is not None and volatility_open_t1[i] > 0)
                    else None
                )

                lots = self.risk_engine.compute_order_lots(
                    equity_usd=cash_equity,
                    peak_equity_usd=peak_equity,
                    reference_price=open_mid,
                    sl_distance_price=sl_dist if sl_dist > 0 else None,
                    volatility_price=vol_est,
                    conviction=conviction,
                    cfg=cfg,
                )
                if lots > 0.0:
                    pos_dir = target_dir
                    pos_lots = lots
                    entry_idx = i
                    entry_mid = open_mid
                    entry_spread_usd = pos_lots * half_spread_px * usd_per_price_unit_per_lot
                    entry_slip_usd = pos_lots * slip_price * usd_per_price_unit_per_lot
                    if pos_dir == 1:
                        entry_fill = open_ask + slip_price
                        active_sl = (entry_fill - sl_dist) if sl_dist > 0 else 0.0
                        active_tp = (entry_fill + tp_dist) if tp_dist > 0 else 0.0
                    else:
                        entry_fill = open_bid - slip_price
                        active_sl = (entry_fill + sl_dist) if sl_dist > 0 else 0.0
                        active_tp = (entry_fill - tp_dist) if tp_dist > 0 else 0.0

            # 3. Intrabar SL/TP evaluation during bar i
            if pos_dir != 0 and (active_sl > 0.0 or active_tp > 0.0):
                outcome = 0
                trig_fill = 0.0
                if (not is_bar_only_arr[i]) and ticks_by_bar_idx is not None and i in ticks_by_bar_idx:
                    tb, ta = ticks_by_bar_idx[i]
                    if len(tb) > 0:
                        outcome, trig_fill = resolve_intrabar_with_ticks_numba(
                            pos_dir, active_sl, active_tp, tb, ta, slip_price
                        )
                if outcome == 0 and (
                    is_bar_only_arr[i] or ticks_by_bar_idx is None or i not in ticks_by_bar_idx
                ):
                    outcome, trig_fill = _check_bar_only_conservative_sl_tp(
                        pos_dir,
                        active_sl,
                        active_tp,
                        open_bid,
                        float(high_bids[i]),
                        float(low_bids[i]),
                        spread_px,
                        slip_price,
                    )

                if outcome in (1, 2):
                    # Mid reference at trigger
                    trig_quote = trig_fill + slip_price if pos_dir == 1 else trig_fill - slip_price
                    trig_mid = (trig_quote + half_spread_px) if pos_dir == 1 else (trig_quote - half_spread_px)
                    ex_sp_half_usd = pos_lots * half_spread_px * usd_per_price_unit_per_lot
                    _close_position(
                        i,
                        trig_fill,
                        trig_mid,
                        ex_sp_half_usd,
                        "STOP_LOSS" if outcome == 1 else "TAKE_PROFIT",
                    )

            # 4. End-of-series forced mark-to-market close on final bar
            if i == n - 1 and pos_dir != 0:
                close_bid = float(close_bids[i])
                close_ask = close_bid + spread_px
                close_mid = close_bid + half_spread_px
                ex_fill = (close_bid - slip_price) if pos_dir == 1 else (close_ask + slip_price)
                ex_sp_half_usd = pos_lots * half_spread_px * usd_per_price_unit_per_lot
                _close_position(i, ex_fill, close_mid, ex_sp_half_usd, "END_OF_SERIES")

            # 5. Mark-to-market equity at Close(i)
            pos_series[i] = pos_dir * pos_lots
            if pos_dir != 0:
                close_bid = float(close_bids[i])
                close_ask = close_bid + spread_px
                mtm_px = close_bid if pos_dir == 1 else close_ask
                unreal = pos_dir * (mtm_px - entry_fill) * pos_lots * usd_per_price_unit_per_lot
                equity_curve[i] = cash_equity + unreal
            else:
                equity_curve[i] = cash_equity

            if equity_curve[i] > peak_equity:
                peak_equity = equity_curve[i]

        final_eq = float(equity_curve[-1]) if n > 0 else self.initial_capital_usd
        return ExecutionResult(
            equity_curve=equity_curve,
            position_lots_series=pos_series,
            trades=trades,
            initial_capital_usd=self.initial_capital_usd,
            final_equity_usd=final_eq,
        )
