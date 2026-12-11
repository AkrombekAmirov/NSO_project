"""Institutional Cost Engine: RESEARCH_MODE vs FINAL_COST_VERIFIED_MODE, 0/1/2-Tick Slippage & Swap Separation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import pandas as pd


class CostMode(str, Enum):
    RESEARCH_MODE = "RESEARCH_MODE"
    FINAL_COST_VERIFIED_MODE = "FINAL_COST_VERIFIED_MODE"


VALID_SLIPPAGE_STRESS_TICKS = (0, 1, 2)


@dataclass(frozen=True)
class InstrumentCostSpec:
    canonical_instrument: str
    mt5_symbol: str
    point: float
    trade_tick_size: float
    trade_tick_value_usd: float
    contract_size: float
    commission_per_lot_per_side_usd: float
    commission_verification_status: str
    tick_spread_median_pts: float
    tick_spread_avg_pts: float
    spread_mismatch_flag: str
    swap_mode: int
    swap_long: float
    swap_short: float
    swap_rollover3days: int  # weekday index: 0=Sun..3=Wed in MT5 convention (3 -> Wednesday)


class CostEngine:
    """Computes verified Exness Raw Spread costs, 0/1/2-tick slippage scenarios, and intraday vs overnight swap."""

    def __init__(
        self,
        spec: InstrumentCostSpec,
        mode: CostMode = CostMode.FINAL_COST_VERIFIED_MODE,
        slippage_ticks: int = 0,
        enable_overnight_swap: bool = True,
    ) -> None:
        if slippage_ticks < 0:
            raise ValueError(f"slippage_ticks must be >= 0, got {slippage_ticks}")
        if mode == CostMode.FINAL_COST_VERIFIED_MODE and spec.commission_verification_status != "VERIFIED_EXNESS_RAW":
            raise RuntimeError(
                f"Cannot run FINAL_COST_VERIFIED_MODE on unverified commission spec: "
                f"{spec.commission_verification_status}"
            )
        self.spec = spec
        self.mode = mode
        self.slippage_ticks = int(slippage_ticks)
        self.enable_overnight_swap = bool(enable_overnight_swap)

    @classmethod
    def from_loaded_dataset(
        cls,
        dataset,
        mode: CostMode = CostMode.FINAL_COST_VERIFIED_MODE,
        slippage_ticks: int = 0,
        enable_overnight_swap: bool = True,
    ) -> "CostEngine":
        cs = dataset.contract_specs
        co = dataset.cost_specs
        spec = InstrumentCostSpec(
            canonical_instrument=dataset.canonical_instrument,
            mt5_symbol=dataset.mt5_symbol,
            point=float(cs["point"]),
            trade_tick_size=float(cs["trade_tick_size"]),
            trade_tick_value_usd=float(cs["trade_tick_value"]),
            contract_size=float(cs["contract_size"]),
            commission_per_lot_per_side_usd=float(co["commission_per_lot_per_side_usd"]),
            commission_verification_status=str(co["commission_verification_status"]),
            tick_spread_median_pts=float(co["tick_spread_median_pts"]),
            tick_spread_avg_pts=float(co["tick_spread_avg_pts"]),
            spread_mismatch_flag=str(co["spread_mismatch_flag"]),
            swap_mode=int(cs["swap_mode"]),
            swap_long=float(cs["swap_long"]),
            swap_short=float(cs["swap_short"]),
            swap_rollover3days=int(cs["swap_rollover3days"]),
        )
        return cls(
            spec=spec,
            mode=mode,
            slippage_ticks=slippage_ticks,
            enable_overnight_swap=enable_overnight_swap,
        )

    def usd_per_price_unit_per_lot(self) -> float:
        """USD PnL change per 1.0 price unit move on 1.0 standard lot."""
        if self.spec.trade_tick_size <= 0:
            return self.spec.contract_size
        return self.spec.trade_tick_value_usd / self.spec.trade_tick_size

    def slippage_price_per_side(self) -> float:
        """Adverse slippage in price units per side (0, 1, or 2 ticks)."""
        if self.mode == CostMode.RESEARCH_MODE:
            return 0.0
        return float(self.slippage_ticks) * self.spec.trade_tick_size

    def round_turn_commission_usd(self, lots: float) -> float:
        """Exact formula: RoundTurnCommission = Lots * CommissionPerLotPerSide * 2."""
        if self.mode == CostMode.RESEARCH_MODE:
            return 0.0
        return float(lots) * self.spec.commission_per_lot_per_side_usd * 2.0

    def effective_spread_price(self, bar_spread_pts: float, is_bar_only: bool) -> float:
        """Compute executable Bid-Ask spread in price units without underestimating BAR_ONLY zero-spread bars."""
        if self.mode == CostMode.RESEARCH_MODE:
            return 0.0

        fallback_pts = max(self.spec.tick_spread_median_pts, self.spec.tick_spread_avg_pts)
        if self.spec.spread_mismatch_flag == "SPREAD_MISMATCH_FLAG":
            # When M1 bar spread diverges from verified historical tick distribution (e.g. USTECr/US500r),
            # prioritize verified tick median (or max with bar spread if positive and in 2026).
            pts = self.spec.tick_spread_median_pts if bar_spread_pts <= 0 else min(
                max(bar_spread_pts, self.spec.tick_spread_median_pts),
                max(self.spec.tick_spread_avg_pts * 2.0, self.spec.tick_spread_median_pts),
            )
        elif is_bar_only and bar_spread_pts <= 0.0:
            # Older historical MT5 M1 bars often record spread=0; use verified tick spread fallback
            pts = fallback_pts
        else:
            pts = bar_spread_pts if bar_spread_pts > 0.0 else self.spec.tick_spread_avg_pts

        return float(pts) * self.spec.point

    @staticmethod
    def count_rollover_nights(
        entry_time_utc: pd.Timestamp,
        exit_time_utc: pd.Timestamp,
        triple_swap_mt5_weekday: int = 3,
    ) -> int:
        """Count rollover nights (22:00 UTC server rollover) with triple-swap day multiplier.

        Intraday positions opened and closed within the same rollover session return 0 nights ($0.00 swap).
        MT5 weekday convention: Sunday=0, Monday=1, Tuesday=2, Wednesday=3, Thursday=4, Friday=5.
        Pandas weekday convention: Monday=0, Tuesday=1, Wednesday=2, Thursday=3, Friday=4, Saturday=5, Sunday=6.
        """
        t_in = pd.Timestamp(entry_time_utc).tz_convert("UTC")
        t_out = pd.Timestamp(exit_time_utc).tz_convert("UTC")
        if t_out <= t_in:
            return 0

        # Shift by +2 hours so 22:00 UTC rollover aligns with midnight date boundary
        s_in = (t_in + pd.Timedelta(hours=2)).floor("D")
        s_out = (t_out + pd.Timedelta(hours=2)).floor("D")
        if s_out <= s_in:
            return 0  # Strictly intraday: zero rollover crossings!

        # Convert MT5 weekday (1=Mon..5=Fri) to Pandas weekday (0=Mon..4=Fri)
        pd_triple_day = (triple_swap_mt5_weekday - 1) % 7
        nights = 0
        cur = s_in
        while cur < s_out:
            wd = cur.weekday()  # Rollover occurring at end of trading day `cur`
            if wd < 5:  # Mon..Fri rollovers (weekend Sat/Sun do not charge extra rollovers)
                nights += 3 if wd == pd_triple_day else 1
            cur += pd.Timedelta(days=1)
        return nights

    def compute_swap_usd(
        self,
        direction: int,
        lots: float,
        entry_time_utc: pd.Timestamp,
        exit_time_utc: pd.Timestamp,
    ) -> float:
        """Compute net swap cost in USD (positive = cost deducted from equity; negative = swap credit)."""
        if self.mode == CostMode.RESEARCH_MODE or not self.enable_overnight_swap:
            return 0.0

        nights = self.count_rollover_nights(
            entry_time_utc, exit_time_utc, self.spec.swap_rollover3days
        )
        if nights == 0:
            return 0.0

        swap_rate = self.spec.swap_long if direction == 1 else self.spec.swap_short
        if abs(swap_rate) < 1e-12:
            return 0.0

        # MT5 swap_mode == 1: swap in instrument points per standard lot per night
        point_val_usd = self.spec.point * self.usd_per_price_unit_per_lot()
        # Note: negative swap_long (e.g. -467.9 pts on XAUUSDr) is a CHARGE, so cost_usd > 0
        swap_pnl_usd = float(lots) * float(nights) * swap_rate * point_val_usd
        return -swap_pnl_usd
