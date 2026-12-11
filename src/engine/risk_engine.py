"""Broker-Aware Position Sizing, HAR-RV Target Volatility, Continuous Drawdown De-Leveraging & Margin Risk Engine."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float = 0.01  # 1.0% equity risk budget per trade
    target_annual_vol_pct: float = 0.15  # 15% annualized volatility target
    vol_sizing_sigma_mult: float = 2.0  # 2-sigma HAR-RV unit for inverse-volatility lot sizing
    max_sl_tail_risk_mult: float = 2.5  # hard tail-risk cap so SL loss <= 2.5x risk_per_trade_pct when vol is tiny
    enable_dd_deleveraging: bool = True  # continuous linear de-leveraging above dd_deleverage_start_pct
    dd_deleverage_start_pct: float = 0.03  # start linear de-leveraging at 3.0% drawdown
    dd_deleverage_full_pct: float = 0.20  # reach floor multiplier (0.25x) at 20.0% drawdown
    dd_deleverage_min_mult: float = 0.25  # minimum 0.25x lot multiplier before circuit-breaker halt
    max_leverage: float = 100.0  # conservative institutional leverage cap
    max_margin_utilization: float = 0.50  # max 50% equity committed to initial margin
    max_drawdown_halt_pct: float = 0.25  # hard circuit breaker halts new entries at 25% DD
    vol_floor_pct: float = 0.0  # optional volatility floor (e.g. 0.0025 = 25 bps) preventing chop over-leveraging
    fixed_lots: float | None = None  # optional fixed-lot override for unit diagnostics


class RiskEngine:
    """Enforces MT5 volume_min/max/step, HAR-RV inverse-vol sizing + SL coexistence, DD de-leveraging & margin."""

    def __init__(
        self,
        contract_size: float,
        trade_tick_size: float,
        trade_tick_value_usd: float,
        volume_min: float = 0.01,
        volume_max: float = 200.0,
        volume_step: float = 0.01,
    ) -> None:
        self.contract_size = float(contract_size)
        self.trade_tick_size = float(trade_tick_size)
        self.trade_tick_value_usd = float(trade_tick_value_usd)
        self.volume_min = float(volume_min)
        self.volume_max = float(volume_max)
        self.volume_step = float(volume_step)

    @classmethod
    def from_loaded_dataset(cls, dataset) -> "RiskEngine":
        cs = dataset.contract_specs
        return cls(
            contract_size=float(cs["contract_size"]),
            trade_tick_size=float(cs["trade_tick_size"]),
            trade_tick_value_usd=float(cs["trade_tick_value"]),
            volume_min=float(cs["volume_min"]),
            volume_max=float(cs["volume_max"]),
            volume_step=float(cs["volume_step"]),
        )

    def round_to_broker_step(self, raw_lots: float) -> float:
        """Floor-round to broker `volume_step`, clamp to `volume_max`, and zero out `< volume_min`."""
        if raw_lots <= 0.0 or math.isnan(raw_lots) or math.isinf(raw_lots):
            return 0.0
        clamped = min(raw_lots, self.volume_max)
        steps = math.floor((clamped + 1e-12) / self.volume_step)
        rounded = round(steps * self.volume_step, 8)
        if rounded < self.volume_min - 1e-12:
            return 0.0
        return rounded

    def usd_per_price_unit_per_lot(self) -> float:
        if self.trade_tick_size <= 0:
            return self.contract_size
        return self.trade_tick_value_usd / self.trade_tick_size

    def estimate_margin_per_lot_usd(self, reference_price: float, max_leverage: float) -> float:
        """Approximate notional margin in USD per 1.0 lot capped by institutional max_leverage."""
        notional_usd = reference_price * self.usd_per_price_unit_per_lot()
        return notional_usd / max(max_leverage, 1.0)

    @staticmethod
    def compute_drawdown_deleverage_multiplier(
        equity_usd: float,
        peak_equity_usd: float,
        cfg: RiskConfig | None = None,
    ) -> float:
        """Continuous linear drawdown de-leveraging:
        - DD <= 3.0% (and at High-Water Mark): 1.00x
        - 3.0% < DD < 20.0%: linear ramp from 1.00x down to 0.25x
        - 20.0% <= DD < 25.0%: 0.25x floor
        - DD >= 25.0%: 0.00x (hard circuit breaker halt)
        """
        rc = cfg or RiskConfig()
        if equity_usd <= 0.0:
            return 0.0
        if peak_equity_usd <= 0.0 or equity_usd >= peak_equity_usd:
            return 1.0

        cur_dd = (peak_equity_usd - equity_usd) / peak_equity_usd
        if cur_dd >= rc.max_drawdown_halt_pct:
            return 0.0
        if not rc.enable_dd_deleveraging or cur_dd <= rc.dd_deleverage_start_pct:
            return 1.0
        if cur_dd >= rc.dd_deleverage_full_pct:
            return float(rc.dd_deleverage_min_mult)

        span = max(rc.dd_deleverage_full_pct - rc.dd_deleverage_start_pct, 1e-9)
        progress = (cur_dd - rc.dd_deleverage_start_pct) / span
        mult = 1.0 - (1.0 - rc.dd_deleverage_min_mult) * progress
        return float(max(rc.dd_deleverage_min_mult, min(1.0, mult)))

    def compute_order_lots(
        self,
        equity_usd: float,
        peak_equity_usd: float,
        reference_price: float,
        sl_distance_price: float | None = None,
        volatility_price: float | None = None,
        conviction: float = 1.0,
        cfg: RiskConfig | None = None,
    ) -> float:
        """Compute broker-compliant lot size:
        - Prioritizes HAR-RV `volatility_price` (Target Volatility Sizing, 1/sigma) when provided,
          EVEN WHEN `sl_distance_price` is also present (eliminating SHADOWED_BY_BASE_SL_PRECEDENCE),
          while keeping `sl_distance_price` active for order SL placement and extreme tail-risk capping.
        - Applies Continuous Drawdown De-leveraging (1.0 -> 0.25x above 3% DD, 0.0 at 25% DD).
        """
        rc = cfg or RiskConfig()
        if equity_usd <= 0.0 or reference_price <= 0.0 or conviction <= 0.0:
            return 0.0

        dd_mult = self.compute_drawdown_deleverage_multiplier(equity_usd, peak_equity_usd, rc)
        if dd_mult <= 0.0:
            return 0.0

        val_per_unit = self.usd_per_price_unit_per_lot()
        conv = min(conviction, 1.0)

        if rc.fixed_lots is not None:
            raw_lots = rc.fixed_lots * conv
        elif volatility_price is not None and volatility_price > 0.0:
            # Stage 4 Fix #1 + Stage 5 Vol Floor: Target Volatility Sizing (MODEL_20 Yang-Zhang HAR-RV)
            eff_vol = max(volatility_price, rc.vol_floor_pct * reference_price) if rc.vol_floor_pct > 0.0 else volatility_price
            risk_budget_usd = equity_usd * rc.risk_per_trade_pct * conv * dd_mult
            vol_unit_usd = (rc.vol_sizing_sigma_mult * eff_vol) * val_per_unit
            raw_lots = risk_budget_usd / max(vol_unit_usd, 1e-9)

            if sl_distance_price is not None and sl_distance_price > 0.0:
                max_tail_loss_usd = risk_budget_usd * rc.max_sl_tail_risk_mult
                sl_loss_per_lot = sl_distance_price * val_per_unit
                max_sl_lots = max_tail_loss_usd / max(sl_loss_per_lot, 1e-9)
                raw_lots = min(raw_lots, max_sl_lots)
        elif sl_distance_price is not None and sl_distance_price > 0.0:
            risk_budget_usd = equity_usd * rc.risk_per_trade_pct * conv * dd_mult
            loss_per_lot = sl_distance_price * val_per_unit
            raw_lots = risk_budget_usd / max(loss_per_lot, 1e-9)
        else:
            risk_budget_usd = equity_usd * rc.risk_per_trade_pct * conv * dd_mult
            fallback_move_usd = (0.01 * reference_price) * val_per_unit
            raw_lots = risk_budget_usd / max(fallback_move_usd, 1e-9)

        # Margin cap
        margin_per_lot = self.estimate_margin_per_lot_usd(reference_price, rc.max_leverage)
        if margin_per_lot > 0.0:
            max_margin_lots = (equity_usd * rc.max_margin_utilization) / margin_per_lot
            raw_lots = min(raw_lots, max_margin_lots)

        return self.round_to_broker_step(raw_lots)
