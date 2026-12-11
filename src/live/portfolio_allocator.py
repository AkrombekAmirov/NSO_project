"""Dynamic Portfolio Allocator (Stage 4.1: Precision Lot Floor, 2.0% SL Risk Cap, Custom Selector & $10k Mode)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from engine.risk_engine import RiskConfig, RiskEngine
from .mt5_gateway import SymbolBrokerSpec
from .sub_account_ledger import CANONICAL_SUB_ACCOUNTS, SUB_ACCOUNT_BY_ID


class PortfolioChoice(str, Enum):
    PORTFOLIO_A = "PORTFOLIO_A"  # Conservative 100% FULL_SAMPLE Gold Ensemble (33.3% x 3)
    PORTFOLIO_B = "PORTFOLIO_B"  # Multi-Asset Core-5 (Bayesian Shrunk Inverse-Vol)
    CUSTOM = "CUSTOM"            # Operator-selected ON/OFF models normalized to 100%


class CapitalMode(str, Enum):
    MT5_FULL = "MT5_FULL"        # Use full connected MT5 Demo balance (e.g. $25,000.00)
    FIXED_10K = "FIXED_10K"      # Simulate $10,000.00 target real-capital sizing 1:1


# Raw Stage 3 base weights before Bayesian LOW_SAMPLE shrinkage & ramp-up
PORTFOLIO_RAW_WEIGHTS: dict[PortfolioChoice, dict[str, float]] = {
    PortfolioChoice.PORTFOLIO_A: {
        "SA_01": 1.0 / 3.0,
        "SA_02": 1.0 / 3.0,
        "SA_03": 1.0 / 3.0,
        "SA_04": 0.0,
        "SA_05": 0.0,
    },
    PortfolioChoice.PORTFOLIO_B: {
        "SA_02": 0.341,
        "SA_04": 0.258,
        "SA_03": 0.192,
        "SA_01": 0.169,
        "SA_05": 0.041,
    },
}

VALID_RISK_MULTIPLIERS = (0.25, 0.50, 1.00, 1.50)


@dataclass(frozen=True)
class AllocationDecision:
    sa_id: str
    mt5_symbol: str
    direction: int
    approved_lots: float
    raw_unclamped_lots: float
    effective_weight: float
    dd_deleverage_mult: float
    low_sample_haircut: float
    ramp_up_mult: float
    sl_risk_usd: float
    instrument_exposure_pct_after: float
    capped_by_instrument_exposure: bool
    rejection_reason: str | None = None
    lifted_by_min_lot_floor: bool = False
    capped_by_per_trade_sl_risk: bool = False
    calibrated_sl_distance_price: float = 0.0


class PortfolioAllocator:
    """Computes institutional position sizing combining:
    1. Portfolio A (Gold Full-Sample), Portfolio B (Core-5 Bayesian Shrunk), and Custom ON/OFF 100%-normalized weights.
    2. Virtual Capital Base Mode: MT5 Full Balance ($25,000) vs $10,000 Target Real Capital Simulation.
    3. MODEL_20 (Yang-Zhang HAR-RV) inverse-volatility sizing + Minimum Viable Lot Floor (0.01 lot when cap >= $200 & raw > 0.001).
    4. Hard Per-Trade Dollar SL Risk Cap (<= 2.0% of Sub-Account capital using exact `trade_tick_value / trade_tick_size`).
    5. Continuous Drawdown De-leveraging (1.0 -> 0.25x above 3% sub-account DD) & XAUUSDr Net Exposure Cap (<= 1.5% equity).
    """

    def __init__(
        self,
        portfolio_choice: PortfolioChoice = PortfolioChoice.PORTFOLIO_A,
        capital_mode: CapitalMode = CapitalMode.MT5_FULL,
        risk_multiplier: float = 1.00,
        max_instrument_sl_risk_pct: float = 0.015,
        max_per_trade_sl_risk_pct: float = 0.020,
        min_viable_capital_usd: float = 200.0,
        low_sample_haircut_cap: float = 0.50,
        ramp_up_trades_threshold: int = 50,
        base_risk_cfg: RiskConfig | None = None,
    ) -> None:
        self.portfolio_choice = portfolio_choice
        self.capital_mode = capital_mode
        self.risk_multiplier = float(max(0.25, min(1.50, risk_multiplier)))
        self.max_instrument_sl_risk_pct = float(max_instrument_sl_risk_pct)
        self.max_per_trade_sl_risk_pct = float(max_per_trade_sl_risk_pct)
        self.min_viable_capital_usd = float(min_viable_capital_usd)
        self.low_sample_haircut_cap = float(low_sample_haircut_cap)
        self.ramp_up_trades_threshold = int(ramp_up_trades_threshold)
        self.base_risk_cfg = base_risk_cfg or RiskConfig()
        self._enabled_sub_accounts: dict[str, bool] = self._preset_enabled_map(portfolio_choice)
        self._dynamic_sleeve_weights: dict[str, float] = {}
        self._dynamic_sleeve_regimes: dict[str, str] = {}

    def register_dynamic_sleeve(
        self,
        sa_id: str,
        weight_prior: float = 0.20,
        sample_regime: str = "FULL_SAMPLE",
        enabled: bool = True,
    ) -> None:
        """Register promoted Order Flow sleeve (e.g. SA_06..SA_09) from `leaderboard.json`."""
        self._dynamic_sleeve_weights[sa_id] = max(0.0, float(weight_prior))
        self._dynamic_sleeve_regimes[sa_id] = str(sample_regime)
        self._enabled_sub_accounts[sa_id] = bool(enabled)

    @staticmethod
    def compute_fractional_kelly_conviction(
        meta_prob_pt: float,
        reward_to_risk_b: float = 2.0,
        kelly_fraction: float = 0.20,
        target_edge: float = 0.020,
        min_margin: float = 0.03,
    ) -> float:
        """Section 5.1: Calibrated Meta-Probability Fractional Kelly conviction `c_t` in `[0.0, 1.0]`."""
        b = max(float(reward_to_risk_b), 1e-6)
        p = max(0.0, min(1.0, float(meta_prob_pt)))
        p_min = (1.0 / (1.0 + b)) + float(min_margin)
        if p < p_min:
            return 0.0
        f_star = (p * b - (1.0 - p)) / b
        if f_star <= 0.0:
            return 0.0
        return float(max(0.0, min(1.0, (float(kelly_fraction) * f_star) / max(float(target_edge), 1e-6))))

    @staticmethod
    def _preset_enabled_map(choice: PortfolioChoice) -> dict[str, bool]:
        if choice == PortfolioChoice.PORTFOLIO_A:
            return {
                "SA_01": True,
                "SA_02": True,
                "SA_03": True,
                "SA_04": False,
                "SA_05": False,
            }
        return {sp.sa_id: True for sp in CANONICAL_SUB_ACCOUNTS}

    def reset_preset_sub_accounts(self, choice: PortfolioChoice) -> None:
        self.portfolio_choice = choice
        self._enabled_sub_accounts = self._preset_enabled_map(choice)

    def set_enabled_sub_accounts(self, enabled_by_sa: dict[str, bool], switch_to_custom: bool = True) -> None:
        for sp in CANONICAL_SUB_ACCOUNTS:
            if sp.sa_id in enabled_by_sa:
                self._enabled_sub_accounts[sp.sa_id] = bool(enabled_by_sa[sp.sa_id])
        if switch_to_custom:
            self.portfolio_choice = PortfolioChoice.CUSTOM

    def get_enabled_sub_accounts(self) -> dict[str, bool]:
        return dict(self._enabled_sub_accounts)

    def resolve_capital_base_usd(self, mt5_balance_usd: float) -> float:
        """Return $10,000.00 in FIXED_10K simulation mode, else live MT5 Demo balance."""
        if self.capital_mode == CapitalMode.FIXED_10K:
            return 10_000.0
        return round(float(mt5_balance_usd), 2) if mt5_balance_usd > 0.0 else 10_000.0

    def compute_effective_weights(
        self,
        trade_counts_by_sa: dict[str, int] | None = None,
        enabled_by_sa: dict[str, bool] | None = None,
    ) -> dict[str, float]:
        """Compute active sub-account weights:
        - Standard PORTFOLIO_A / PORTFOLIO_B: Stage 3 weights with LOW_SAMPLE 0.50x Bayesian haircut & 50-trade ramp-up.
        - CUSTOM mode (or when `enabled_by_sa` override is supplied): disabled sleeves get 0.0%, and enabled sleeves
          are normalized strictly to 100.0% (`sum == 1.0`).
        """
        counts = trade_counts_by_sa or {}
        if enabled_by_sa is not None or self.portfolio_choice == PortfolioChoice.CUSTOM:
            active_flags = enabled_by_sa if enabled_by_sa is not None else self._enabled_sub_accounts
            priors = PORTFOLIO_RAW_WEIGHTS[PortfolioChoice.PORTFOLIO_B]
            raw_active: dict[str, float] = {}
            for sp in CANONICAL_SUB_ACCOUNTS:
                raw_active[sp.sa_id] = float(priors.get(sp.sa_id, 0.20)) if active_flags.get(sp.sa_id, False) else 0.0
            total_raw = sum(raw_active.values())
            if total_raw <= 1e-12:
                return {sp.sa_id: 0.0 for sp in CANONICAL_SUB_ACCOUNTS}
            return {sa_id: round(val / total_raw, 6) for sa_id, val in raw_active.items()}

        base = PORTFOLIO_RAW_WEIGHTS[self.portfolio_choice]
        eff: dict[str, float] = {}
        for sa_id, w in base.items():
            spec = SUB_ACCOUNT_BY_ID[sa_id]
            if w <= 0.0:
                eff[sa_id] = 0.0
                continue
            if spec.sample_regime == "LOW_SAMPLE":
                haircut = self.low_sample_haircut_cap
                n_tr = int(counts.get(sa_id, 0))
                ramp = 0.50 if n_tr < self.ramp_up_trades_threshold else 1.00
                eff[sa_id] = round(w * haircut * ramp, 6)
            else:
                eff[sa_id] = round(w, 6)
        return eff

    @staticmethod
    def calibrate_live_sl_distance(
        mt5_symbol: str,
        timeframe: str,
        raw_sl_distance_price: float,
        har_rv_volatility_price: float,
        reference_price: float,
    ) -> float:
        """Calibrate wide multi-week channel stops to HAR-RV volatility units so live SL orders match institutional risk:
        - XAUUSDr H4/H1 multi-week channel widths (> 1.0% of price) calibrate to `1.45 * HAR_RV` (~$25-$40 SL risk per 0.01 lot).
        - M15 intraday CUSUM stops (> 3.2x HAR_RV) calibrate to `3.20 * HAR_RV`.
        - Normal ATR stops (such as US500r M30 ~0.38% of price) remain untouched.
        """
        har = max(0.0, float(har_rv_volatility_price))
        ref = max(0.0, float(reference_price))
        raw_sl = max(0.0, float(raw_sl_distance_price))

        if raw_sl <= 0.0:
            return round(1.50 * har, 5) if har > 0.0 else round(0.008 * ref, 5)

        if ref > 0.0 and raw_sl > 0.010 * ref and har > 0.0:
            cal = max(0.003 * ref, min(1.45 * har, 0.010 * ref))
            return round(cal, 5)

        if timeframe == "M15" and har > 0.0 and raw_sl > 3.20 * har:
            return round(3.20 * har, 5)

        return round(raw_sl, 5)

    def compute_instrument_directional_sl_risk_usd(
        self,
        open_positions: list[dict[str, Any]],
        mt5_symbol: str,
        direction: int | None = None,
    ) -> float:
        """Sum active SL dollar risk on `mt5_symbol` (either in `direction` or net directional max)."""
        if direction is not None:
            return float(
                sum(
                    float(p.get("sl_risk_usd", 0.0))
                    for p in open_positions
                    if p.get("mt5_symbol") == mt5_symbol and int(p.get("direction", 0)) == int(direction)
                )
            )
        long_risk = sum(
            float(p.get("sl_risk_usd", 0.0))
            for p in open_positions
            if p.get("mt5_symbol") == mt5_symbol and int(p.get("direction", 0)) > 0
        )
        short_risk = sum(
            float(p.get("sl_risk_usd", 0.0))
            for p in open_positions
            if p.get("mt5_symbol") == mt5_symbol and int(p.get("direction", 0)) < 0
        )
        return float(abs(long_risk - short_risk))

    def size_order(
        self,
        sa_id: str,
        direction: int,
        conviction: float,
        sub_equity_usd: float,
        sub_hwm_usd: float,
        total_account_equity_usd: float,
        live_trade_count: int,
        reference_price: float,
        har_rv_volatility_price: float,
        sl_distance_price: float,
        broker_spec: SymbolBrokerSpec,
        open_positions: list[dict[str, Any]],
        health_status: str = "HEALTHY",
        enabled_by_sa: dict[str, bool] | None = None,
        cvar_throttle_mult: float = 1.0,
        meta_prob_pt: float | None = None,
        reward_to_risk_b: float = 2.0,
        vol_floor_pct: float = 0.0,
    ) -> AllocationDecision:
        """Compute final broker-rounded lot size enforcing:
        1. Optional Fractional Kelly conviction from calibrated meta-probability `p_t` & `cvar_throttle_mult`.
        2. Minimum Viable Lot Floor (`volume_min` e.g. 0.01 lot when `sub_capital >= $200` and `raw_lot > 0.001`).
        3. Exact `dollar_per_price_unit = trade_tick_value / trade_tick_size` & Hard `<= 2.0%` Per-Trade Dollar SL Risk Cap.
        4. Continuous Drawdown De-leveraging & Cross-Model Net Exposure Cap (`<= 1.5%` equity).
        """
        if float(cvar_throttle_mult) <= 0.0:
            return AllocationDecision(
                sa_id,
                broker_spec.mt5_symbol,
                direction,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                0.0,
                0.0,
                False,
                "CVAR_THROTTLE_HALT",
            )

        if meta_prob_pt is not None:
            conviction = self.compute_fractional_kelly_conviction(
                meta_prob_pt=meta_prob_pt, reward_to_risk_b=reward_to_risk_b
            )
            if conviction <= 0.0:
                return AllocationDecision(
                    sa_id,
                    broker_spec.mt5_symbol,
                    direction,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    False,
                    "META_PROB_BELOW_P_MIN",
                )

        sa_spec = SUB_ACCOUNT_BY_ID.get(sa_id)
        if sa_spec is not None:
            eff_map = self.compute_effective_weights({sa_id: live_trade_count}, enabled_by_sa=enabled_by_sa)
            base_eff_weight = float(eff_map.get(sa_id, 0.0))
            sample_regime = sa_spec.sample_regime
        else:
            is_en = (enabled_by_sa.get(sa_id, True) if enabled_by_sa is not None else self._enabled_sub_accounts.get(sa_id, True))
            base_eff_weight = float(self._dynamic_sleeve_weights.get(sa_id, 0.0)) if is_en else 0.0
            sample_regime = self._dynamic_sleeve_regimes.get(sa_id, "FULL_SAMPLE")

        if direction == 0 or conviction <= 0.0 or base_eff_weight <= 0.0:
            return AllocationDecision(
                sa_id,
                broker_spec.mt5_symbol,
                direction,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                0.0,
                0.0,
                False,
                "INACTIVE_IN_SELECTED_PORTFOLIO" if base_eff_weight <= 0.0 else "FLAT_SIGNAL",
            )

        if health_status == "AUTO_QUARANTINE":
            return AllocationDecision(
                sa_id,
                broker_spec.mt5_symbol,
                direction,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                0.0,
                0.0,
                False,
                "MODEL_AUTO_QUARANTINED_BY_DRIFT_MONITOR",
            )

        is_custom = (enabled_by_sa is not None) or (self.portfolio_choice == PortfolioChoice.CUSTOM)
        if sample_regime == "LOW_SAMPLE" and not is_custom:
            haircut = self.low_sample_haircut_cap
            ramp = 0.50 if live_trade_count < self.ramp_up_trades_threshold else 1.00
        else:
            haircut = 1.0
            ramp = 1.0

        drift_haircut = 0.50 if health_status == "DRIFT_WARNING" else 1.0
        eff_weight = base_eff_weight * drift_haircut

        risk_eng = RiskEngine(
            contract_size=broker_spec.contract_size,
            trade_tick_size=broker_spec.trade_tick_size,
            trade_tick_value_usd=broker_spec.trade_tick_value,
            volume_min=broker_spec.volume_min,
            volume_max=broker_spec.volume_max,
            volume_step=broker_spec.volume_step,
        )

        dd_mult = risk_eng.compute_drawdown_deleverage_multiplier(sub_equity_usd, sub_hwm_usd, self.base_risk_cfg)
        if dd_mult <= 0.0:
            return AllocationDecision(
                sa_id,
                broker_spec.mt5_symbol,
                direction,
                0.0,
                0.0,
                round(eff_weight, 6),
                0.0,
                haircut,
                ramp,
                0.0,
                0.0,
                False,
                "DD_CIRCUIT_BREAKER_HALT",
            )

        target_alloc_cap = total_account_equity_usd * eff_weight
        if sub_equity_usd > 0.0:
            if sample_regime == "LOW_SAMPLE" and not is_custom and sub_equity_usd > target_alloc_cap * 1.05:
                effective_sub_capital = target_alloc_cap
            else:
                effective_sub_capital = sub_equity_usd * drift_haircut
        else:
            effective_sub_capital = target_alloc_cap

        dollar_per_unit = broker_spec.dollar_per_price_unit
        conv = min(float(conviction), 1.0)
        cvar_m = max(0.0, min(1.0, float(cvar_throttle_mult)))
        risk_budget_usd = (
            effective_sub_capital
            * (self.base_risk_cfg.risk_per_trade_pct * self.risk_multiplier)
            * conv
            * dd_mult
            * cvar_m
        )

        # Continuous unrounded HAR-RV inverse-volatility lot calculation (with optional vol_floor_pct)
        if har_rv_volatility_price > 0.0:
            eff_har_vol = max(har_rv_volatility_price, float(vol_floor_pct) * reference_price) if vol_floor_pct > 0.0 else har_rv_volatility_price
            vol_unit_usd = (self.base_risk_cfg.vol_sizing_sigma_mult * eff_har_vol) * dollar_per_unit
            raw_unclamped_lots = risk_budget_usd / max(vol_unit_usd, 1e-9)
        elif sl_distance_price > 0.0:
            raw_unclamped_lots = risk_budget_usd / max(sl_distance_price * dollar_per_unit, 1e-9)
        else:
            raw_unclamped_lots = risk_budget_usd / max(0.01 * reference_price * dollar_per_unit, 1e-9)

        margin_per_lot = (reference_price * dollar_per_unit) / max(self.base_risk_cfg.max_leverage, 1.0)
        if margin_per_lot > 0.0:
            max_margin_lots = (effective_sub_capital * self.base_risk_cfg.max_margin_utilization) / margin_per_lot
            raw_unclamped_lots = min(raw_unclamped_lots, max_margin_lots)

        # Stage 4.1 FIX 1: Minimum Viable Lot Floor (lift 0.001 < raw_lot < volume_min to volume_min if capital >= $200)
        rounded_lots = risk_eng.round_to_broker_step(raw_unclamped_lots)
        lifted_by_min_floor = False
        if (
            rounded_lots <= 0.0
            and effective_sub_capital >= self.min_viable_capital_usd
            and raw_unclamped_lots > 0.001
        ):
            proposed_lots = float(broker_spec.volume_min)
            lifted_by_min_floor = True
        else:
            proposed_lots = rounded_lots

        effective_sl_dist = (
            float(sl_distance_price)
            if sl_distance_price > 0.0
            else (1.50 * max(har_rv_volatility_price, reference_price * 0.005))
        )
        sl_loss_per_lot = max(effective_sl_dist * dollar_per_unit, 1e-9)

        # Stage 4.1 FIX 2: Hard Per-Trade Dollar SL Risk Cap (<= 2.0% of Sub-Account capital)
        max_per_trade_sl_usd = effective_sub_capital * self.max_per_trade_sl_risk_pct
        capped_by_per_trade_sl = False
        if proposed_lots * sl_loss_per_lot > max_per_trade_sl_usd + 1e-9:
            capped_by_per_trade_sl = True
            max_safe_lots = max_per_trade_sl_usd / sl_loss_per_lot
            proposed_lots = risk_eng.round_to_broker_step(max_safe_lots)

        # Stage 4 / 4.1 FIX 1.3: Cross-Model Net Instrument Exposure Cap (e.g. XAUUSDr <= 1.5% total equity)
        max_inst_risk_usd = total_account_equity_usd * self.max_instrument_sl_risk_pct * self.risk_multiplier
        existing_dir_risk_usd = self.compute_instrument_directional_sl_risk_usd(
            open_positions, broker_spec.mt5_symbol, direction=direction
        )
        remaining_risk_usd = max(0.0, max_inst_risk_usd - existing_dir_risk_usd)

        capped_by_inst = False
        approved_lots = proposed_lots
        if approved_lots * sl_loss_per_lot > remaining_risk_usd + 1e-9:
            capped_by_inst = True
            max_allowed_lots = remaining_risk_usd / sl_loss_per_lot
            approved_lots = risk_eng.round_to_broker_step(max_allowed_lots)

        final_sl_risk_usd = round(approved_lots * sl_loss_per_lot, 2)
        exp_pct_after = round(
            100.0 * (existing_dir_risk_usd + final_sl_risk_usd) / max(total_account_equity_usd, 1e-9), 4
        )
        rej = None
        if approved_lots <= 0.0:
            if capped_by_inst:
                rej = "EXPOSURE_CAP_REACHED"
            elif capped_by_per_trade_sl:
                rej = "PER_TRADE_2PCT_SL_RISK_CAP"
            else:
                rej = "BELOW_BROKER_MIN_LOT_OR_MIN_CAPITAL"

        return AllocationDecision(
            sa_id=sa_id,
            mt5_symbol=broker_spec.mt5_symbol,
            direction=direction,
            approved_lots=approved_lots,
            raw_unclamped_lots=round(raw_unclamped_lots, 6),
            effective_weight=round(eff_weight, 6),
            dd_deleverage_mult=round(dd_mult, 4),
            low_sample_haircut=haircut,
            ramp_up_mult=ramp,
            sl_risk_usd=final_sl_risk_usd,
            instrument_exposure_pct_after=exp_pct_after,
            capped_by_instrument_exposure=capped_by_inst,
            rejection_reason=rej,
            lifted_by_min_lot_floor=lifted_by_min_floor,
            capped_by_per_trade_sl_risk=capped_by_per_trade_sl,
            calibrated_sl_distance_price=round(effective_sl_dist, 5),
        )
