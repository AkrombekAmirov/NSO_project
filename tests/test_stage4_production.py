"""Stage 4 Hedge-Fund Production Test Suite (`tests/test_stage4_production.py`).

Verifies:
1. `risk_engine.py`: MODEL_20 HAR-RV inverse-volatility sizing coexisting with preserved `sl_distance_price`.
2. Continuous Drawdown De-leveraging (1.0 -> 0.25x linear ramp across 3%..20% DD, 1.0x recovery at HWM).
3. `LOW_SAMPLE` Bayesian Shrinkage (0.50x) + 50-trade Ramp-Up & Cross-Model `XAUUSDr` 1.5% Exposure Cap.
4. Strict DEMO Account Lock (`SecurityViolationError` blocking REAL/CONTEST accounts).
5. SQLite Idempotency (`magic + bar_close_utc`), Broker Reconciliation, Pre-Trade Guards, Shadow Mode & Drift Monitor.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
from pathlib import Path
import numpy as np
import pytest

from cli.run_single_model import resolve_model
from engine.data_loader import load_canonical_dataset
from engine.execution_engine import ExecutionEngine
from engine.cost_engine import CostEngine, CostMode
from engine.risk_engine import RiskConfig, RiskEngine
from engine.signal_engine import DirectAlphaModel, SignalEngine, VolatilityRiskModel
from live.drift_monitor import HealthStatus, OnlineDriftMonitor
from live.execution_tca_engine import ExecutionMode, ExecutionTCAEngine
from live.mt5_gateway import MT5Gateway, SecurityViolationError
from live.portfolio_allocator import PortfolioAllocator, PortfolioChoice
from live.sub_account_ledger import DuplicateBarExecutionError, SubAccountLedger


# --- Deterministic Mock MT5 Terminal for Security & Order Routing Tests ---
@dataclass
class _MockAccountInfo:
    trade_mode: int
    server: str = "Exness-MT5Trial15"
    login: int = 12345678
    currency: str = "USD"
    balance: float = 10_000.0
    equity: float = 10_000.0
    margin_free: float = 10_000.0
    trade_allowed: bool = True


@dataclass
class _MockTerminalInfo:
    connected: bool = True
    trade_allowed: bool = True
    ping_last: int = 11500  # 11.5 ms in microseconds


@dataclass
class _MockTick:
    bid: float
    ask: float
    time_msc: int = 1796800000000


class _MockMT5Module:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE = 10009

    def __init__(self, trade_mode: int = 0) -> None:
        self.trade_mode = trade_mode
        self.orders_sent: list[dict] = []

    def initialize(self) -> bool:
        return True

    def shutdown(self) -> None:
        return None

    def last_error(self):
        return (0, "OK")

    def account_info(self):
        return _MockAccountInfo(trade_mode=self.trade_mode)

    def terminal_info(self):
        return _MockTerminalInfo()

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return True

    def symbol_info(self, symbol: str):
        return None  # uses registry snapshot

    def symbol_info_tick(self, symbol: str):
        if symbol == "XAUUSDr":
            return _MockTick(bid=2650.000, ask=2650.090)  # 90 pts
        if symbol == "US500r":
            return _MockTick(bid=6000.00, ask=6000.03)
        return _MockTick(bid=21000.00, ask=21000.06)

    def order_send(self, request: dict):
        self.orders_sent.append(request)

        @dataclass
        class _Res:
            retcode: int = 10009
            order: int = 99001122
            deal: int = 99001122
            price: float = float(request["price"]) + 0.002  # +2 pts simulated slippage
            comment: str = "Done"

        return _Res()


def test_har_rv_target_vol_sizing_coexists_with_sl_distance_price() -> None:
    """Fix #1: Verify volatility_price drives inverse-vol lot sizing WHILE sl_distance_price stays active."""
    risk = RiskEngine(
        contract_size=100.0,
        trade_tick_size=0.001,
        trade_tick_value_usd=0.10,  # $100 per 1.00 price move per 1.0 lot
        volume_min=0.01,
        volume_max=200.0,
        volume_step=0.01,
    )
    # Fixed SL distance = $20.0, while HAR-RV forecast volatility doubles from $5.0 to $10.0
    lots_low_vol = risk.compute_order_lots(
        equity_usd=10_000.0,
        peak_equity_usd=10_000.0,
        reference_price=2600.0,
        sl_distance_price=20.0,
        volatility_price=5.0,  # 2*sigma = $10 -> $100 / ($10 * 100) = 0.10 lot
    )
    lots_high_vol = risk.compute_order_lots(
        equity_usd=10_000.0,
        peak_equity_usd=10_000.0,
        reference_price=2600.0,
        sl_distance_price=20.0,
        volatility_price=10.0,  # 2*sigma = $20 -> $100 / ($20 * 100) = 0.05 lot
    )
    assert lots_low_vol == pytest.approx(0.10)
    assert lots_high_vol == pytest.approx(0.05)
    assert lots_low_vol == pytest.approx(2.0 * lots_high_vol)

    # Also verify full SignalEngine + ExecutionEngine integration with MODEL_03 + MODEL_20 on XAUUSD H4:
    # Trades MUST carry active Stop-Loss AND differ in sizing from un-scaled MODEL_03!
    ds = load_canonical_dataset("XAUUSD", timeframe="H4", verify_hash=False)
    sub = ds.bars.iloc[-400:].reset_index(drop=True)
    m03 = resolve_model("MODEL_03", {})
    m20 = resolve_model("MODEL_20", {})
    assert isinstance(m03, DirectAlphaModel) and isinstance(m20, VolatilityRiskModel)
    m03.fit_in_sample(sub.iloc[:200])
    m20.fit_in_sample(sub.iloc[:200])

    sig_no_vol = SignalEngine.generate(m03, sub)
    sig_with_m20 = SignalEngine.generate(m03, sub, vol_model=m20)
    assert sig_with_m20.sl_distance_price_at_open_t1 is not None
    assert np.any(sig_with_m20.sl_distance_price_at_open_t1 > 0.0)
    assert sig_with_m20.volatility_at_open_t1 is not None

    ee = ExecutionEngine(
        CostEngine.from_loaded_dataset(ds, mode=CostMode.FINAL_COST_VERIFIED_MODE, slippage_ticks=1),
        RiskEngine.from_loaded_dataset(ds),
        initial_capital_usd=25_000.0,
    )
    res_a = ee.run(sub, sig_no_vol.exec_at_open_t1, sl_distance_open_t1=sig_no_vol.sl_distance_price_at_open_t1)
    res_b = ee.run(
        sub,
        sig_with_m20.exec_at_open_t1,
        sl_distance_open_t1=sig_with_m20.sl_distance_price_at_open_t1,
        volatility_open_t1=sig_with_m20.volatility_at_open_t1,
    )
    assert not np.allclose(res_a.position_lots_series, res_b.position_lots_series)


def test_continuous_drawdown_deleveraging_and_hwm_recovery() -> None:
    """Fix #2: Linear lot reduction from 1.00x (<=3% DD) to 0.25x (20% DD) and full 1.00x recovery at HWM."""
    cfg = RiskConfig()
    # At HWM (0% DD) and at 3.0% DD -> 1.00x
    assert RiskEngine.compute_drawdown_deleverage_multiplier(10_000.0, 10_000.0, cfg) == pytest.approx(1.0)
    assert RiskEngine.compute_drawdown_deleverage_multiplier(9_700.0, 10_000.0, cfg) == pytest.approx(1.0)

    # Midpoint of [3%, 20%] is 11.5% DD -> midpoint of [1.0, 0.25] = 0.625x
    assert RiskEngine.compute_drawdown_deleverage_multiplier(8_850.0, 10_000.0, cfg) == pytest.approx(0.625)

    # At 20% DD and 23% DD -> 0.25x floor
    assert RiskEngine.compute_drawdown_deleverage_multiplier(8_000.0, 10_000.0, cfg) == pytest.approx(0.25)
    assert RiskEngine.compute_drawdown_deleverage_multiplier(7_700.0, 10_000.0, cfg) == pytest.approx(0.25)

    # At >= 25% DD -> 0.00x circuit breaker halt
    assert RiskEngine.compute_drawdown_deleverage_multiplier(7_500.0, 10_000.0, cfg) == 0.0

    # Recovery to new High-Water Mark ($10,500 >= $10,000) -> 1.00x restored immediately
    assert RiskEngine.compute_drawdown_deleverage_multiplier(10_500.0, 10_000.0, cfg) == pytest.approx(1.0)


def test_low_sample_bayesian_shrinkage_rampup_and_gold_exposure_cap() -> None:
    """Fix #3 & #4: Verify 0.50x Bayesian haircut, 50-trade ramp-up, and 1.5% Cross-Model XAUUSDr exposure cap."""
    alloc = PortfolioAllocator(PortfolioChoice.PORTFOLIO_B, risk_multiplier=1.0, max_instrument_sl_risk_pct=0.015)

    # Before 50 trades: SA_04 (25.8%) gets 0.50 haircut * 0.50 ramp = 0.25 * 25.8% = 6.45%
    w_ramp = alloc.compute_effective_weights({"SA_04": 12, "SA_05": 5})
    assert w_ramp["SA_04"] == pytest.approx(0.258 * 0.50 * 0.50, abs=1e-6)
    assert w_ramp["SA_05"] == pytest.approx(0.041 * 0.50 * 0.50, abs=1e-6)
    assert w_ramp["SA_02"] == pytest.approx(0.341, abs=1e-6)  # FULL_SAMPLE untouched

    # After 50 live trades: SA_04 gets full 0.50x Bayesian shrunk weight = 12.9%
    w_steady = alloc.compute_effective_weights({"SA_04": 55, "SA_05": 60})
    assert w_steady["SA_04"] == pytest.approx(0.258 * 0.50, abs=1e-6)
    assert w_steady["SA_05"] == pytest.approx(0.041 * 0.50, abs=1e-6)

    # Cross-Model XAUUSDr Net Exposure Cap: $20,000 account -> 1.5% cap = $300 max total Gold directional SL risk
    gw = MT5Gateway(mt5_module=_MockMT5Module())
    gold_spec = gw.get_spec("XAUUSDr")

    # Suppose SA_01 and SA_02 already hold $270 combined Long SL risk on XAUUSDr (leaving only $30 budget)
    existing_open = [
        {"sa_id": "SA_01", "mt5_symbol": "XAUUSDr", "direction": 1, "sl_risk_usd": 140.0},
        {"sa_id": "SA_02", "mt5_symbol": "XAUUSDr", "direction": 1, "sl_risk_usd": 130.0},
    ]
    dec = alloc.size_order(
        sa_id="SA_03",
        direction=1,
        conviction=1.0,
        sub_equity_usd=6_000.0,
        sub_hwm_usd=6_000.0,
        total_account_equity_usd=20_000.0,
        live_trade_count=20,
        reference_price=2650.0,
        har_rv_volatility_price=3.0,  # Without cap, would size ~0.10 lot ($100 SL risk at $10 SL)
        sl_distance_price=10.0,  # $1,000 per 1.0 lot => $30 remaining budget allows max 0.03 lot!
        broker_spec=gold_spec,
        open_positions=existing_open,
    )
    assert dec.capped_by_instrument_exposure is True
    assert dec.approved_lots == pytest.approx(0.03)
    assert (270.0 + dec.sl_risk_usd) <= 300.0 + 1e-6
    assert dec.instrument_exposure_pct_after <= 1.50 + 1e-6


def test_strict_demo_lock_blocks_real_account_immediately(tmp_path: Path) -> None:
    """Section 3.1: Verify REAL and CONTEST accounts raise SecurityViolationError and send 0 orders."""
    real_mt5 = _MockMT5Module(trade_mode=_MockMT5Module.ACCOUNT_TRADE_MODE_REAL)
    gw = MT5Gateway(mt5_module=real_mt5)

    with pytest.raises(SecurityViolationError, match="NOT DEMO"):
        gw.connect()

    ledger = SubAccountLedger(db_path=tmp_path / "sec_ledger.db")
    tca = ExecutionTCAEngine(gw, ledger, tca_csv_path=tmp_path / "tca.csv")
    with pytest.raises(SecurityViolationError):
        tca.execute_market_order(
            sa_id="SA_01",
            magic=1003,
            spec=gw.get_spec("XAUUSDr"),
            direction=1,
            lots=0.05,
            sl_distance_price=10.0,
            tp_distance_price=20.0,
            sl_risk_usd=50.0,
            exec_mode=ExecutionMode.LIVE_DEMO,
            quote_override={"bid": 2650.00, "ask": 2650.09, "spread_pts": 90.0},
        )
    assert len(real_mt5.orders_sent) == 0


def test_idempotency_shadow_execution_reconciliation_and_drift(tmp_path: Path) -> None:
    """Verify idempotency lock, Shadow Mode lifecycle + TCA log, Broker Reconciliation & Drift Quarantine."""
    demo_mt5 = _MockMT5Module(trade_mode=_MockMT5Module.ACCOUNT_TRADE_MODE_DEMO)
    gw = MT5Gateway(mt5_module=demo_mt5)
    gw.connect()

    ledger = SubAccountLedger(db_path=tmp_path / "live_test.db", initial_total_capital=10_000.0)
    tca = ExecutionTCAEngine(gw, ledger, tca_csv_path=tmp_path / "tca_log.csv")

    # 1. Idempotency: first claim succeeds, duplicate claim on same (magic, bar_close_utc) MUST fail!
    bar_ts = "2026-12-09T12:00:00Z"
    key = ledger.claim_idempotency_or_raise(1003, bar_ts, signal_dir=1)
    assert key == "1003_2026-12-09T12:00:00Z"
    with pytest.raises(DuplicateBarExecutionError, match="IDEMPOTENCY BLOCK"):
        ledger.claim_idempotency_or_raise(1003, bar_ts, signal_dir=1)

    # 2. Pre-trade Spread Spike Guard blocks abnormal spread (> 2.5 * 90 = 225 pts on XAUUSDr)
    gold_spec = gw.get_spec("XAUUSDr")
    blocked_rep = tca.execute_market_order(
        sa_id="SA_01",
        magic=1003,
        spec=gold_spec,
        direction=1,
        lots=0.05,
        sl_distance_price=10.0,
        tp_distance_price=15.0,
        sl_risk_usd=50.0,
        exec_mode=ExecutionMode.SHADOW,
        quote_override={"bid": 2650.00, "ask": 2650.30, "spread_pts": 300.0},
    )
    assert blocked_rep.executed is False
    assert "SPREAD_SPIKE_GUARD" in (blocked_rep.rejection_or_error or "")

    # 3. Shadow Mode execution: opens virtual trade without calling mt5.order_send, then closes on TP quote
    fill_rep = tca.execute_market_order(
        sa_id="SA_01",
        magic=1003,
        spec=gold_spec,
        direction=1,
        lots=0.10,
        sl_distance_price=10.0,
        tp_distance_price=15.0,
        sl_risk_usd=100.0,
        exec_mode=ExecutionMode.SHADOW,
        quote_override={"bid": 2650.00, "ask": 2650.09, "spread_pts": 90.0},
    )
    assert fill_rep.executed is True
    assert len(demo_mt5.orders_sent) == 0  # ZERO broker orders sent in SHADOW mode!
    assert len(ledger.get_open_positions(exec_mode="SHADOW")) == 1

    # Rally Bid above TP (2650.09 + 15.0 = 2665.09) -> virtual TP closes position and updates SA_01 equity!
    closed_tks = tca.evaluate_shadow_positions_on_quote("XAUUSDr", bid=2666.00, ask=2666.09)
    assert fill_rep.ticket in closed_tks
    sa01 = ledger.get_sub_account("SA_01")
    assert sa01["total_trades"] == 1 and sa01["realized_pnl"] > 150.0

    # 4. Broker Reconciliation: imports orphan broker DEMO position and settles it when closed
    rec1 = ledger.reconcile_with_broker(
        [{"ticket": 777001, "magic": 1008, "symbol": "XAUUSDr", "type": 0, "volume": 0.05, "price_open": 2640.0, "sl": 2630.0, "tp": 2660.0}]
    )
    assert rec1["imported_positions"] == 1
    rec2 = ledger.reconcile_with_broker([], closed_deal_pnl_by_ticket={777001: (2655.0, 75.0)})
    assert rec2["settled_positions"] == 1
    assert ledger.get_sub_account("SA_02")["realized_pnl"] == pytest.approx(75.0)

    # 5. Online Drift Monitor escalates HEALTHY -> DRIFT_WARNING -> AUTO_QUARANTINE on anomalous loss streak
    dm = OnlineDriftMonitor()
    assert dm.evaluate("SA_01").status == HealthStatus.HEALTHY
    for _ in range(5):
        d_warn = dm.record_trade_return_pct("SA_01", -1.2)
    assert d_warn.status in (HealthStatus.DRIFT_WARNING, HealthStatus.AUTO_QUARANTINE)
    for _ in range(4):
        d_quar = dm.record_trade_return_pct("SA_01", -1.5)
    assert d_quar.status == HealthStatus.AUTO_QUARANTINE


def test_mt5_25k_balance_sync_zero_fake_dd_and_cuda_gpu_scanner(tmp_path: Path) -> None:
    """Verify $25,000 MT5 balance syncs cent-exact (no $9,999.99 / 100% fake DD) and CUDA GPU MC scanner runs."""
    import pandas as pd
    from live.gpu_risk_scanner import GPURegimeAndMonteCarloScanner

    ledger = SubAccountLedger(db_path=tmp_path / "sync_25k.db", initial_total_capital=10_000.0)
    alloc_a = PortfolioAllocator(PortfolioChoice.PORTFOLIO_A)
    ledger.rebalance_allocations(25_000.0, alloc_a.compute_effective_weights())

    sas = ledger.get_sub_accounts()
    total_alloc = round(sum(float(s["allocated_capital"]) for s in sas), 2)
    assert total_alloc == pytest.approx(25_000.00, abs=1e-6)

    by_id = {str(s["sa_id"]): s for s in sas}
    assert by_id["SA_01"]["virtual_equity"] == pytest.approx(8_333.33, abs=0.02)
    assert by_id["SA_02"]["virtual_equity"] == pytest.approx(8_333.33, abs=0.02)
    assert by_id["SA_03"]["virtual_equity"] == pytest.approx(8_333.34, abs=0.02)
    # Inactive sleeves in Portfolio A MUST show 0.00% drawdown, never 100.00%!
    assert by_id["SA_04"]["virtual_equity"] == 0.0 and by_id["SA_04"]["drawdown_pct"] == 0.0
    assert by_id["SA_05"]["virtual_equity"] == 0.0 and by_id["SA_05"]["drawdown_pct"] == 0.0

    # GPU Monte-Carlo VaR/CVaR & Mahalanobis Regime Scanner
    rng = np.random.default_rng(7)
    bars_map = {
        sym: pd.DataFrame({"close": 2500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=200)))})
        for sym in ("XAUUSDr", "US500r", "USTECr")
    }
    scanner = GPURegimeAndMonteCarloScanner(mc_paths=8192, horizon_steps=24)
    snap = scanner.scan_live_market(bars_map, {"XAUUSDr": 1.0, "US500r": 0.0, "USTECr": 0.0}, 25_000.0)
    assert snap.cvar_99_pct >= snap.var_99_pct >= snap.var_95_pct > 0.0
    assert snap.cvar_99_usd > 0.0
    assert snap.market_regime_uz in ("TINCH", "NORMAL", "YUQORI VOLATILLIK", "EKSTREMAL STRESS")


def test_stage41_xauusdr_h4_min_lot_floor_and_simultaneous_gold_exposure() -> None:
    """Stage 4.1 FIX 1: XAUUSDr H4 raw_lot in (0.001, 0.01) lifts to 0.01 floor; 3 Gold sleeves fit inside $375 cap."""
    gw = MT5Gateway(mt5_module=_MockMT5Module())
    gold_spec = gw.get_spec("XAUUSDr")
    assert gold_spec.dollar_per_price_unit == pytest.approx(100.0)

    alloc = PortfolioAllocator(PortfolioChoice.PORTFOLIO_B, risk_multiplier=1.0)
    cal_sl_h4 = alloc.calibrate_live_sl_distance("XAUUSDr", "H4", raw_sl_distance_price=90.43, har_rv_volatility_price=22.854, reference_price=3777.77)
    assert 25.0 <= (0.01 * cal_sl_h4 * gold_spec.dollar_per_price_unit) <= 40.0

    # SA_01 ($4,225): raw_lot = 42.25 / (2 * 22.854 * 100) = 0.00924 < 0.01 -> lifted to 0.01 lot!
    dec_sa01 = alloc.size_order(
        sa_id="SA_01",
        direction=1,
        conviction=1.0,
        sub_equity_usd=4_225.0,
        sub_hwm_usd=4_225.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=5,
        reference_price=3777.77,
        har_rv_volatility_price=22.854,
        sl_distance_price=cal_sl_h4,
        broker_spec=gold_spec,
        open_positions=[],
    )
    assert 0.001 < dec_sa01.raw_unclamped_lots < 0.01
    assert dec_sa01.lifted_by_min_lot_floor is True
    assert dec_sa01.approved_lots == pytest.approx(0.01)
    assert 25.0 <= dec_sa01.sl_risk_usd <= 40.0

    # When capital < $200, minimum floor MUST NOT force 0.01 lot
    dec_tiny = alloc.size_order(
        sa_id="SA_01",
        direction=1,
        conviction=1.0,
        sub_equity_usd=150.0,
        sub_hwm_usd=150.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=5,
        reference_price=3777.77,
        har_rv_volatility_price=22.854,
        sl_distance_price=cal_sl_h4,
        broker_spec=gold_spec,
        open_positions=[],
    )
    assert dec_tiny.approved_lots == 0.0

    # Verify SA_01 (0.01) + SA_02 (0.01) + SA_03 (0.02) can all open simultaneously within $375 (1.5% of $25k) cap
    cal_sl_h1 = alloc.calibrate_live_sl_distance("XAUUSDr", "H1", raw_sl_distance_price=42.81, har_rv_volatility_price=11.206, reference_price=3777.77)
    open_two = [
        {"sa_id": "SA_01", "mt5_symbol": "XAUUSDr", "direction": 1, "sl_risk_usd": dec_sa01.sl_risk_usd},
        {"sa_id": "SA_02", "mt5_symbol": "XAUUSDr", "direction": 1, "sl_risk_usd": dec_sa01.sl_risk_usd},
    ]
    dec_sa03 = alloc.size_order(
        sa_id="SA_03",
        direction=1,
        conviction=1.0,
        sub_equity_usd=4_800.0,
        sub_hwm_usd=4_800.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=5,
        reference_price=3777.77,
        har_rv_volatility_price=11.206,
        sl_distance_price=cal_sl_h1,
        broker_spec=gold_spec,
        open_positions=open_two,
    )
    assert dec_sa03.approved_lots == pytest.approx(0.02)
    assert dec_sa03.capped_by_instrument_exposure is False
    assert (2 * dec_sa01.sl_risk_usd + dec_sa03.sl_risk_usd) <= 375.0


def test_stage41_us500r_dollar_per_unit_and_2pct_hard_sl_risk_cap() -> None:
    """Stage 4.1 FIX 2: US500r 1.43 raw lots on $1,612.50 is trimmed so SL Risk <= 2.0% ($32.25)."""
    gw = MT5Gateway(mt5_module=_MockMT5Module())
    spx_spec = gw.get_spec("US500r")
    assert spx_spec.dollar_per_price_unit == pytest.approx(1.0)  # 0.01 tick_val / 0.01 tick_size = $1.00/pt

    alloc = PortfolioAllocator(PortfolioChoice.PORTFOLIO_B, risk_multiplier=1.0)
    dec_sa04 = alloc.size_order(
        sa_id="SA_04",
        direction=1,
        conviction=1.0,
        sub_equity_usd=1_612.50,
        sub_hwm_usd=1_612.50,
        total_account_equity_usd=25_000.0,
        live_trade_count=10,
        reference_price=7227.15,
        har_rv_volatility_price=5.608,  # Unclamped vol sizing gives ~1.437 lots ($39.68 SL risk > $32.25)
        sl_distance_price=27.607,
        broker_spec=spx_spec,
        open_positions=[],
    )
    assert dec_sa04.raw_unclamped_lots > 1.40
    assert dec_sa04.capped_by_per_trade_sl_risk is True
    assert dec_sa04.approved_lots == pytest.approx(1.16)
    assert dec_sa04.sl_risk_usd <= 1_612.50 * 0.02 + 1e-6  # <= $32.25


def test_stage41_ustecr_live_tick_spread_and_stale_quote_block(tmp_path: Path) -> None:
    """Stage 4.1 FIX 3: Live `(ask - bid) / point` spread and 60s STALE_QUOTE detection + execution block."""

    @dataclass
    class _TimedTick:
        bid: float
        ask: float
        time: int
        time_msc: int = 1796816000000

    class _QuoteTestMT5(_MockMT5Module):
        def __init__(self, tick_obj: _TimedTick) -> None:
            super().__init__(trade_mode=0)
            self._tick_obj = tick_obj
            self.selected_symbols: list[str] = []

        def symbol_select(self, symbol: str, enable: bool) -> bool:
            if enable:
                self.selected_symbols.append(symbol)
            return True

        def symbol_info_tick(self, symbol: str):
            return self._tick_obj

    # 1. Fresh live tick on USTECr (bid=26468.45, ask=26468.51, point=0.01 -> 6.0 pts spread, age=2s)
    fresh_mt5 = _QuoteTestMT5(_TimedTick(bid=26468.45, ask=26468.51, time=1_000_000))
    gw_fresh = MT5Gateway(mt5_module=fresh_mt5, stale_quote_max_age_sec=60.0)
    q_ok = gw_fresh.get_live_quote("USTECr", now_unix=1_000_002.0)
    assert "USTECr" in fresh_mt5.selected_symbols
    assert q_ok["is_stale"] is False
    assert q_ok["spread_pts"] == pytest.approx(6.0)
    assert q_ok["spread_status"] == "6.0"

    # 2. Expired tick (> 60s old) -> STALE_QUOTE (never lies with 0.0 spread) and blocks order execution!
    stale_mt5 = _QuoteTestMT5(_TimedTick(bid=26468.45, ask=26468.45, time=1_000_000))
    gw_stale = MT5Gateway(mt5_module=stale_mt5, stale_quote_max_age_sec=60.0)
    q_stale = gw_stale.get_live_quote("USTECr", now_unix=1_000_075.0)
    assert q_stale["is_stale"] is True
    assert q_stale["spread_status"] == "STALE_QUOTE"
    assert q_stale["spread_pts"] == -1.0

    ledger = SubAccountLedger(db_path=tmp_path / "stale_test.db")
    tca = ExecutionTCAEngine(gw_stale, ledger, tca_csv_path=tmp_path / "stale_tca.csv")
    rep = tca.execute_market_order(
        sa_id="SA_05",
        magic=1007,
        spec=gw_stale.get_spec("USTECr"),
        direction=1,
        lots=0.05,
        sl_distance_price=80.0,
        tp_distance_price=120.0,
        sl_risk_usd=4.0,
        exec_mode=ExecutionMode.SHADOW,
        quote_override=q_stale,
    )
    assert rep.executed is False
    assert rep.rejection_or_error == "STALE_QUOTE"

    # 3. Zero Bid/Ask also flags STALE_QUOTE
    zero_mt5 = _QuoteTestMT5(_TimedTick(bid=0.0, ask=0.0, time=1_000_000))
    q_zero = MT5Gateway(mt5_module=zero_mt5).get_live_quote("USTECr", now_unix=1_000_001.0)
    assert q_zero["is_stale"] is True and q_zero["spread_status"] == "STALE_QUOTE"


def test_stage41_custom_model_toggle_100pct_normalization_and_10k_capital_mode(tmp_path: Path) -> None:
    """Section 3.1 & 3.2: Custom ON/OFF normalizes active models to 100%, and FIXED_10K simulates $10,000 1:1."""
    from live.portfolio_allocator import CapitalMode

    alloc = PortfolioAllocator(PortfolioChoice.PORTFOLIO_B, capital_mode=CapitalMode.FIXED_10K)
    # Even when MT5 account has $25,000, FIXED_10K resolves to exact $10,000.00
    cap_base = alloc.resolve_capital_base_usd(25_000.0)
    assert cap_base == pytest.approx(10_000.0)

    # Toggle OFF SA_03 and SA_05 -> remaining SA_01, SA_02, SA_04 normalize strictly to 100.0%!
    alloc.set_enabled_sub_accounts(
        {"SA_01": True, "SA_02": True, "SA_03": False, "SA_04": True, "SA_05": False},
        switch_to_custom=True,
    )
    assert alloc.portfolio_choice == PortfolioChoice.CUSTOM
    w_norm = alloc.compute_effective_weights()
    assert w_norm["SA_03"] == 0.0 and w_norm["SA_05"] == 0.0
    assert sum(w_norm.values()) == pytest.approx(1.0, abs=1e-5)

    ledger = SubAccountLedger(db_path=tmp_path / "custom_10k.db", initial_total_capital=25_000.0)
    ledger.rebalance_allocations(cap_base, w_norm)
    sas = {str(s["sa_id"]): s for s in ledger.get_sub_accounts()}
    assert round(sum(float(s["allocated_capital"]) for s in sas.values()), 2) == pytest.approx(10_000.00)
    assert sas["SA_03"]["allocated_capital"] == 0.0 and sas["SA_03"]["is_enabled"] == 0
    assert sas["SA_05"]["allocated_capital"] == 0.0 and sas["SA_05"]["is_enabled"] == 0
    assert sas["SA_02"]["allocated_capital"] > sas["SA_04"]["allocated_capital"] > sas["SA_01"]["allocated_capital"] > 0.0
