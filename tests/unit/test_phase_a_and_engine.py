"""Unit Tests for Phase A Pre-Flight Audit & Phase B Unified Backtesting Engine."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from cli.run_single_model import main as cli_main, resolve_model, run_validated_backtest_pipeline
from engine.cost_engine import CostEngine, CostMode, InstrumentCostSpec
from engine.data_loader import PROJECT_ROOT, load_canonical_dataset, load_preflight_gate
from engine.execution_engine import ExecutionEngine, resolve_intrabar_with_ticks_numba
from engine.experiment_registry import ExperimentRegistry
from engine.hardware import MAX_VRAM_BYTES, can_allocate_on_gpu, detect_hardware_status
from engine.metrics_engine import CANONICAL_23_METRIC_NAMES, MetricsEngine
from engine.portfolio_engine import PortfolioEngine
from engine.preflight_audit import compute_round_turn_commission
from engine.risk_engine import RiskConfig, RiskEngine
from engine.signal_engine import DirectAlphaModel, shift_close_to_next_open


class _SyntheticUnitProbe(DirectAlphaModel):
    """Minimal synthetic probe for engine accounting verification (NOT any of MODEL_01..MODEL_20)."""

    model_id = "UNIT_ACCOUNTING_PROBE"

    def compute_signal_close(self, bars: pd.DataFrame):
        n = len(bars)
        sig = np.zeros(n, dtype=np.float64)
        # Deterministic alternating pulses every 20 bars
        for idx in range(5, n - 5, 20):
            sig[idx : min(idx + 8, n - 2)] = 1.0 if (idx // 20) % 2 == 0 else -1.0
        return sig, None, None


def test_phase_a_cost_schedule_and_all_6_instruments_backtest_ready() -> None:
    gate = load_preflight_gate()
    assert gate["all_instruments_backtest_ready"] is True
    assert gate["bar_only_cutoff_utc"] == "2026-01-13T00:00:00+00:00"

    cost_csv = PROJECT_ROOT / "data" / "metadata" / "cost_schedule.csv"
    rows = {r["mt5_symbol"]: r for r in csv.DictReader(cost_csv.open(encoding="utf-8"))}
    assert set(rows.keys()) == {"XAUUSDr", "US500r", "USTECr", "USOILr", "EURUSDr", "GBPUSDr"}

    for sym in ("XAUUSDr", "EURUSDr", "GBPUSDr"):
        assert float(rows[sym]["commission_per_lot_per_side"]) == pytest.approx(3.50)
        assert float(rows[sym]["commission_per_lot_round_turn"]) == pytest.approx(7.00)
        assert rows[sym]["commission_verification_status"] == "VERIFIED_EXNESS_RAW"
        assert rows[sym]["backtest_readiness"] == "BACKTEST_READY"

    for sym in ("US500r", "USTECr", "USOILr"):
        assert float(rows[sym]["commission_per_lot_per_side"]) == pytest.approx(0.00)
        assert float(rows[sym]["commission_per_lot_round_turn"]) == pytest.approx(0.00)
        assert rows[sym]["commission_verification_status"] == "VERIFIED_EXNESS_RAW"
        assert rows[sym]["backtest_readiness"] == "BACKTEST_READY"

    # Check LOW_SAMPLE flags
    assert rows["US500r"]["sample_regime"] == "LOW_SAMPLE"
    assert rows["USTECr"]["sample_regime"] == "LOW_SAMPLE"
    assert rows["XAUUSDr"]["sample_regime"] == "FULL_SAMPLE"

    # Check XAUUSDr 90-point spread price-unit conversion ($0.090)
    assert float(rows["XAUUSDr"]["spread_median_price_units"]) == pytest.approx(0.090)
    assert float(rows["XAUUSDr"]["spread_median_usd_per_lot"]) == pytest.approx(9.00)
    assert compute_round_turn_commission(2.5, 3.50) == pytest.approx(17.50)


def test_data_loader_sha256_utc_bar_only_and_low_sample_split() -> None:
    ds_gold = load_canonical_dataset("XAUUSD", timeframe="D1", verify_hash=True)
    assert ds_gold.sample_regime == "FULL_SAMPLE"
    assert "flag_extreme_move" in ds_gold.bars.columns
    assert "is_bar_only" in ds_gold.bars.columns
    # Pre-2026 bars must be BAR_ONLY, 2026-01-13+ bars must NOT be BAR_ONLY
    pre = ds_gold.bars.loc[ds_gold.bars["time"] < pd.Timestamp("2026-01-13T00:00:00+00:00")]
    post = ds_gold.bars.loc[ds_gold.bars["time"] >= pd.Timestamp("2026-01-13T00:00:00+00:00")]
    assert len(pre) > 0 and pre["is_bar_only"].all()
    assert len(post) > 0 and (~post["is_bar_only"]).all()

    ds_nas = load_canonical_dataset("NAS100", timeframe="H4", verify_hash=True)
    assert ds_nas.sample_regime == "LOW_SAMPLE"
    sp = ds_nas.split
    assert 0 == sp.is_start < sp.is_end < sp.val_start < sp.val_end < sp.oos_start < sp.oos_end == len(ds_nas.bars)


@pytest.mark.parametrize("slip_ticks", [0, 1, 2])
def test_cost_conservation_no_double_spread_across_slippage_scenarios(slip_ticks: int) -> None:
    ds = load_canonical_dataset("XAUUSD", timeframe="H4", verify_hash=True)
    bars = ds.bars.iloc[-500:].reset_index(drop=True)

    probe = _SyntheticUnitProbe()
    raw_sig, _, _ = probe.compute_signal_close(bars)
    exec_sig = shift_close_to_next_open(raw_sig)

    cost_eng = CostEngine.from_loaded_dataset(
        ds, mode=CostMode.FINAL_COST_VERIFIED_MODE, slippage_ticks=slip_ticks
    )
    risk_eng = RiskEngine.from_loaded_dataset(ds)
    exec_eng = ExecutionEngine(cost_eng, risk_eng, initial_capital_usd=25_000.0)

    res = exec_eng.run(bars, exec_sig, risk_cfg=RiskConfig(fixed_lots=0.10))
    summary = PortfolioEngine.summarize_execution(res)

    assert len(res.trades) > 15
    # Exact PnL conservation: Net == Gross - Spread - Slippage - Commission - Swap (zero double-counting!)
    assert summary.accounting_identity_error_usd < 1e-8
    assert res.final_equity_usd == pytest.approx(25_000.0 + summary.net_profit_usd, abs=1e-7)

    # Verify exact $7.00 round-turn commission per 1.0 lot trade on XAUUSDr
    for tr in res.trades:
        assert tr.commission_cost_usd == pytest.approx(7.00 * tr.lots, abs=1e-9)
        expected_slip = 2.0 * slip_ticks * 0.001 * 100.0 * tr.lots  # 2 sides * ticks * 0.001 * $100/unit
        assert tr.slippage_cost_usd == pytest.approx(expected_slip, abs=1e-9)


def test_bar_only_conservative_sl_priority_and_2026_real_tick_resolution() -> None:
    spec = InstrumentCostSpec(
        canonical_instrument="XAUUSD",
        mt5_symbol="XAUUSDr",
        point=0.001,
        trade_tick_size=0.001,
        trade_tick_value_usd=0.10,
        contract_size=100.0,
        commission_per_lot_per_side_usd=3.50,
        commission_verification_status="VERIFIED_EXNESS_RAW",
        tick_spread_median_pts=0.0,
        tick_spread_avg_pts=0.0,
        spread_mismatch_flag="ALIGNED",
        swap_mode=1,
        swap_long=-467.9,
        swap_short=0.0,
        swap_rollover3days=3,
    )
    cost_eng = CostEngine(spec, mode=CostMode.RESEARCH_MODE, slippage_ticks=0)
    risk_eng = RiskEngine(100.0, 0.001, 0.10, 0.01, 200.0, 0.01)
    exec_eng = ExecutionEngine(cost_eng, risk_eng, initial_capital_usd=10_000.0)

    # Bar 0 emits +1 signal at Close(0) -> enters Long at Open(1) = 2000.0
    # Bar 1 spans Low=1985.0 (hits SL=1990) AND High=2015.0 (hits TP=2010)
    bars_bar_only = pd.DataFrame(
        {
            "time": pd.date_range("2024-06-10 10:00", periods=3, freq="1h", tz="UTC"),
            "open": [2000.0, 2000.0, 2000.0],
            "high": [2002.0, 2015.0, 2002.0],
            "low": [1998.0, 1985.0, 1998.0],
            "close": [2000.0, 2005.0, 2000.0],
            "spread": [0.0, 0.0, 0.0],
            "is_bar_only": [True, True, True],
        }
    )
    exec_sig = np.array([0.0, 1.0, 0.0])
    sl_dist = np.array([0.0, 10.0, 0.0])
    tp_dist = np.array([0.0, 10.0, 0.0])

    # 1. BAR_ONLY conservative rule: SL MUST trigger first even though TP was also inside [Low, High]!
    res_bo = exec_eng.run(
        bars_bar_only, exec_sig, sl_distance_open_t1=sl_dist, tp_distance_open_t1=tp_dist,
        risk_cfg=RiskConfig(fixed_lots=1.0),
    )
    assert len(res_bo.trades) == 1
    assert res_bo.trades[0].exit_reason == "STOP_LOSS"
    assert res_bo.trades[0].net_pnl_usd == pytest.approx(-1000.0)

    # 2. 2026-01-13+ Real Tick resolution: ticks rally to 2011.0 BEFORE dropping to 1988.0 -> TP wins!
    bars_2026 = bars_bar_only.copy()
    bars_2026["time"] = pd.date_range("2026-03-10 10:00", periods=3, freq="1h", tz="UTC")
    bars_2026["is_bar_only"] = False
    tick_bids = np.array([2000.0, 2006.0, 2010.5, 1988.0], dtype=np.float64)
    tick_asks = tick_bids + 0.09
    outcome, px = resolve_intrabar_with_ticks_numba(1, 1990.0, 2010.0, tick_bids, tick_asks, 0.0)
    assert outcome == 2 and px == pytest.approx(2010.5)

    res_tk = exec_eng.run(
        bars_2026,
        exec_sig,
        sl_distance_open_t1=sl_dist,
        tp_distance_open_t1=tp_dist,
        ticks_by_bar_idx={1: (tick_bids, tick_asks)},
        risk_cfg=RiskConfig(fixed_lots=1.0),
    )
    assert len(res_tk.trades) == 1
    assert res_tk.trades[0].exit_reason == "TAKE_PROFIT"


def test_intraday_zero_swap_vs_overnight_and_wednesday_triple_swap() -> None:
    ds = load_canonical_dataset("XAUUSD", timeframe="H1")
    cost_eng = CostEngine.from_loaded_dataset(ds, mode=CostMode.FINAL_COST_VERIFIED_MODE)

    # Intraday Monday 08:00 -> 17:00 UTC => 0 rollover nights => $0.00 swap
    t_in_intra = pd.Timestamp("2026-03-09 08:00:00+00:00")
    t_out_intra = pd.Timestamp("2026-03-09 17:00:00+00:00")
    assert cost_eng.compute_swap_usd(1, 1.0, t_in_intra, t_out_intra) == 0.0

    # Overnight Monday 15:00 -> Tuesday 10:00 UTC (1 rollover night; XAUUSDr swap_long = -467.9 pts = +$46.79 cost)
    t_out_tue = pd.Timestamp("2026-03-10 10:00:00+00:00")
    swap_1n = cost_eng.compute_swap_usd(1, 1.0, t_in_intra, t_out_tue)
    assert swap_1n == pytest.approx(46.79, rel=1e-4)

    # Wednesday triple-swap rollover (2026-03-11 is Wednesday -> 3x swap!)
    t_wed_in = pd.Timestamp("2026-03-11 15:00:00+00:00")
    t_thu_out = pd.Timestamp("2026-03-12 10:00:00+00:00")
    swap_3n = cost_eng.compute_swap_usd(1, 1.0, t_wed_in, t_thu_out)
    assert swap_3n == pytest.approx(3.0 * swap_1n, rel=1e-4)


def test_risk_engine_lot_stepping_and_23_metrics_and_registry(tmp_path: Path) -> None:
    risk = RiskEngine(100.0, 0.001, 0.10, volume_min=0.01, volume_max=200.0, volume_step=0.01)
    assert risk.round_to_broker_step(0.004) == 0.0
    assert risk.round_to_broker_step(0.129) == pytest.approx(0.12)
    assert risk.round_to_broker_step(500.0) == pytest.approx(200.0)

    # Circuit breaker halts trading when drawdown >= max_drawdown_halt_pct (25%)
    halted_lots = risk.compute_order_lots(
        equity_usd=7_400.0, peak_equity_usd=10_000.0, reference_price=2500.0, sl_distance_price=10.0
    )
    assert halted_lots == 0.0

    # Full validated pipeline run on synthetic probe -> check all 23 metrics & registry checkpoint
    ds = load_canonical_dataset("SPX500", timeframe="H4")
    reg = ExperimentRegistry(
        registry_jsonl=tmp_path / "exp.jsonl",
        markdown_log_path=tmp_path / "EXP_LOG.md",
    )
    metrics23, _, rec = run_validated_backtest_pipeline(
        alpha_model=_SyntheticUnitProbe(),
        dataset=ds,
        cost_mode=CostMode.FINAL_COST_VERIFIED_MODE,
        slippage_ticks=1,
        persist_checkpoint=True,
        registry=reg,
    )
    m_dict = metrics23.to_dict()
    assert tuple(m_dict.keys()) == CANONICAL_23_METRIC_NAMES
    assert len(m_dict) == 23
    assert rec is not None and reg.has_checkpoint(rec.experiment_id)


def test_hardware_vram_limit_and_cli_no_stage2_models_implemented() -> None:
    hw = detect_hardware_status()
    assert hw.vram_cap_bytes == MAX_VRAM_BYTES == int(3.0 * 1024**3)
    # Any allocation > 3.0 GB VRAM MUST return False (CPU fallback enforced)
    assert can_allocate_on_gpu(int(3.5 * 1024**3)) is False

    # CLI --check-infra succeeds
    rc = cli_main(["--instrument", "EURUSD", "--timeframe", "D1", "--check-infra"])
    assert rc == 0

    # Confirm all 20 models (MODEL_01..MODEL_20) now resolve cleanly
    for idx in range(1, 21):
        m_obj = resolve_model(f"MODEL_{idx:02d}", {})
        assert m_obj.model_id == f"MODEL_{idx:02d}"
