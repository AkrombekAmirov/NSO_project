"""MILESTONE_04 Verification Suite: Unified Order Flow Live/Shadow Integration (`tests/test_stage5_unified_orderflow_live.py`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.risk_engine import RiskConfig, RiskEngine
from live.artifact_loader import ArtifactLoader
from live.crypto_market_feed import CryptoMarketFeed
from live.drift_monitor import HealthStatus, OnlineDriftMonitor
from live.gpu_risk_scanner import GPURegimeAndMonteCarloScanner
from live.mt5_gateway import MT5Gateway, SecurityViolationError, SymbolBrokerSpec
from live.portfolio_allocator import PortfolioAllocator, PortfolioChoice
from live.sub_account_ledger import SubAccountLedger


def _btc_spec() -> SymbolBrokerSpec:
    return SymbolBrokerSpec(
        canonical_name="BTCUSDT",
        mt5_symbol="BTCUSDm",
        digits=2,
        point=0.01,
        trade_tick_size=0.01,
        trade_tick_value=0.01,
        contract_size=1.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        filling_mode=3,
        median_spread_pts=10.0,
    )


def test_fractional_kelly_respects_2pct_sl_and_cvar_throttle() -> None:
    """Verify Fractional Kelly p_t < p_min -> 0, hard 2% SL cap, CVaR >= 4.5% -> 0, and vol_floor_pct."""
    alloc = PortfolioAllocator(PortfolioChoice.PORTFOLIO_B, risk_multiplier=1.0)
    alloc.register_dynamic_sleeve("SA_06", weight_prior=0.25)
    spec = _btc_spec()

    # 1. p_t < p_min (for b=2.0, p_min = 1/3 + 0.03 = 0.3633) -> approved_lots == 0.0
    dec_low_p = alloc.size_order(
        sa_id="SA_06",
        direction=1,
        conviction=1.0,
        sub_equity_usd=5_000.0,
        sub_hwm_usd=5_000.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=10,
        reference_price=90_000.0,
        har_rv_volatility_price=450.0,
        sl_distance_price=900.0,
        broker_spec=spec,
        open_positions=[],
        meta_prob_pt=0.35,
        reward_to_risk_b=2.0,
        vol_floor_pct=0.0025,
    )
    assert dec_low_p.approved_lots == 0.0
    assert dec_low_p.rejection_reason == "META_PROB_BELOW_P_MIN"

    # 2. High p_t = 0.65 -> positive lots strictly obeying <= 2.0% sub-account SL cap ($100)
    dec_ok = alloc.size_order(
        sa_id="SA_06",
        direction=1,
        conviction=1.0,
        sub_equity_usd=5_000.0,
        sub_hwm_usd=5_000.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=10,
        reference_price=90_000.0,
        har_rv_volatility_price=450.0,
        sl_distance_price=900.0,
        broker_spec=spec,
        open_positions=[],
        meta_prob_pt=0.65,
        reward_to_risk_b=2.0,
        vol_floor_pct=0.0025,
    )
    assert dec_ok.approved_lots > 0.0
    assert dec_ok.sl_risk_usd <= 5_000.0 * 0.02 + 1e-6

    # 3. CVaR >= 4.5% -> cvar_throttle_mult == 0.0 -> approved_lots == 0.0
    thr = GPURegimeAndMonteCarloScanner.compute_cvar_throttle_mult(cvar_99_pct=4.6, turbulence_index=1.0)
    assert thr == 0.0
    dec_halt = alloc.size_order(
        sa_id="SA_06",
        direction=1,
        conviction=1.0,
        sub_equity_usd=5_000.0,
        sub_hwm_usd=5_000.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=10,
        reference_price=90_000.0,
        har_rv_volatility_price=450.0,
        sl_distance_price=900.0,
        broker_spec=spec,
        open_positions=[],
        cvar_throttle_mult=thr,
        meta_prob_pt=0.70,
    )
    assert dec_halt.approved_lots == 0.0
    assert dec_halt.rejection_reason == "CVAR_THROTTLE_HALT"

    # 4. RiskEngine vol_floor_pct prevents chop over-leveraging when HAR-RV sigma is tiny
    re = RiskEngine(contract_size=1.0, trade_tick_size=0.01, trade_tick_value_usd=0.01, volume_min=0.01, volume_step=0.01)
    lots_no_floor = re.compute_order_lots(10_000.0, 10_000.0, 90_000.0, volatility_price=10.0, cfg=RiskConfig(vol_floor_pct=0.0))
    lots_floored = re.compute_order_lots(10_000.0, 10_000.0, 90_000.0, volatility_price=10.0, cfg=RiskConfig(vol_floor_pct=0.0025))
    assert lots_floored < lots_no_floor


def test_psi_drift_auto_quarantines_sleeve_to_zero() -> None:
    """Shifted feature distribution with PSI >= 0.35 transitions health_status -> AUTO_QUARANTINE and forces 0 lots."""
    dm = OnlineDriftMonitor()
    rng = np.random.default_rng(123)
    is_vals = rng.normal(0.0, 1.0, size=1000)
    edges = np.quantile(is_vals, np.linspace(0.0, 1.0, 11)).tolist()
    edges[0] = -1e9
    edges[-1] = 1e9
    q_props = [0.10] * 10

    # Strongly shifted live distribution (+2.5 sigma shift -> PSI >> 0.35)
    live_shifted = rng.normal(2.5, 1.0, size=200)
    diag = dm.evaluate_feature_psi(
        sa_id="SA_06",
        live_values_by_feature={"ofi_ratio": live_shifted},
        is_bin_edges_by_feature={"ofi_ratio": edges},
        is_bin_props_by_feature={"ofi_ratio": q_props},
    )
    assert diag.psi_max >= 0.35
    assert diag.status == HealthStatus.AUTO_QUARANTINE

    alloc = PortfolioAllocator(PortfolioChoice.PORTFOLIO_B)
    alloc.register_dynamic_sleeve("SA_06", weight_prior=0.25)
    dec = alloc.size_order(
        sa_id="SA_06",
        direction=1,
        conviction=1.0,
        sub_equity_usd=5_000.0,
        sub_hwm_usd=5_000.0,
        total_account_equity_usd=25_000.0,
        live_trade_count=20,
        reference_price=90_000.0,
        har_rv_volatility_price=450.0,
        sl_distance_price=900.0,
        broker_spec=_btc_spec(),
        open_positions=[],
        health_status=diag.status.value,
    )
    assert dec.approved_lots == 0.0
    assert dec.rejection_reason == "MODEL_AUTO_QUARANTINED_BY_DRIFT_MONITOR"


def test_corrupt_leaderboard_sha256_blocked_without_crashing_daemon(tmp_path: Path) -> None:
    """Tampered weight file is rejected by ArtifactLoader with Uzbek alert while preserving last_good."""
    art_dir = tmp_path / "artifacts" / "SA_06_v1"
    art_dir.mkdir(parents=True, exist_ok=True)

    hmm_p = art_dir / "online_hmm.pt"
    meta_p = art_dir / "meta_model.txt"
    psi_p = art_dir / "psi_feature_bins.json"
    hmm_p.write_bytes(b"hmm_weights_v1")
    meta_p.write_bytes(b"meta_weights_v1")
    psi_p.write_text("{}", encoding="utf-8")

    def _h(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    lb_path = tmp_path / "leaderboard.json"
    lb_payload = {
        "schema_version": "2.0.0",
        "generated_at_utc": "2026-12-11T00:00:00Z",
        "promoted_sleeves": [
            {
                "sa_id": "SA_06",
                "magic": 2001,
                "status": "SHADOW_ELIGIBLE",
                "alpha_family": "ALPHA_01_ABSORPTION_REVERSAL",
                "timeframe": "15m",
                "symbol": "BTCUSDT",
                "artifacts": {
                    "hmm_weights_path": "artifacts/SA_06_v1/online_hmm.pt",
                    "hmm_weights_sha256": _h(hmm_p),
                    "meta_weights_path": "artifacts/SA_06_v1/meta_model.txt",
                    "meta_weights_sha256": _h(meta_p),
                    "psi_baseline_path": "artifacts/SA_06_v1/psi_feature_bins.json",
                    "psi_baseline_sha256": _h(psi_p),
                },
            }
        ],
    }
    lb_path.write_text(json.dumps(lb_payload, indent=2), encoding="utf-8")

    alerts: list[str] = []
    loader = ArtifactLoader(leaderboard_path=lb_path, on_alert=alerts.append)
    good = loader.poll_and_load()
    assert good is not None and len(good.promoted_sleeves) == 1
    assert len(alerts) == 0

    # Tamper a single byte in meta_model.txt
    meta_p.write_bytes(b"meta_weights_v2")
    after_tamper = loader.poll_and_load()
    assert after_tamper is good  # Safe fallback to last_good without crashing
    assert len(alerts) == 1
    assert "ARTIFAKT XAVFSIZLIK BLOKI" in alerts[0]


def test_mt5_demo_lock_still_blocks_real_account() -> None:
    """SecurityViolationError MUST still fire immediately on any non-DEMO MT5 account."""
    from types import SimpleNamespace

    class _RealAccountMockMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_REAL = 2

        def initialize(self) -> bool:
            return True

        def shutdown(self) -> None:
            return None

        def last_error(self):
            return (0, "OK")

        def account_info(self):
            return SimpleNamespace(trade_mode=self.ACCOUNT_TRADE_MODE_REAL, server="Exness-MT5Real14")

        def terminal_info(self):
            return SimpleNamespace(connected=True, trade_allowed=True)

    gw = MT5Gateway(mt5_module=_RealAccountMockMT5())
    with pytest.raises(SecurityViolationError, match="NOT DEMO"):
        gw.connect()


def test_crypto_feed_stale_guard_dynamic_ledger_and_4asset_gpu_scanner(tmp_path: Path) -> None:
    """Verify CryptoMarketFeed stale guard, SA_06 dynamic SQLite upsert, and 4-asset CUDA scanner."""
    feed = CryptoMarketFeed(stale_quote_max_age_sec=60.0)
    q_stale = feed.get_live_quote(bid=90000.0, ask=90005.0, quote_ts_unix=1_000_000.0, now_unix=1_000_070.0)
    assert q_stale["is_stale"] is True and q_stale["spread_status"] == "STALE_QUOTE"

    q_fresh = feed.get_live_quote(bid=90000.0, ask=90005.0, quote_ts_unix=1_000_000.0, now_unix=1_000_005.0)
    assert q_fresh["is_stale"] is False and q_fresh["spread_bps"] > 0.0

    ledger = SubAccountLedger(db_path=tmp_path / "dyn_sa.db")
    ledger.upsert_dynamic_sub_account(
        sa_id="SA_06",
        magic=2001,
        label="ALPHA_01_ABSORPTION_REVERSAL",
        alpha_model_id="ALPHA_01",
        canonical_instrument="BTCUSDT",
        mt5_symbol="BTCUSDm",
        timeframe="15m",
        weight_pct=25.0,
        allocated_capital=6_250.0,
    )
    sa06 = ledger.get_sub_account("SA_06")
    assert sa06["magic"] == 2001 and sa06["mt5_symbol"] == "BTCUSDm"

    rng = np.random.default_rng(99)
    bars_4 = {
        sym: pd.DataFrame({"close": 2000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=150)))})
        for sym in ("XAUUSDr", "US500r", "USTECr", "BTCUSDT")
    }
    scanner = GPURegimeAndMonteCarloScanner(mc_paths=4096, horizon_steps=24)
    snap = scanner.scan_live_market(
        bars_4, {"XAUUSDr": 0.4, "US500r": 0.2, "USTECr": 0.1, "BTCUSDT": 0.3}, total_equity_usd=25_000.0
    )
    assert 0.0 <= snap.cvar_throttle_mult <= 1.0
    assert snap.cvar_99_usd > 0.0
