"""Stage 4.1 Read-Only Live MT5 Dry-Run Diagnostic (`scripts/diagnose_stage41_live_dryrun.py`).

Connects to open Exness Raw Spread DEMO MT5 terminal (strict DEMO lock, zero orders sent),
evaluates closed candles + MODEL_20 HAR-RV volatility + live tick spreads across SA_01..SA_05,
and prints exact HAR-RV Lot, SL Risk ($), and Live Spread (pt) for both $25,000 (MT5_FULL) and $10,000 (FIXED_10K).
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from live.engine_daemon import AutonomousEngineDaemon
from live.portfolio_allocator import CapitalMode, PortfolioAllocator, PortfolioChoice
from live.sub_account_ledger import CANONICAL_SUB_ACCOUNTS


def run_dryrun() -> None:
    daemon = AutonomousEngineDaemon(portfolio_choice=PortfolioChoice.PORTFOLIO_B)
    daemon.fit_models_from_canonical_is()
    hb = daemon.gateway.connect()
    try:
        print(f"MT5 DEMO CONNECTED: server={hb.server} | balance=${hb.balance_usd:,.2f} | ping={hb.ping_ms:.1f}ms")
        for cap_mode in (CapitalMode.MT5_FULL, CapitalMode.FIXED_10K):
            alloc = PortfolioAllocator(
                portfolio_choice=PortfolioChoice.PORTFOLIO_B,
                capital_mode=cap_mode,
                risk_multiplier=1.00,
            )
            tot_cap = alloc.resolve_capital_base_usd(hb.balance_usd)
            weights = alloc.compute_effective_weights()
            print(f"\n=== STAGE 4.1 DRY-RUN: PORTFOLIO_B | CAPITAL_MODE={cap_mode.value} (${tot_cap:,.2f}) ===")
            print(
                f"{'SA_ID':<6} | {'Model':<19} | {'Symbol(TF)':<13} | {'SubCap($)':>10} | "
                f"{'RawLot':>7} | {'HAR_Lot':>7} | {'SL_Dist':>8} | {'SL_Risk($)':>10} | {'SL_%':>6} | {'Spread(pt)':>11} | {'Flags'}"
            )
            print("-" * 124)
            gold_open_sim = []
            for sp in CANONICAL_SUB_ACCOUNTS:
                bars = daemon.gateway.fetch_closed_bars(sp.mt5_symbol, sp.timeframe, count=300)
                q = daemon.gateway.get_live_quote(sp.mt5_symbol)
                _, sl_arr, _ = daemon._alpha_models[sp.sa_id].compute_signal_close(bars)
                vol_arr = daemon._har_rv_models[sp.sa_id].forecast_volatility_close(bars)
                har_px = float(max(vol_arr[-1], 0.0))
                ref_px = float(q["mid"]) if not q["is_stale"] else float(bars["close"].iloc[-1])
                raw_sl = float(sl_arr[-1]) if (sl_arr is not None and float(sl_arr[-1]) > 0) else (1.50 * har_px)
                cal_sl = alloc.calibrate_live_sl_distance(sp.mt5_symbol, sp.timeframe, raw_sl, har_px, ref_px)
                sub_cap = round(tot_cap * weights[sp.sa_id], 2)
                spec = daemon.gateway.get_spec(sp.mt5_symbol)

                dec = alloc.size_order(
                    sa_id=sp.sa_id,
                    direction=1,
                    conviction=1.0,
                    sub_equity_usd=sub_cap,
                    sub_hwm_usd=sub_cap,
                    total_account_equity_usd=tot_cap,
                    live_trade_count=0,
                    reference_price=ref_px,
                    har_rv_volatility_price=har_px,
                    sl_distance_price=cal_sl,
                    broker_spec=spec,
                    open_positions=gold_open_sim if sp.mt5_symbol == "XAUUSDr" else [],
                )
                if sp.mt5_symbol == "XAUUSDr" and dec.approved_lots > 0:
                    gold_open_sim.append(
                        {"sa_id": sp.sa_id, "mt5_symbol": "XAUUSDr", "direction": 1, "sl_risk_usd": dec.sl_risk_usd}
                    )
                sl_pct = (100.0 * dec.sl_risk_usd / sub_cap) if sub_cap > 0 else 0.0
                flags = []
                if dec.lifted_by_min_lot_floor:
                    flags.append("MIN_FLOOR_0.01+")
                if dec.capped_by_per_trade_sl_risk:
                    flags.append("2%_SL_CAP")
                if dec.capped_by_instrument_exposure:
                    flags.append("GOLD_EXP_CAP")
                if dec.rejection_reason:
                    flags.append(dec.rejection_reason)
                flag_str = ",".join(flags) if flags else "OK"
                print(
                    f"{sp.sa_id:<6} | {sp.label:<19} | {f'{sp.mt5_symbol}({sp.timeframe})':<13} | "
                    f"${sub_cap:>9,.2f} | {dec.raw_unclamped_lots:>7.4f} | {dec.approved_lots:>7.2f} | "
                    f"{cal_sl:>8.2f} | ${dec.sl_risk_usd:>9.2f} | {sl_pct:>5.2f}% | {str(q['spread_status']):>11} | {flag_str}"
                )
            tot_gold_sl = sum(p["sl_risk_usd"] for p in gold_open_sim)
            gold_cap = tot_cap * alloc.max_instrument_sl_risk_pct
            print(f"Simultaneous 3-Model XAUUSDr Net SL Risk: ${tot_gold_sl:.2f} / ${gold_cap:.2f} limit ({100.0*tot_gold_sl/gold_cap:.1f}%)")
    finally:
        daemon.gateway.disconnect()


if __name__ == "__main__":
    run_dryrun()
