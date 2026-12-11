"""Headless Autonomous Trading Engine Daemon with Watchdog & SQLite IPC (`python -m live.engine_daemon`)."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cli.run_single_model import resolve_model
from engine.data_loader import load_canonical_dataset
from engine.signal_engine import DirectAlphaModel, FilterOverlayModel, VolatilityRiskModel
from live.artifact_loader import ArtifactLoader
from live.crypto_market_feed import CryptoMarketFeed
from live.drift_monitor import OnlineDriftMonitor
from live.execution_tca_engine import ExecutionMode, ExecutionTCAEngine
from live.gpu_risk_scanner import GPURegimeAndMonteCarloScanner
from live.mt5_gateway import MT5Gateway, SecurityViolationError
from live.portfolio_allocator import CapitalMode, PortfolioAllocator, PortfolioChoice
from live.sub_account_ledger import CANONICAL_SUB_ACCOUNTS, SubAccountLedger, SubAccountSpec

TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


def seconds_until_next_candle_close(timeframe: str, now_utc: dt.datetime | None = None) -> int:
    ts = int((now_utc or dt.datetime.now(dt.timezone.utc)).timestamp())
    tf_sec = TIMEFRAME_SECONDS.get(timeframe, 3600)
    return int(tf_sec - (ts % tf_sec))


class AutonomousEngineDaemon:
    """Decoupled Headless Hedge-Fund Execution Daemon with background Watchdog thread."""

    def __init__(
        self,
        gateway: MT5Gateway | None = None,
        ledger: SubAccountLedger | None = None,
        portfolio_choice: PortfolioChoice = PortfolioChoice.PORTFOLIO_A,
        capital_mode: CapitalMode = CapitalMode.MT5_FULL,
        exec_mode: ExecutionMode = ExecutionMode.SHADOW,
        risk_multiplier: float = 1.00,
    ) -> None:
        self.gateway = gateway or MT5Gateway()
        self.ledger = ledger or SubAccountLedger()
        self.allocator = PortfolioAllocator(
            portfolio_choice=portfolio_choice,
            capital_mode=capital_mode,
            risk_multiplier=risk_multiplier,
        )
        self.tca_engine = ExecutionTCAEngine(self.gateway, self.ledger)
        self.drift_monitor = OnlineDriftMonitor()
        self.gpu_scanner = GPURegimeAndMonteCarloScanner(mc_paths=16_384, horizon_steps=24)
        self.artifact_loader = ArtifactLoader(on_alert=lambda msg: self.ledger.log_uzbek_event(msg, "CRITICAL"))
        self.crypto_feed = CryptoMarketFeed()
        self._last_artifact_poll_mono: float = 0.0
        self._orderflow_sleeves_telemetry: list[dict[str, Any]] = []

        self.exec_mode = exec_mode
        self.paused = False
        self.kill_switch_blocked = False
        self._stop_event = threading.Event()
        self._last_loop_heartbeat = time.monotonic()

        self._alpha_models: dict[str, DirectAlphaModel] = {}
        self._overlay_models: dict[str, FilterOverlayModel | None] = {}
        self._har_rv_models: dict[str, VolatilityRiskModel] = {}
        self._synced_mt5_balance: float = 0.0
        self._base_account_capital: float = 10_000.0
        self._day_start_equity: float = 10_000.0
        self._portfolio_hwm: float = 10_000.0
        self._current_utc_date: str = ""

    def fit_models_from_canonical_is(self) -> None:
        """Calibrate SA_01..SA_05 alpha, overlay, and MODEL_20 Yang-Zhang HAR-RV strictly on canonical In-Sample."""
        for sp in CANONICAL_SUB_ACCOUNTS:
            ds = load_canonical_dataset(sp.canonical_instrument, timeframe=sp.timeframe, verify_hash=False)
            is_bars = ds.bars.iloc[ds.split.is_start : ds.split.is_end].reset_index(drop=True)

            alpha = resolve_model(sp.alpha_model_id, {})
            assert isinstance(alpha, DirectAlphaModel)
            alpha.fit_in_sample(is_bars)
            self._alpha_models[sp.sa_id] = alpha

            if sp.overlay_model_id:
                ov = resolve_model(sp.overlay_model_id, {})
                assert isinstance(ov, FilterOverlayModel)
                ov.fit_in_sample(is_bars)
                self._overlay_models[sp.sa_id] = ov
            else:
                self._overlay_models[sp.sa_id] = None

            har = resolve_model("MODEL_20", {})
            assert isinstance(har, VolatilityRiskModel)
            har.fit_in_sample(is_bars)
            self._har_rv_models[sp.sa_id] = har

    def _rebalance_now(self) -> float:
        tot_cap = self.allocator.resolve_capital_base_usd(self._synced_mt5_balance)
        self._base_account_capital = tot_cap
        counts = {str(s["sa_id"]): int(s["total_trades"]) for s in self.ledger.get_sub_accounts()}
        self.ledger.rebalance_allocations(tot_cap, self.allocator.compute_effective_weights(counts))
        return tot_cap

    def _process_ipc_commands(self) -> None:
        for cmd in self.ledger.pop_pending_commands():
            c = cmd["command"]
            p = cmd["payload"]
            if c == "SET_PAUSED":
                self.paused = bool(p.get("paused", False))
                st_txt = "PAUZA" if self.paused else "FAOL"
                self.ledger.log_uzbek_event(f"Operator buyrug'i: Dvigatel holati -> {st_txt}.", "INFO")
            elif c == "SET_PORTFOLIO":
                choice = PortfolioChoice(str(p.get("portfolio", PortfolioChoice.PORTFOLIO_A.value)))
                if choice != PortfolioChoice.CUSTOM:
                    self.allocator.reset_preset_sub_accounts(choice)
                else:
                    self.allocator.portfolio_choice = PortfolioChoice.CUSTOM
                tot_cap = self._rebalance_now()
                self.ledger.log_uzbek_event(
                    f"Portfel o'zgartirildi: {choice.value} aktivlashtirildi (Kapital bazasi: ${tot_cap:,.2f}).",
                    "INFO",
                )
            elif c == "SET_CAPITAL_MODE":
                cm = CapitalMode(str(p.get("capital_mode", CapitalMode.MT5_FULL.value)))
                self.allocator.capital_mode = cm
                tot_cap = self._rebalance_now()
                self._day_start_equity = tot_cap
                self._portfolio_hwm = tot_cap
                self.ledger.reset_equity_history_if_untraded(tot_cap)
                lbl = "$10,000 Real Kapital Simulyatsiyasi" if cm == CapitalMode.FIXED_10K else f"MT5 To'liq Balans (${tot_cap:,.2f})"
                self.ledger.log_uzbek_event(f"Kapital bazasi yangilandi: {lbl}.", "INFO")
            elif c == "TOGGLE_SUB_ACCOUNT":
                sa_id = str(p.get("sa_id", ""))
                en_flag = bool(p.get("enabled", True))
                cur_map = self.allocator.get_enabled_sub_accounts()
                if sa_id in cur_map:
                    cur_map[sa_id] = en_flag
                    self.allocator.set_enabled_sub_accounts(cur_map, switch_to_custom=True)
                    tot_cap = self._rebalance_now()
                    st_lbl = "YOQILDI (ON)" if en_flag else "O'CHIRILDI (OFF -> 0%)"
                    self.ledger.log_uzbek_event(
                        f"[{sa_id}] Model holati: {st_lbl}. Qolgan faol modellar 100% ga normallashtirildi (${tot_cap:,.2f}).",
                        "INFO",
                        sa_id,
                    )
            elif c == "SYNC_MT5_CAPITAL":
                if self._synced_mt5_balance > 0:
                    tot_cap = self._rebalance_now()
                    self.ledger.log_uzbek_event(
                        f"Sub-accountlar kapital bazasiga qayta sinxronlandi: ${tot_cap:,.2f}.", "INFO"
                    )
            elif c == "SHUTDOWN_DAEMON":
                self.ledger.log_uzbek_event("Dvigatel yangilanish uchun qayta ishga tushirilmoqda...", "INFO")
                self._stop_event.set()
            elif c == "SET_EXEC_MODE":
                new_mode = ExecutionMode(str(p.get("exec_mode", ExecutionMode.SHADOW.value)))
                self.exec_mode = new_mode
                self.ledger.log_uzbek_event(f"Ijro rejimi yangilandi: {new_mode.value}.", "WARN")
            elif c == "SET_RISK_MULT":
                rm = float(p.get("risk_multiplier", 1.0))
                self.allocator.risk_multiplier = max(0.25, min(1.50, rm))
                self.ledger.log_uzbek_event(f"Risk ko'paytirgichi: {self.allocator.risk_multiplier:.2f}x etib belgilandi.", "INFO")
            elif c == "CLOSE_TICKET":
                tk = int(p.get("ticket", 0))
                if tk > 0 and self.tca_engine.close_position_by_ticket(tk, reason="OPERATOR_MANUAL"):
                    self.ledger.log_uzbek_event(f"Order #{tk} operator tomonidan yopildi.", "WARN")
            elif c == "EMERGENCY_KILL_SWITCH":
                self.kill_switch_blocked = True
                self.paused = True
                closed_n = self.tca_engine.emergency_close_all()
                self.ledger.log_uzbek_event(
                    f"FAVQULODDA KILL-SWITCH ISHGA TUSHDI! {closed_n} ta ochiq pozitsiya yopildi va dvigatel bloklandi.",
                    "CRITICAL",
                )
            elif c == "RESET_KILL_SWITCH":
                self.kill_switch_blocked = False
                self.paused = True
                self.ledger.log_uzbek_event("Kill-Switch qulfi yechildi (PAUZA rejimida).", "INFO")

    def evaluate_sub_account_once(
        self,
        sp: SubAccountSpec,
        closed_bars: pd.DataFrame,
        live_quote: dict[str, float],
        total_equity_usd: float,
        free_margin_usd: float,
        daily_pnl_pct: float,
        portfolio_dd_pct: float,
    ) -> None:
        """Evaluate closed candle Close(t) for one sub-account and execute at Open(t+1) if new bar closed."""
        if len(closed_bars) < 40:
            return

        bar_close_ts = pd.to_datetime(closed_bars["time"].iloc[-1], utc=True)
        bar_iso = bar_close_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

        alpha = self._alpha_models[sp.sa_id]
        ov = self._overlay_models[sp.sa_id]
        har = self._har_rv_models[sp.sa_id]

        raw_sig, sl_arr, tp_arr = alpha.compute_signal_close(closed_bars)
        sig_val = float(np.nan_to_num(raw_sig[-1], nan=0.0))
        if ov is not None:
            g_arr = ov.compute_gate_close(closed_bars)
            sig_val *= float(np.clip(np.nan_to_num(g_arr[-1], nan=0.0), 0.0, 1.0))

        vol_arr = har.forecast_volatility_close(closed_bars)
        har_vol_px = float(max(np.nan_to_num(vol_arr[-1], nan=0.0), 0.0))
        quote_is_stale = bool(live_quote.get("is_stale", False))
        ref_px = float(live_quote["mid"]) if (not quote_is_stale and float(live_quote.get("mid", 0.0)) > 0.0) else float(closed_bars["close"].iloc[-1])
        har_vol_pct = (100.0 * har_vol_px / ref_px) if ref_px > 0 else 0.0

        raw_sl_dist = float(sl_arr[-1]) if (sl_arr is not None and float(sl_arr[-1]) > 0) else (1.50 * har_vol_px)
        sl_dist = self.allocator.calibrate_live_sl_distance(
            mt5_symbol=sp.mt5_symbol,
            timeframe=sp.timeframe,
            raw_sl_distance_price=raw_sl_dist,
            har_rv_volatility_price=har_vol_px,
            reference_price=ref_px,
        )
        tp_dist = float(tp_arr[-1]) if (tp_arr is not None and float(tp_arr[-1]) > 0) else 0.0

        direction = 1 if sig_val > 1e-6 else (-1 if sig_val < -1e-6 else 0)
        conviction = min(abs(sig_val), 1.0) if direction != 0 else 1.0

        sa_row = self.ledger.get_sub_account(sp.sa_id)
        broker_spec = self.gateway.get_spec(sp.mt5_symbol)
        open_positions = self.ledger.get_open_positions(exec_mode=self.exec_mode.value)

        # Preview recommended lot & exact SL dollar risk for GUI Live Strategy Matrix even if flat
        preview_dec = self.allocator.size_order(
            sa_id=sp.sa_id,
            direction=direction if direction != 0 else 1,
            conviction=conviction,
            sub_equity_usd=float(sa_row["virtual_equity"]),
            sub_hwm_usd=float(sa_row["high_water_mark"]),
            total_account_equity_usd=total_equity_usd,
            live_trade_count=int(sa_row["total_trades"]),
            reference_price=ref_px,
            har_rv_volatility_price=har_vol_px,
            sl_distance_price=sl_dist,
            broker_spec=broker_spec,
            open_positions=open_positions,
            health_status=str(sa_row["health_status"]),
        )
        sp_status = str(live_quote.get("spread_status", "STALE_QUOTE" if quote_is_stale else f"{float(live_quote['spread_pts']):.1f}"))
        self.ledger.update_sub_account_telemetry(
            sp.sa_id,
            recommended_lot=preview_dec.approved_lots,
            recommended_sl_risk_usd=preview_dec.sl_risk_usd,
            spread_pts=float(live_quote["spread_pts"]),
            spread_status=sp_status,
        )

        if quote_is_stale:
            return

        # Idempotency check: process each closed candle AT MOST ONCE per magic number!
        if self.ledger.has_processed_bar(sp.magic, bar_iso):
            return
        if self.paused or self.kill_switch_blocked:
            return

        self.ledger.claim_idempotency_or_raise(sp.magic, bar_iso, direction, action_taken="BAR_CLOSE_EVAL")

        # Close existing opposite/flat positions for this SA before opening new trade
        sa_open = [p for p in open_positions if p["sa_id"] == sp.sa_id]
        for pos in sa_open:
            if int(pos["direction"]) != direction:
                self.tca_engine.close_position_by_ticket(
                    int(pos["ticket"]), reason="SIGNAL_CHANGE", quote_override=live_quote
                )
                updated_sa = self.ledger.get_sub_account(sp.sa_id)
                # Feed closed trade return into OnlineDriftMonitor
                closed_ret_pct = 0.0
                if float(sa_row["virtual_equity"]) > 0:
                    closed_ret_pct = (
                        (float(updated_sa["realized_pnl"]) - float(sa_row["realized_pnl"]))
                        / float(sa_row["virtual_equity"])
                        * 100.0
                    )
                diag = self.drift_monitor.record_trade_return_pct(sp.sa_id, closed_ret_pct)
                self.ledger.update_sub_account_telemetry(sp.sa_id, health_status=diag.status.value)

        # If flat or already holding same direction, log and return
        refreshed_open = [p for p in self.ledger.get_open_positions(exec_mode=self.exec_mode.value) if p["sa_id"] == sp.sa_id]
        if direction == 0 or len(refreshed_open) > 0:
            now_tash = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5)).strftime("%H:%M:%S")
            sig_lbl = "KUTISH (FLAT)" if direction == 0 else ("BUY (USHLAB TURISH)" if direction > 0 else "SELL (USHLAB TURISH)")
            self.ledger.log_uzbek_event(
                f"{now_tash} [{sp.sa_id} | {sp.label} {sp.mt5_symbol} {sp.timeframe}] Sham yopildi ({bar_iso[11:16]} UTC). Signal: {sig_lbl} | HAR-RV Vol: {har_vol_pct:.2f}%.",
                "INFO",
                sp.sa_id,
            )
            return

        # Size new entry
        dec = self.allocator.size_order(
            sa_id=sp.sa_id,
            direction=direction,
            conviction=conviction,
            sub_equity_usd=float(sa_row["virtual_equity"]),
            sub_hwm_usd=float(sa_row["high_water_mark"]),
            total_account_equity_usd=total_equity_usd,
            live_trade_count=int(sa_row["total_trades"]),
            reference_price=ref_px,
            har_rv_volatility_price=har_vol_px,
            sl_distance_price=sl_dist,
            broker_spec=broker_spec,
            open_positions=self.ledger.get_open_positions(exec_mode=self.exec_mode.value),
            health_status=str(sa_row["health_status"]),
        )
        now_tash = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5)).strftime("%H:%M:%S")
        dir_lbl = "BUY" if direction > 0 else "SELL"

        if dec.approved_lots <= 0.0:
            self.ledger.log_uzbek_event(
                f"{now_tash} [{sp.sa_id} | {sp.label} {sp.mt5_symbol} {sp.timeframe}] Sham yopildi. Signal: {dir_lbl}, biroq risk limiti sababli bloklandi ({dec.rejection_reason}).",
                "WARN",
                sp.sa_id,
            )
            return

        rep = self.tca_engine.execute_market_order(
            sa_id=sp.sa_id,
            magic=sp.magic,
            spec=broker_spec,
            direction=direction,
            lots=dec.approved_lots,
            sl_distance_price=sl_dist,
            tp_distance_price=tp_dist,
            sl_risk_usd=dec.sl_risk_usd,
            exec_mode=self.exec_mode,
            free_margin_usd=free_margin_usd,
            daily_pnl_pct=daily_pnl_pct,
            portfolio_dd_pct=portfolio_dd_pct,
            kill_switch_engaged=self.kill_switch_blocked,
            quote_override=live_quote,
        )
        if rep.executed:
            cap_note = " [2% SL Cap]" if dec.capped_by_per_trade_sl_risk else (" [Min 0.01 Floor]" if dec.lifted_by_min_lot_floor else "")
            self.ledger.log_uzbek_event(
                f"{now_tash} [{sp.sa_id} | {sp.label} {sp.mt5_symbol} {sp.timeframe}] Sham yopildi. Signal: {dir_lbl} | "
                f"HAR-RV Vol: {har_vol_pct:.2f}% -> Lot: {rep.lots:.2f}{cap_note} (SL Risk: ${dec.sl_risk_usd:.2f}) | "
                f"Spred: {rep.spread_pts:.1f} pt (OK) | Order #{rep.ticket} ({rep.exec_mode}) ochildi (Slippage: {rep.slippage_pts:+.1f} pt).",
                "TRADE",
                sp.sa_id,
            )
        else:
            self.ledger.log_uzbek_event(
                f"{now_tash} [{sp.sa_id} | {sp.label} {sp.mt5_symbol} {sp.timeframe}] Order rad etildi: {rep.rejection_or_error}.",
                "WARN",
                sp.sa_id,
            )

    def step_once(self) -> dict[str, Any]:
        """Run one complete 5-second daemon cycle (commands, heartbeat, shadow MTM, bar close signals, telemetry)."""
        self._last_loop_heartbeat = time.monotonic()
        self._process_ipc_commands()

        try:
            hb = self.gateway.ensure_connected_with_backoff(max_attempts=2, base_delay_sec=0.5)
        except SecurityViolationError as sec_err:
            self.kill_switch_blocked = True
            self.paused = True
            self.ledger.log_uzbek_event(f"XAVFSIZLIK QULFI: {sec_err}", "CRITICAL")
            raise
        except Exception as conn_err:
            state = {
                "mt5_status": "UZILGAN",
                "connected": False,
                "engine_state": "KILL-SWITCH BLOKI" if self.kill_switch_blocked else ("PAUZA" if self.paused else "QAYTA ULANMOQDA"),
                "exec_mode": self.exec_mode.value,
                "portfolio": self.allocator.portfolio_choice.value,
                "risk_multiplier": self.allocator.risk_multiplier,
                "error": str(conn_err),
            }
            self.ledger.set_daemon_state("telemetry", state)
            return state

        # Auto-sync sub-account capital allocations with connected MT5 Demo balance (or $10,000 FIXED_10K simulation)
        if hb.balance_usd > 0.0 and abs(hb.balance_usd - self._synced_mt5_balance) >= 1.0:
            prev_sync = self._synced_mt5_balance
            self._synced_mt5_balance = round(float(hb.balance_usd), 2)
            tot_cap = self._rebalance_now()
            if prev_sync <= 0.0:
                self._day_start_equity = tot_cap
                self._portfolio_hwm = tot_cap
                self.ledger.reset_equity_history_if_untraded(tot_cap)
                self.ledger.log_uzbek_event(
                    f"MT5 Demo ulandi (MT5 Balans: ${self._synced_mt5_balance:,.2f} | Faol Kapital Bazasi: ${tot_cap:,.2f} | {self.allocator.portfolio_choice.value}).",
                    "INFO",
                )

        # Compute virtual / simulated ($10k) / live equity & daily PnL
        sas = self.ledger.get_sub_accounts()
        realized_sum = sum(float(s["realized_pnl"]) for s in sas)
        unreal_sum = sum(float(s["unrealized_pnl"]) for s in sas)
        if self.exec_mode == ExecutionMode.SHADOW or self.allocator.capital_mode == CapitalMode.FIXED_10K:
            base_cap = self.allocator.resolve_capital_base_usd(self._synced_mt5_balance)
            self._base_account_capital = base_cap
            balance = round(base_cap + realized_sum, 2)
            equity = round(balance + unreal_sum, 2)
            free_margin = min(equity, hb.margin_free_usd) if (self.exec_mode == ExecutionMode.LIVE_DEMO and hb.margin_free_usd > 0) else equity
        else:
            balance = round(hb.balance_usd, 2)
            equity = round(hb.equity_usd, 2)
            free_margin = hb.margin_free_usd
            unreal_sum = equity - balance

        utc_today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        if self._current_utc_date != utc_today:
            self._current_utc_date = utc_today
            self._day_start_equity = equity
        if equity > self._portfolio_hwm:
            self._portfolio_hwm = equity

        daily_pnl_usd = equity - self._day_start_equity
        daily_pnl_pct = (100.0 * daily_pnl_usd / max(self._day_start_equity, 1e-9))
        port_dd_pct = max(0.0, (self._portfolio_hwm - equity) / max(self._portfolio_hwm, 1e-9) * 100.0)

        # Update Shadow positions MTM and evaluate each Sub-Account
        quotes_cache: dict[str, dict[str, float]] = {}
        for sym in ("XAUUSDr", "US500r", "USTECr"):
            try:
                q = self.gateway.get_live_quote(sym)
                quotes_cache[sym] = q
                if not bool(q.get("is_stale", False)):
                    self.tca_engine.evaluate_shadow_positions_on_quote(sym, float(q["bid"]), float(q["ask"]))
            except Exception:
                pass

        bars_by_symbol_gpu: dict[str, pd.DataFrame] = {}
        for sp in CANONICAL_SUB_ACCOUNTS:
            q = quotes_cache.get(sp.mt5_symbol)
            if q is None:
                continue
            try:
                bars = self.gateway.fetch_closed_bars(sp.mt5_symbol, sp.timeframe, count=300)
                if sp.mt5_symbol not in bars_by_symbol_gpu:
                    bars_by_symbol_gpu[sp.mt5_symbol] = bars
                self.evaluate_sub_account_once(
                    sp=sp,
                    closed_bars=bars,
                    live_quote=q,
                    total_equity_usd=equity,
                    free_margin_usd=free_margin,
                    daily_pnl_pct=daily_pnl_pct,
                    portfolio_dd_pct=port_dd_pct,
                )
            except Exception as exc:
                self.ledger.log_uzbek_event(f"[{sp.sa_id}] Tahlil xatosi: {exc}", "WARN", sp.sa_id)

        # Poll BTC Alpha Factory atomic artifact contract every 60s (read-only SHA-256 verified)
        now_mono = time.monotonic()
        if (now_mono - self._last_artifact_poll_mono) >= 60.0 or self._last_artifact_poll_mono == 0.0:
            self._last_artifact_poll_mono = now_mono
            lb = self.artifact_loader.poll_and_load()
            self._orderflow_sleeves_telemetry = []
            if lb is not None:
                for sl in lb.promoted_sleeves:
                    sid = str(sl.get("sa_id", "SA_06"))
                    w_prior = float(sl.get("portfolio_weight_prior", 0.15))
                    self.allocator.register_dynamic_sleeve(sid, weight_prior=w_prior)
                    self.ledger.upsert_dynamic_sub_account(
                        sa_id=sid,
                        magic=int(sl.get("magic", 2001)),
                        label=str(sl.get("alpha_family", "ORDERFLOW")),
                        alpha_model_id=str(sl.get("alpha_family", "ALPHA_01")),
                        canonical_instrument=str(sl.get("symbol", "BTCUSDT")),
                        mt5_symbol=str(sl.get("mt5_proxy_symbol", "BTCUSDm")),
                        timeframe=str(sl.get("timeframe", "15m")),
                        weight_pct=w_prior * 100.0,
                        allocated_capital=equity * w_prior,
                    )
                    self._orderflow_sleeves_telemetry.append(
                        {
                            "sa_id": sid,
                            "alpha_family": str(sl.get("alpha_family", "")),
                            "symbol": str(sl.get("symbol", "BTCUSDT")),
                            "timeframe": str(sl.get("timeframe", "15m")),
                            "status": str(sl.get("status", "SHADOW_ELIGIBLE")),
                            "meta_p_min": float(sl.get("params", {}).get("meta_p_min", 0.3633)),
                        }
                    )

        # Include BTCUSDT closed bars as optional 4th asset in CUDA 16k-MC VaR/CVaR scanner
        try:
            btc_bars = self.crypto_feed.fetch_closed_bars_pandas(timeframe="15m", limit=200)
            if len(btc_bars) >= 50:
                bars_by_symbol_gpu["BTCUSDT"] = btc_bars
        except Exception:
            pass

        # Continuous CUDA GPU Monte-Carlo VaR/CVaR & Cross-Asset Regime Analysis (RTX 3050 Ti)
        eff_w = self.allocator.compute_effective_weights({str(s["sa_id"]): int(s["total_trades"]) for s in sas})
        sym_w: dict[str, float] = {"XAUUSDr": 0.0, "US500r": 0.0, "USTECr": 0.0, "BTCUSDT": 0.0}
        for sp in CANONICAL_SUB_ACCOUNTS:
            sym_w[sp.mt5_symbol] = sym_w.get(sp.mt5_symbol, 0.0) + float(eff_w.get(sp.sa_id, 0.0))
        if self._orderflow_sleeves_telemetry:
            sym_w["BTCUSDT"] = sum(float(self.allocator._dynamic_sleeve_weights.get(s["sa_id"], 0.0)) for s in self._orderflow_sleeves_telemetry)
        gpu_snap = self.gpu_scanner.scan_live_market(bars_by_symbol_gpu, sym_w, equity)

        open_pos = self.ledger.get_open_positions(exec_mode=self.exec_mode.value)
        gold_risk_usd = self.allocator.compute_instrument_directional_sl_risk_usd(open_pos, "XAUUSDr")
        max_gold_risk_usd = equity * self.allocator.max_instrument_sl_risk_pct * self.allocator.risk_multiplier

        if self.kill_switch_blocked:
            eng_label = "KILL-SWITCH BLOKI"
        elif self.paused:
            eng_label = "PAUZA"
        elif self.exec_mode == ExecutionMode.SHADOW:
            eng_label = "SHADOW REJIMI"
        else:
            eng_label = "FAOL"

        timers = {sp.sa_id: seconds_until_next_candle_close(sp.timeframe) for sp in CANONICAL_SUB_ACCOUNTS}
        telemetry = {
            "connected": hb.connected,
            "mt5_status": hb.status_message,
            "ping_ms": hb.ping_ms,
            "trade_allowed": hb.trade_allowed,
            "engine_state": eng_label,
            "paused": self.paused,
            "kill_switch_blocked": self.kill_switch_blocked,
            "exec_mode": self.exec_mode.value,
            "portfolio": self.allocator.portfolio_choice.value,
            "capital_mode": self.allocator.capital_mode.value,
            "mt5_raw_balance_usd": round(self._synced_mt5_balance, 2),
            "risk_multiplier": self.allocator.risk_multiplier,
            "balance_usd": round(balance, 2),
            "equity_usd": round(equity, 2),
            "daily_pnl_usd": round(daily_pnl_usd, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "open_pnl_usd": round(unreal_sum, 2),
            "portfolio_dd_pct": round(port_dd_pct, 2),
            "avg_slippage_pts": self.tca_engine.get_average_live_slippage_pts(),
            "gold_exposure_usd": round(gold_risk_usd, 2),
            "gold_exposure_cap_usd": round(max_gold_risk_usd, 2),
            "gold_exposure_ratio_pct": round(min(100.0, 100.0 * gold_risk_usd / max(max_gold_risk_usd, 1e-9)), 1),
            "gpu": gpu_snap.to_dict(),
            "orderflow_sleeves": self._orderflow_sleeves_telemetry,
            "candle_timers_sec": timers,
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        self.ledger.set_daemon_state("telemetry", telemetry)
        self.ledger.record_equity_snapshot(equity, port_dd_pct)
        return telemetry

    def _watchdog_loop(self) -> None:
        while not self._stop_event.is_set():
            if time.monotonic() - self._last_loop_heartbeat > 45.0:
                self.ledger.log_uzbek_event("WATCHDOG OGOHLANTIRISHI: Asosiy sikl >45s kechikdi!", "WARN")
            self._stop_event.wait(10.0)

    def run_forever(self, poll_sec: float = 5.0, max_cycles: int | None = None) -> None:
        self.fit_models_from_canonical_is()
        gpu_mode_lbl = "CUDA FAOL" if self.gpu_scanner.cuda_active else "CPU Fallback"
        self.ledger.log_uzbek_event(
            f"Headless Engine Daemon ishga tushdi ({self.exec_mode.value} | {self.allocator.portfolio_choice.value}) | "
            f"GPU: {self.gpu_scanner.device_name} ({gpu_mode_lbl}, {self.gpu_scanner.mc_paths:,} MC yo'lak).",
            "INFO",
        )
        wd = threading.Thread(target=self._watchdog_loop, name="DaemonWatchdog", daemon=True)
        wd.start()

        cycles = 0
        try:
            while not self._stop_event.is_set():
                self.step_once()
                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    break
                self._stop_event.wait(poll_sec)
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self.gateway.disconnect()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous Hedge-Fund MT5 Execution Daemon")
    parser.add_argument("--portfolio", default="PORTFOLIO_A", choices=["PORTFOLIO_A", "PORTFOLIO_B"])
    parser.add_argument("--mode", default="SHADOW", choices=["SHADOW", "LIVE_DEMO"])
    parser.add_argument("--risk-mult", type=float, default=1.0)
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--once", action="store_true", help="Run 1 cycle and exit (smoke verification)")
    parser.add_argument("--cycles", type=int, default=None, help="Optional finite cycle count")
    args = parser.parse_args(argv)

    daemon = AutonomousEngineDaemon(
        portfolio_choice=PortfolioChoice(args.portfolio),
        exec_mode=ExecutionMode(args.mode),
        risk_multiplier=args.risk_mult,
    )
    max_c = 1 if args.once else args.cycles
    daemon.run_forever(poll_sec=args.poll_sec, max_cycles=max_c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
