"""Smart Execution, Pre-Trade Risk Guardrails, Post-Trade TCA Audit & Shadow Paper Execution Engine."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import datetime as dt
from enum import Enum
from pathlib import Path
import time
from typing import Any

from .mt5_gateway import MT5Gateway, SecurityViolationError, SymbolBrokerSpec
from .sub_account_ledger import SubAccountLedger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TCA_CSV = PROJECT_ROOT / "data" / "live_state" / "tca_execution_log.csv"


class ExecutionMode(str, Enum):
    SHADOW = "SHADOW"  # Safe default: real-time Bid/Ask virtual fills, zero MT5 orders sent
    LIVE_DEMO = "LIVE_DEMO"  # Routes orders to verified Exness DEMO account only


@dataclass(frozen=True)
class PreTradeCheckResult:
    approved: bool
    reason: str
    current_spread_pts: float
    max_allowed_spread_pts: float


@dataclass(frozen=True)
class ExecutionFillReport:
    executed: bool
    ticket: int
    exec_mode: str
    sa_id: str
    magic: int
    mt5_symbol: str
    direction: int
    lots: float
    expected_price: float
    fill_price: float
    sl_price: float
    tp_price: float
    slippage_pts: float
    slippage_usd: float
    spread_pts: float
    expected_spread_pts: float
    latency_ms: float
    rejection_or_error: str | None = None
    est_impact_bps: float = 0.0
    meta_prob_pt: float | None = None
    regime_state: str = ""
    kelly_conviction: float = 1.0


class ExecutionTCAEngine:
    """Institutional Order Router with 5 Pre-Trade Guards, Smart Filling Retry, Shadow Mode & TCA Audit CSV."""

    def __init__(
        self,
        gateway: MT5Gateway,
        ledger: SubAccountLedger,
        tca_csv_path: Path | None = None,
        spread_spike_mult: float = 2.5,
        daily_loss_limit_pct: float = 0.02,
        max_portfolio_dd_kill_pct: float = 0.05,
        max_retries: int = 3,
    ) -> None:
        self.gateway = gateway
        self.ledger = ledger
        self.tca_csv_path = tca_csv_path or DEFAULT_TCA_CSV
        self.tca_csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.spread_spike_mult = float(spread_spike_mult)
        self.daily_loss_limit_pct = float(daily_loss_limit_pct)
        self.max_portfolio_dd_kill_pct = float(max_portfolio_dd_kill_pct)
        self.max_retries = int(max_retries)
        self._shadow_ticket_seq = int(time.time() * 10) % 900_000_000 + 800_000

    def run_pre_trade_checks(
        self,
        spec: SymbolBrokerSpec,
        lots: float,
        live_spread_pts: float,
        reference_price: float,
        free_margin_usd: float,
        daily_pnl_pct: float,
        portfolio_dd_pct: float,
        kill_switch_engaged: bool,
        now_utc: dt.datetime | None = None,
        is_stale_quote: bool = False,
    ) -> PreTradeCheckResult:
        """Enforce mandatory hedge-fund pre-trade risk guards including STALE_QUOTE protection."""
        ts = now_utc or dt.datetime.now(dt.timezone.utc)
        max_sp = round(max(spec.median_spread_pts * self.spread_spike_mult, spec.median_spread_pts + 3.0), 2)

        if kill_switch_engaged:
            return PreTradeCheckResult(False, "KILL_SWITCH_ACTIVE", live_spread_pts, max_sp)

        if is_stale_quote or live_spread_pts < 0.0 or reference_price <= 0.0:
            return PreTradeCheckResult(False, "STALE_QUOTE", live_spread_pts, max_sp)

        # (d) Max Portfolio DD Kill-Switch (-5.0%)
        if portfolio_dd_pct >= self.max_portfolio_dd_kill_pct * 100.0:
            return PreTradeCheckResult(
                False,
                f"PORTFOLIO_DD_KILL_SWITCH ({portfolio_dd_pct:.2f}% >= {self.max_portfolio_dd_kill_pct*100:.1f}%)",
                live_spread_pts,
                max_sp,
            )

        # (c) Daily Loss Circuit Breaker (-2.0%)
        if daily_pnl_pct <= -self.daily_loss_limit_pct * 100.0:
            return PreTradeCheckResult(
                False,
                f"DAILY_LOSS_CIRCUIT_BREAKER ({daily_pnl_pct:.2f}% <= -{self.daily_loss_limit_pct*100:.1f}%)",
                live_spread_pts,
                max_sp,
            )

        # (e) Weekend / Rollover Illiquidity Guard (Fri >= 21:45 UTC, Sat/Sun, or Daily 21:55-22:10 UTC rollover)
        wd = ts.weekday()
        hm = ts.hour * 60 + ts.minute
        if wd == 5 or (wd == 6 and hm < 22 * 60 + 5) or (wd == 4 and hm >= 21 * 60 + 45):
            return PreTradeCheckResult(False, "WEEKEND_GAP_PROTECTION", live_spread_pts, max_sp)
        if 21 * 60 + 55 <= hm <= 22 * 60 + 10:
            return PreTradeCheckResult(False, "ROLLOVER_ILLIQUIDITY_GUARD", live_spread_pts, max_sp)

        # (a) Spread Spike Guard (> 2.5x median spread)
        if live_spread_pts > max_sp:
            return PreTradeCheckResult(
                False,
                f"SPREAD_SPIKE_GUARD ({live_spread_pts:.1f} pt > {max_sp:.1f} pt)",
                live_spread_pts,
                max_sp,
            )

        # (b) Margin Sufficiency Check (conservative 1:100 institutional margin estimate)
        usd_per_unit = (spec.trade_tick_value / spec.trade_tick_size) if spec.trade_tick_size > 0 else spec.contract_size
        est_req_margin = (lots * reference_price * usd_per_unit) / 100.0
        if free_margin_usd > 0.0 and est_req_margin > free_margin_usd * 0.85:
            return PreTradeCheckResult(
                False,
                f"INSUFFICIENT_FREE_MARGIN (req=${est_req_margin:.2f} > 85% free=${free_margin_usd:.2f})",
                live_spread_pts,
                max_sp,
            )

        return PreTradeCheckResult(True, "OK", live_spread_pts, max_sp)

    def _append_tca_log(self, rep: ExecutionFillReport) -> None:
        write_header = not self.tca_csv_path.exists()
        row = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "ticket": rep.ticket,
            "exec_mode": rep.exec_mode,
            "sa_id": rep.sa_id,
            "magic": rep.magic,
            "symbol": rep.mt5_symbol,
            "direction": "BUY" if rep.direction > 0 else "SELL",
            "lots": rep.lots,
            "expected_price": round(rep.expected_price, 6),
            "fill_price": round(rep.fill_price, 6),
            "slippage_pts": round(rep.slippage_pts, 3),
            "slippage_usd": round(rep.slippage_usd, 4),
            "live_spread_pts": round(rep.spread_pts, 2),
            "expected_median_spread_pts": round(rep.expected_spread_pts, 2),
            "spread_delta_pts": round(rep.spread_pts - rep.expected_spread_pts, 2),
            "latency_ms": round(rep.latency_ms, 2),
            "status": "FILLED" if rep.executed else f"REJECTED:{rep.rejection_or_error}",
            "est_impact_bps": round(rep.est_impact_bps, 3),
            "meta_prob_pt": round(rep.meta_prob_pt, 4) if rep.meta_prob_pt is not None else "",
            "regime_state": rep.regime_state,
            "kelly_conviction": round(rep.kelly_conviction, 4),
        }
        with self.tca_csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)

    def get_average_live_slippage_pts(self, last_n: int = 100) -> float:
        if not self.tca_csv_path.exists():
            return 0.0
        with self.tca_csv_path.open("r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("status") == "FILLED"]
        if not rows:
            return 0.0
        vals = [float(r["slippage_pts"]) for r in rows[-last_n:]]
        return round(sum(vals) / len(vals), 2)

    def execute_market_order(
        self,
        sa_id: str,
        magic: int,
        spec: SymbolBrokerSpec,
        direction: int,
        lots: float,
        sl_distance_price: float,
        tp_distance_price: float,
        sl_risk_usd: float,
        exec_mode: ExecutionMode,
        free_margin_usd: float = 10_000.0,
        daily_pnl_pct: float = 0.0,
        portfolio_dd_pct: float = 0.0,
        kill_switch_engaged: bool = False,
        quote_override: dict[str, float] | None = None,
    ) -> ExecutionFillReport:
        """Execute at Open(t+1) after pre-trade guards in either SHADOW (virtual) or LIVE_DEMO (MT5) mode."""
        t0 = time.perf_counter()
        quote = quote_override or self.gateway.get_live_quote(spec.mt5_symbol)
        bid = float(quote.get("bid", 0.0))
        ask = float(quote.get("ask", 0.0))
        live_sp = float(quote.get("spread_pts", -1.0))
        quote_stale = bool(quote.get("is_stale", False)) or bid <= 0.0 or ask <= 0.0 or ask < bid or live_sp < 0.0
        expected_px = ask if direction > 0 else bid

        chk = self.run_pre_trade_checks(
            spec=spec,
            lots=lots,
            live_spread_pts=live_sp,
            reference_price=expected_px,
            free_margin_usd=free_margin_usd,
            daily_pnl_pct=daily_pnl_pct,
            portfolio_dd_pct=portfolio_dd_pct,
            kill_switch_engaged=kill_switch_engaged,
            is_stale_quote=quote_stale,
        )
        if not chk.approved:
            rep = ExecutionFillReport(
                False, 0, exec_mode.value, sa_id, magic, spec.mt5_symbol, direction, lots,
                expected_px, 0.0, 0.0, 0.0, 0.0, 0.0, live_sp, spec.median_spread_pts,
                (time.perf_counter() - t0) * 1000.0, chk.reason,
            )
            self._append_tca_log(rep)
            return rep

        sl_px = round(expected_px - direction * sl_distance_price, spec.digits) if sl_distance_price > 0 else 0.0
        tp_px = round(expected_px + direction * tp_distance_price, spec.digits) if tp_distance_price > 0 else 0.0
        usd_per_unit = (spec.trade_tick_value / spec.trade_tick_size) if spec.trade_tick_size > 0 else spec.contract_size

        if exec_mode == ExecutionMode.SHADOW:
            self._shadow_ticket_seq += 1
            ticket = self._shadow_ticket_seq
            fill_px = expected_px
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.ledger.record_open_position(
                ticket=ticket,
                sa_id=sa_id,
                magic=magic,
                exec_mode=ExecutionMode.SHADOW.value,
                mt5_symbol=spec.mt5_symbol,
                direction=direction,
                lots=lots,
                entry_price=fill_px,
                sl_price=sl_px,
                tp_price=tp_px,
                sl_risk_usd=sl_risk_usd,
            )
            rep = ExecutionFillReport(
                True, ticket, ExecutionMode.SHADOW.value, sa_id, magic, spec.mt5_symbol,
                direction, lots, expected_px, fill_px, sl_px, tp_px, 0.0, 0.0,
                live_sp, spec.median_spread_pts, latency_ms, None,
            )
            self._append_tca_log(rep)
            return rep

        # LIVE_DEMO execution: strictly re-verify DEMO lock IMMEDIATELY before order_send!
        self.gateway.verify_demo_lock_or_raise()
        mt5 = self.gateway._get_mt5()
        filling_type = self.gateway.detect_supported_filling_mode(spec.mt5_symbol)
        order_type = int(getattr(mt5, "ORDER_TYPE_BUY", 0)) if direction > 0 else int(getattr(mt5, "ORDER_TYPE_SELL", 1))
        action_deal = int(getattr(mt5, "TRADE_ACTION_DEAL", 1))
        retcode_done = int(getattr(mt5, "TRADE_RETCODE_DONE", 10009))

        last_err = "UNKNOWN_SEND_ERROR"
        for attempt in range(self.max_retries):
            q_now = quote_override or self.gateway.get_live_quote(spec.mt5_symbol)
            if bool(q_now.get("is_stale", False)) or float(q_now.get("bid", 0.0)) <= 0.0 or float(q_now.get("ask", 0.0)) <= 0.0:
                last_err = "STALE_QUOTE"
                break
            px_now = float(q_now["ask"]) if direction > 0 else float(q_now["bid"])
            req: dict[str, Any] = {
                "action": action_deal,
                "symbol": spec.mt5_symbol,
                "volume": float(lots),
                "type": order_type,
                "price": px_now,
                "deviation": 20,
                "magic": int(magic),
                "comment": f"NSO_{sa_id}",
                "type_time": int(getattr(mt5, "ORDER_TIME_GTC", 0)),
                "type_filling": filling_type,
            }
            if sl_px > 0.0:
                req["sl"] = sl_px
            if tp_px > 0.0:
                req["tp"] = tp_px

            res = mt5.order_send(req)
            if res is not None and int(getattr(res, "retcode", 0)) == retcode_done:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                fill_px = float(getattr(res, "price", px_now) or px_now)
                ticket = int(getattr(res, "order", 0) or getattr(res, "deal", 0))
                # Positive slippage_pts = adverse fill worse than expected_px
                adverse_diff = (fill_px - expected_px) if direction > 0 else (expected_px - fill_px)
                slip_pts = adverse_diff / spec.point
                slip_usd = adverse_diff * lots * usd_per_unit

                self.ledger.record_open_position(
                    ticket=ticket,
                    sa_id=sa_id,
                    magic=magic,
                    exec_mode=ExecutionMode.LIVE_DEMO.value,
                    mt5_symbol=spec.mt5_symbol,
                    direction=direction,
                    lots=lots,
                    entry_price=fill_px,
                    sl_price=sl_px,
                    tp_price=tp_px,
                    sl_risk_usd=sl_risk_usd,
                )
                rep = ExecutionFillReport(
                    True, ticket, ExecutionMode.LIVE_DEMO.value, sa_id, magic, spec.mt5_symbol,
                    direction, lots, expected_px, fill_px, sl_px, tp_px, slip_pts, slip_usd,
                    live_sp, spec.median_spread_pts, latency_ms, None,
                )
                self._append_tca_log(rep)
                return rep

            rc_code = getattr(res, "retcode", None)
            rc_comment = getattr(res, "comment", "")
            last_err = f"MT5_RETCODE_{rc_code}_{rc_comment}"
            if attempt < self.max_retries - 1:
                time.sleep(0.15 * (attempt + 1))

        rep = ExecutionFillReport(
            False, 0, ExecutionMode.LIVE_DEMO.value, sa_id, magic, spec.mt5_symbol, direction, lots,
            expected_px, 0.0, sl_px, tp_px, 0.0, 0.0, live_sp, spec.median_spread_pts,
            (time.perf_counter() - t0) * 1000.0, last_err,
        )
        self._append_tca_log(rep)
        return rep

    def evaluate_shadow_positions_on_quote(self, mt5_symbol: str, bid: float, ask: float) -> list[int]:
        """Mark-to-market open SHADOW positions on live Bid/Ask and trigger virtual SL/TP hits."""
        spec = self.gateway.get_spec(mt5_symbol)
        usd_per_unit = (spec.trade_tick_value / spec.trade_tick_size) if spec.trade_tick_size > 0 else spec.contract_size
        closed_tickets: list[int] = []

        for pos in self.ledger.get_open_positions(mt5_symbol=mt5_symbol, exec_mode=ExecutionMode.SHADOW.value):
            tk = int(pos["ticket"])
            d = int(pos["direction"])
            lots = float(pos["lots"])
            entry = float(pos["entry_price"])
            sl = float(pos["sl_price"])
            tp = float(pos["tp_price"])
            exit_px = bid if d > 0 else ask
            upnl = d * (exit_px - entry) * lots * usd_per_unit

            sl_hit = sl > 0.0 and ((d > 0 and bid <= sl) or (d < 0 and ask >= sl))
            tp_hit = tp > 0.0 and ((d > 0 and bid >= tp) or (d < 0 and ask <= tp))

            if sl_hit:
                self.ledger.close_position_in_ledger(tk, exit_px, upnl, "SHADOW_STOP_LOSS")
                closed_tickets.append(tk)
            elif tp_hit:
                self.ledger.close_position_in_ledger(tk, exit_px, upnl, "SHADOW_TAKE_PROFIT")
                closed_tickets.append(tk)
            else:
                self.ledger.update_open_position_mtm(tk, exit_px, upnl)

        return closed_tickets

    def close_position_by_ticket(
        self,
        ticket: int,
        reason: str = "OPERATOR_CLOSE",
        quote_override: dict[str, float] | None = None,
    ) -> bool:
        """Close either a SHADOW or LIVE_DEMO position immediately."""
        open_all = {int(p["ticket"]): p for p in self.ledger.get_open_positions()}
        pos = open_all.get(int(ticket))
        if pos is None:
            return False

        sym = str(pos["mt5_symbol"])
        spec = self.gateway.get_spec(sym)
        usd_per_unit = (spec.trade_tick_value / spec.trade_tick_size) if spec.trade_tick_size > 0 else spec.contract_size
        q = quote_override or self.gateway.get_live_quote(sym)
        d = int(pos["direction"])
        lots = float(pos["lots"])
        entry = float(pos["entry_price"])
        exit_px = float(q["bid"]) if d > 0 else float(q["ask"])
        pnl = d * (exit_px - entry) * lots * usd_per_unit

        if pos["exec_mode"] == ExecutionMode.SHADOW.value:
            self.ledger.close_position_in_ledger(int(ticket), exit_px, pnl, reason)
            return True

        # LIVE_DEMO close via opposite MT5 deal
        self.gateway.verify_demo_lock_or_raise()
        mt5 = self.gateway._get_mt5()
        filling_type = self.gateway.detect_supported_filling_mode(sym)
        close_type = int(getattr(mt5, "ORDER_TYPE_SELL", 1)) if d > 0 else int(getattr(mt5, "ORDER_TYPE_BUY", 0))
        req = {
            "action": int(getattr(mt5, "TRADE_ACTION_DEAL", 1)),
            "position": int(ticket),
            "symbol": sym,
            "volume": lots,
            "type": close_type,
            "price": exit_px,
            "deviation": 30,
            "magic": int(pos["magic"]),
            "comment": f"CLOSE_{reason[:12]}",
            "type_time": int(getattr(mt5, "ORDER_TIME_GTC", 0)),
            "type_filling": filling_type,
        }
        res = mt5.order_send(req)
        retcode_done = int(getattr(mt5, "TRADE_RETCODE_DONE", 10009))
        if res is not None and int(getattr(res, "retcode", 0)) == retcode_done:
            actual_exit = float(getattr(res, "price", exit_px) or exit_px)
            actual_pnl = d * (actual_exit - entry) * lots * usd_per_unit
            self.ledger.close_position_in_ledger(int(ticket), actual_exit, actual_pnl, reason)
            return True
        return False

    def emergency_close_all(self, quote_overrides: dict[str, dict[str, float]] | None = None) -> int:
        """Emergency Kill-Switch handler: flattens all open SHADOW and LIVE_DEMO positions."""
        closed_cnt = 0
        for pos in list(self.ledger.get_open_positions()):
            sym = str(pos["mt5_symbol"])
            qo = (quote_overrides or {}).get(sym)
            if self.close_position_by_ticket(int(pos["ticket"]), reason="EMERGENCY_KILL_SWITCH", quote_override=qo):
                closed_cnt += 1
        return closed_cnt
