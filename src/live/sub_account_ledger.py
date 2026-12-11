"""Virtual Sub-Account Ledger, Idempotency Guard, Broker Reconciliation & Decoupled IPC Store (SQLite)."""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER_DB = PROJECT_ROOT / "data" / "live_state" / "quant_ledger.db"


@dataclass(frozen=True)
class SubAccountSpec:
    sa_id: str
    magic: int
    label: str
    alpha_model_id: str
    overlay_model_id: str | None
    canonical_instrument: str
    mt5_symbol: str
    timeframe: str
    sample_regime: str


CANONICAL_SUB_ACCOUNTS: tuple[SubAccountSpec, ...] = (
    SubAccountSpec("SA_01", 1003, "MODEL_03", "MODEL_03", None, "XAUUSD", "XAUUSDr", "H4", "FULL_SAMPLE"),
    SubAccountSpec("SA_02", 1008, "MODEL_08", "MODEL_08", None, "XAUUSD", "XAUUSDr", "H4", "FULL_SAMPLE"),
    SubAccountSpec("SA_03", 1010, "MODEL_10 + MODEL_14", "MODEL_10", "MODEL_14", "XAUUSD", "XAUUSDr", "H1", "FULL_SAMPLE"),
    SubAccountSpec("SA_04", 1011, "MODEL_11", "MODEL_11", None, "SPX500", "US500r", "M30", "LOW_SAMPLE"),
    SubAccountSpec("SA_05", 1007, "MODEL_07 + MODEL_15", "MODEL_07", "MODEL_15", "NAS100", "USTECr", "M15", "LOW_SAMPLE"),
)

SUB_ACCOUNT_BY_ID: dict[str, SubAccountSpec] = {s.sa_id: s for s in CANONICAL_SUB_ACCOUNTS}
SUB_ACCOUNT_BY_MAGIC: dict[int, SubAccountSpec] = {s.magic: s for s in CANONICAL_SUB_ACCOUNTS}


class DuplicateBarExecutionError(RuntimeError):
    """Raised when an idempotency key (`magic + bar_close_utc`) has already been processed."""


class SubAccountLedger:
    """Thread-safe WAL SQLite state engine managing SA_01..SA_05, idempotency, positions, and GUI IPC."""

    def __init__(self, db_path: Path | None = None, initial_total_capital: float = 10_000.0) -> None:
        self.db_path = db_path or DEFAULT_LEDGER_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.initial_total_capital = float(initial_total_capital)
        self._init_schema()
        self._seed_sub_accounts_if_needed()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sub_accounts (
                    sa_id TEXT PRIMARY KEY,
                    magic INTEGER UNIQUE NOT NULL,
                    label TEXT NOT NULL,
                    alpha_model_id TEXT NOT NULL,
                    overlay_model_id TEXT,
                    canonical_instrument TEXT NOT NULL,
                    mt5_symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    sample_regime TEXT NOT NULL,
                    weight_pct REAL NOT NULL DEFAULT 0.0,
                    allocated_capital REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
                    virtual_equity REAL NOT NULL,
                    high_water_mark REAL NOT NULL,
                    drawdown_pct REAL NOT NULL DEFAULT 0.0,
                    total_trades INTEGER NOT NULL DEFAULT 0,
                    winning_trades INTEGER NOT NULL DEFAULT 0,
                    win_rate_pct REAL NOT NULL DEFAULT 0.0,
                    position_state TEXT NOT NULL DEFAULT 'KUTMOQDA',
                    recommended_lot REAL NOT NULL DEFAULT 0.0,
                    recommended_sl_risk_usd REAL NOT NULL DEFAULT 0.0,
                    last_spread_pts REAL NOT NULL DEFAULT 0.0,
                    spread_status TEXT NOT NULL DEFAULT '0.0',
                    is_enabled INTEGER NOT NULL DEFAULT 1,
                    health_status TEXT NOT NULL DEFAULT 'HEALTHY',
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idem_key TEXT PRIMARY KEY,
                    magic INTEGER NOT NULL,
                    bar_close_utc TEXT NOT NULL,
                    signal_dir INTEGER NOT NULL,
                    action_taken TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    ticket INTEGER PRIMARY KEY,
                    sa_id TEXT NOT NULL,
                    magic INTEGER NOT NULL,
                    exec_mode TEXT NOT NULL,
                    mt5_symbol TEXT NOT NULL,
                    direction INTEGER NOT NULL,
                    lots REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    current_price REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
                    sl_risk_usd REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    opened_at_utc TEXT NOT NULL,
                    closed_at_utc TEXT,
                    realized_pnl REAL,
                    close_reason TEXT
                );

                CREATE TABLE IF NOT EXISTS daemon_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS operator_commands (
                    cmd_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    command TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at_utc TEXT NOT NULL,
                    processed_at_utc TEXT
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    level TEXT NOT NULL,
                    sa_id TEXT,
                    message_uz TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equity_history (
                    snap_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at_utc TEXT NOT NULL,
                    equity_usd REAL NOT NULL,
                    drawdown_pct REAL NOT NULL
                );
                """
            )
            # Safe schema migration for existing Stage 4 SQLite databases
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(sub_accounts)").fetchall()
            }
            if "recommended_sl_risk_usd" not in existing_cols:
                conn.execute("ALTER TABLE sub_accounts ADD COLUMN recommended_sl_risk_usd REAL NOT NULL DEFAULT 0.0")
            if "spread_status" not in existing_cols:
                conn.execute("ALTER TABLE sub_accounts ADD COLUMN spread_status TEXT NOT NULL DEFAULT '0.0'")
            if "is_enabled" not in existing_cols:
                conn.execute("ALTER TABLE sub_accounts ADD COLUMN is_enabled INTEGER NOT NULL DEFAULT 1")

    def _seed_sub_accounts_if_needed(self) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        per_sa = round(self.initial_total_capital / len(CANONICAL_SUB_ACCOUNTS), 2)
        with self._lock, self._connect() as conn:
            for sp in CANONICAL_SUB_ACCOUNTS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sub_accounts (
                        sa_id, magic, label, alpha_model_id, overlay_model_id,
                        canonical_instrument, mt5_symbol, timeframe, sample_regime,
                        weight_pct, allocated_capital, realized_pnl, unrealized_pnl,
                        virtual_equity, high_water_mark, drawdown_pct, total_trades,
                        winning_trades, win_rate_pct, position_state, recommended_lot,
                        last_spread_pts, health_status, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, ?, 0.0, 0, 0, 0.0, 'KUTMOQDA', 0.0, 0.0, 'HEALTHY', ?)
                    """,
                    (
                        sp.sa_id,
                        sp.magic,
                        sp.label,
                        sp.alpha_model_id,
                        sp.overlay_model_id,
                        sp.canonical_instrument,
                        sp.mt5_symbol,
                        sp.timeframe,
                        sp.sample_regime,
                        20.0,
                        per_sa,
                        per_sa,
                        per_sa,
                        now_iso,
                    ),
                )

    @staticmethod
    def build_idempotency_key(magic: int, bar_close_utc: str | dt.datetime) -> str:
        if isinstance(bar_close_utc, dt.datetime):
            ts_str = bar_close_utc.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            ts_str = str(bar_close_utc).strip()
        return f"{int(magic)}_{ts_str}"

    def claim_idempotency_or_raise(
        self,
        magic: int,
        bar_close_utc: str | dt.datetime,
        signal_dir: int,
        action_taken: str = "EVALUATED",
    ) -> str:
        """Atomically lock (`magic + bar_close_utc`); raises DuplicateBarExecutionError if already processed."""
        idem_key = self.build_idempotency_key(magic, bar_close_utc)
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO idempotency_keys (idem_key, magic, bar_close_utc, signal_dir, action_taken, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (idem_key, int(magic), str(bar_close_utc), int(signal_dir), action_taken, now_iso),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateBarExecutionError(
                    f"IDEMPOTENCY BLOCK: Sub-account magic={magic} already processed bar {bar_close_utc} ({idem_key})."
                ) from exc
        return idem_key

    def has_processed_bar(self, magic: int, bar_close_utc: str | dt.datetime) -> bool:
        idem_key = self.build_idempotency_key(magic, bar_close_utc)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM idempotency_keys WHERE idem_key = ?", (idem_key,)).fetchone()
            return row is not None

    def rebalance_allocations(self, total_capital_usd: float, weights_by_sa: dict[str, float]) -> None:
        """Update sub-account allocated capital synced to real MT5 balance, preserving trading PnL & true DD."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        total_cap = round(max(0.0, float(total_capital_usd)), 2)
        w_sum = sum(max(0.0, float(v)) for v in weights_by_sa.values())

        # Compute cent-exact allocations so 1/3 + 1/3 + 1/3 on $25,000 equals $25,000.00 (never $9,999.99 / $24,999.99)
        active_ids = [sa_id for sa_id, w in weights_by_sa.items() if float(w) > 0.0]
        alloc_map: dict[str, float] = {}
        running_sum = 0.0
        for idx, (sa_id, w) in enumerate(weights_by_sa.items()):
            wf = max(0.0, float(w))
            if wf <= 0.0:
                alloc_map[sa_id] = 0.0
            elif abs(w_sum - 1.0) <= 1e-4 and active_ids and sa_id == active_ids[-1]:
                alloc_map[sa_id] = round(max(0.0, total_cap - running_sum), 2)
            else:
                wf_exact = (wf / w_sum) if abs(w_sum - 1.0) <= 1e-4 and w_sum > 0 else wf
                a = round(total_cap * wf_exact, 2)
                alloc_map[sa_id] = a
                running_sum = round(running_sum + a, 2)

        with self._lock, self._connect() as conn:
            for sa_id, w in weights_by_sa.items():
                row = conn.execute("SELECT * FROM sub_accounts WHERE sa_id = ?", (sa_id,)).fetchone()
                if row is None:
                    continue
                old_alloc = float(row["allocated_capital"])
                old_hwm = float(row["high_water_mark"])
                alloc = alloc_map.get(sa_id, 0.0)
                trading_pnl = float(row["realized_pnl"]) + float(row["unrealized_pnl"])
                eq = round(alloc + trading_pnl, 2)

                # Shift HWM by capital reallocation delta so capital transfers never create fake 100% drawdown
                if alloc <= 0.0 and abs(trading_pnl) < 1e-6:
                    hwm = 0.0
                    dd = 0.0
                else:
                    delta_alloc = alloc - old_alloc
                    shifted_hwm = max(0.0, old_hwm + delta_alloc)
                    hwm = round(max(shifted_hwm, alloc, eq), 2)
                    dd = round(max(0.0, (hwm - eq) / hwm * 100.0), 4) if hwm > 0 else 0.0

                conn.execute(
                    """
                    UPDATE sub_accounts
                    SET weight_pct = ?, allocated_capital = ?, virtual_equity = ?, high_water_mark = ?,
                        drawdown_pct = ?, is_enabled = ?, updated_at_utc = ?
                    WHERE sa_id = ?
                    """,
                    (
                        round(max(0.0, float(w)) * 100.0, 2),
                        alloc,
                        eq,
                        hwm,
                        dd,
                        1 if float(w) > 0.0 else 0,
                        now_iso,
                        sa_id,
                    ),
                )

    def record_open_position(
        self,
        ticket: int,
        sa_id: str,
        magic: int,
        exec_mode: str,
        mt5_symbol: str,
        direction: int,
        lots: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        sl_risk_usd: float,
    ) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        pos_label = "LONG" if direction > 0 else "SHORT"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO positions (
                    ticket, sa_id, magic, exec_mode, mt5_symbol, direction, lots,
                    entry_price, sl_price, tp_price, current_price, unrealized_pnl,
                    sl_risk_usd, status, opened_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, 'OPEN', ?)
                """,
                (
                    int(ticket),
                    sa_id,
                    int(magic),
                    exec_mode,
                    mt5_symbol,
                    int(direction),
                    float(lots),
                    float(entry_price),
                    float(sl_price),
                    float(tp_price),
                    float(entry_price),
                    float(sl_risk_usd),
                    now_iso,
                ),
            )
            conn.execute(
                "UPDATE sub_accounts SET position_state = ?, updated_at_utc = ? WHERE sa_id = ?",
                (pos_label, now_iso, sa_id),
            )

    def close_position_in_ledger(
        self,
        ticket: int,
        exit_price: float,
        realized_pnl_usd: float,
        close_reason: str,
    ) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            pos = conn.execute("SELECT * FROM positions WHERE ticket = ?", (int(ticket),)).fetchone()
            if pos is None or pos["status"] != "OPEN":
                return
            sa_id = str(pos["sa_id"])
            conn.execute(
                """
                UPDATE positions
                SET status = 'CLOSED', current_price = ?, unrealized_pnl = 0.0,
                    closed_at_utc = ?, realized_pnl = ?, close_reason = ?
                WHERE ticket = ?
                """,
                (float(exit_price), now_iso, float(realized_pnl_usd), close_reason, int(ticket)),
            )

            # Recompute sub-account statistics
            sa = conn.execute("SELECT * FROM sub_accounts WHERE sa_id = ?", (sa_id,)).fetchone()
            if sa is not None:
                new_realized = float(sa["realized_pnl"]) + float(realized_pnl_usd)
                tot_tr = int(sa["total_trades"]) + 1
                win_tr = int(sa["winning_trades"]) + (1 if realized_pnl_usd > 0.0 else 0)
                win_rate = round(100.0 * win_tr / tot_tr, 2)
                rem_open = conn.execute(
                    "SELECT direction, COALESCE(SUM(unrealized_pnl), 0.0) AS upnl, COUNT(*) AS cnt FROM positions WHERE sa_id = ? AND status = 'OPEN'",
                    (sa_id,),
                ).fetchone()
                upnl = float(rem_open["upnl"]) if rem_open else 0.0
                cnt = int(rem_open["cnt"]) if rem_open else 0
                state_str = "KUTMOQDA" if cnt == 0 else ("LONG" if int(rem_open["direction"]) > 0 else "SHORT")
                eq = float(sa["allocated_capital"]) + new_realized + upnl
                hwm = max(float(sa["high_water_mark"]), eq)
                dd = round(max(0.0, (hwm - eq) / hwm * 100.0), 4) if hwm > 0 else 0.0

                conn.execute(
                    """
                    UPDATE sub_accounts
                    SET realized_pnl = ?, unrealized_pnl = ?, virtual_equity = ?, high_water_mark = ?,
                        drawdown_pct = ?, total_trades = ?, winning_trades = ?, win_rate_pct = ?,
                        position_state = ?, updated_at_utc = ?
                    WHERE sa_id = ?
                    """,
                    (
                        round(new_realized, 2),
                        round(upnl, 2),
                        round(eq, 2),
                        round(hwm, 2),
                        dd,
                        tot_tr,
                        win_tr,
                        win_rate,
                        state_str,
                        now_iso,
                        sa_id,
                    ),
                )

    def update_open_position_mtm(self, ticket: int, current_price: float, unrealized_pnl_usd: float) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            pos = conn.execute("SELECT sa_id FROM positions WHERE ticket = ? AND status = 'OPEN'", (int(ticket),)).fetchone()
            if pos is None:
                return
            sa_id = str(pos["sa_id"])
            conn.execute(
                "UPDATE positions SET current_price = ?, unrealized_pnl = ? WHERE ticket = ?",
                (float(current_price), round(float(unrealized_pnl_usd), 2), int(ticket)),
            )
            agg = conn.execute(
                "SELECT COALESCE(SUM(unrealized_pnl), 0.0) AS upnl FROM positions WHERE sa_id = ? AND status = 'OPEN'",
                (sa_id,),
            ).fetchone()
            upnl = float(agg["upnl"]) if agg else 0.0
            sa = conn.execute("SELECT allocated_capital, realized_pnl, high_water_mark FROM sub_accounts WHERE sa_id = ?", (sa_id,)).fetchone()
            if sa is not None:
                eq = float(sa["allocated_capital"]) + float(sa["realized_pnl"]) + upnl
                hwm = max(float(sa["high_water_mark"]), eq)
                dd = round(max(0.0, (hwm - eq) / hwm * 100.0), 4) if hwm > 0 else 0.0
                conn.execute(
                    "UPDATE sub_accounts SET unrealized_pnl = ?, virtual_equity = ?, high_water_mark = ?, drawdown_pct = ?, updated_at_utc = ? WHERE sa_id = ?",
                    (round(upnl, 2), round(eq, 2), round(hwm, 2), dd, now_iso, sa_id),
                )

    def set_sub_account_enabled(self, sa_id: str, enabled: bool) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE sub_accounts SET is_enabled = ?, updated_at_utc = ? WHERE sa_id = ?",
                (1 if enabled else 0, now_iso, sa_id),
            )

    def upsert_dynamic_sub_account(
        self,
        sa_id: str,
        magic: int,
        label: str,
        alpha_model_id: str,
        canonical_instrument: str,
        mt5_symbol: str,
        timeframe: str,
        weight_pct: float,
        allocated_capital: float,
        sample_regime: str = "FULL_SAMPLE",
    ) -> None:
        """Upsert dynamic Order Flow sleeve (e.g. SA_06..SA_09) from `leaderboard.json` without altering SA_01..SA_05."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        alloc = round(max(0.0, float(allocated_capital)), 2)
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT sa_id FROM sub_accounts WHERE sa_id = ?", (sa_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO sub_accounts (
                        sa_id, magic, label, alpha_model_id, overlay_model_id,
                        canonical_instrument, mt5_symbol, timeframe, sample_regime,
                        weight_pct, allocated_capital, realized_pnl, unrealized_pnl,
                        virtual_equity, high_water_mark, drawdown_pct, total_trades,
                        winning_trades, win_rate_pct, position_state, recommended_lot,
                        recommended_sl_risk_usd, last_spread_pts, spread_status, is_enabled,
                        health_status, updated_at_utc
                    ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, ?, 0.0, 0, 0, 0.0, 'KUTMOQDA', 0.0, 0.0, 0.0, '0.0', 1, 'HEALTHY', ?)
                    """,
                    (
                        sa_id,
                        int(magic),
                        label,
                        alpha_model_id,
                        canonical_instrument,
                        mt5_symbol,
                        timeframe,
                        sample_regime,
                        round(float(weight_pct), 2),
                        alloc,
                        alloc,
                        alloc,
                        now_iso,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE sub_accounts
                    SET label = ?, alpha_model_id = ?, mt5_symbol = ?, timeframe = ?,
                        weight_pct = ?, allocated_capital = ?, updated_at_utc = ?
                    WHERE sa_id = ?
                    """,
                    (label, alpha_model_id, mt5_symbol, timeframe, round(float(weight_pct), 2), alloc, now_iso, sa_id),
                )

    def get_enabled_map(self) -> dict[str, bool]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT sa_id, is_enabled FROM sub_accounts ORDER BY sa_id").fetchall()
            return {str(r["sa_id"]): bool(int(r["is_enabled"])) for r in rows}

    def update_sub_account_telemetry(
        self,
        sa_id: str,
        recommended_lot: float | None = None,
        recommended_sl_risk_usd: float | None = None,
        spread_pts: float | None = None,
        spread_status: str | None = None,
        health_status: str | None = None,
    ) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT recommended_lot, recommended_sl_risk_usd, last_spread_pts, spread_status, health_status FROM sub_accounts WHERE sa_id = ?",
                (sa_id,),
            ).fetchone()
            if row is None:
                return
            sp_val = float(spread_pts) if spread_pts is not None else float(row["last_spread_pts"])
            sp_txt = (
                str(spread_status)
                if spread_status is not None
                else (f"{sp_val:.1f}" if spread_pts is not None and sp_val >= 0 else str(row["spread_status"]))
            )
            conn.execute(
                """
                UPDATE sub_accounts
                SET recommended_lot = ?, recommended_sl_risk_usd = ?, last_spread_pts = ?,
                    spread_status = ?, health_status = ?, updated_at_utc = ?
                WHERE sa_id = ?
                """,
                (
                    float(recommended_lot) if recommended_lot is not None else float(row["recommended_lot"]),
                    float(recommended_sl_risk_usd) if recommended_sl_risk_usd is not None else float(row["recommended_sl_risk_usd"]),
                    sp_val,
                    sp_txt,
                    str(health_status) if health_status is not None else str(row["health_status"]),
                    now_iso,
                    sa_id,
                ),
            )

    def reconcile_with_broker(
        self,
        broker_open_positions: list[dict[str, Any]],
        closed_deal_pnl_by_ticket: dict[int, tuple[float, float]] | None = None,
    ) -> dict[str, int]:
        """Synchronize LIVE_DEMO ledger positions with actual MT5 positions on startup/reconnect."""
        broker_by_ticket = {int(p["ticket"]): p for p in broker_open_positions if int(p.get("magic", 0)) in SUB_ACCOUNT_BY_MAGIC}
        imported = 0
        settled = 0

        open_live = [p for p in self.get_open_positions() if p["exec_mode"] == "LIVE_DEMO"]
        ledger_tickets = {int(p["ticket"]) for p in open_live}

        # 1. Import any live broker position belonging to our magic IDs not yet in ledger
        for tk, bp in broker_by_ticket.items():
            if tk not in ledger_tickets:
                sp = SUB_ACCOUNT_BY_MAGIC[int(bp["magic"])]
                self.record_open_position(
                    ticket=tk,
                    sa_id=sp.sa_id,
                    magic=sp.magic,
                    exec_mode="LIVE_DEMO",
                    mt5_symbol=str(bp["symbol"]),
                    direction=1 if int(bp.get("type", 0)) == 0 else -1,
                    lots=float(bp["volume"]),
                    entry_price=float(bp["price_open"]),
                    sl_price=float(bp.get("sl", 0.0)),
                    tp_price=float(bp.get("tp", 0.0)),
                    sl_risk_usd=float(bp.get("sl_risk_usd", 0.0)),
                )
                imported += 1

        # 2. Settle ledger LIVE_DEMO positions closed on broker while daemon was offline
        deals = closed_deal_pnl_by_ticket or {}
        for lp in open_live:
            tk = int(lp["ticket"])
            if tk not in broker_by_ticket:
                exit_px, pnl_usd = deals.get(tk, (float(lp["current_price"]), float(lp["unrealized_pnl"])))
                self.close_position_in_ledger(tk, exit_price=exit_px, realized_pnl_usd=pnl_usd, close_reason="BROKER_RECONCILED")
                settled += 1

        return {"imported_positions": imported, "settled_positions": settled}

    def get_sub_accounts(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM sub_accounts ORDER BY sa_id").fetchall()
            return [dict(r) for r in rows]

    def get_sub_account(self, sa_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM sub_accounts WHERE sa_id = ?", (sa_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown sub-account {sa_id}")
            return dict(row)

    def get_open_positions(self, mt5_symbol: str | None = None, exec_mode: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM positions WHERE status = 'OPEN'"
        params: list[Any] = []
        if mt5_symbol is not None:
            query += " AND mt5_symbol = ?"
            params.append(mt5_symbol)
        if exec_mode is not None:
            query += " AND exec_mode = ?"
            params.append(exec_mode)
        query += " ORDER BY opened_at_utc DESC"
        with self._lock, self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def log_uzbek_event(self, message_uz: str, level: str = "INFO", sa_id: str | None = None) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_logs (created_at_utc, level, sa_id, message_uz) VALUES (?, ?, ?, ?)",
                (now_iso, level, sa_id, message_uz),
            )

    def get_recent_logs(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY log_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def record_equity_snapshot(self, equity_usd: float, drawdown_pct: float) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO equity_history (recorded_at_utc, equity_usd, drawdown_pct) VALUES (?, ?, ?)",
                (now_iso, round(float(equity_usd), 2), round(float(drawdown_pct), 4)),
            )

    def reset_equity_history_if_untraded(self, new_base_equity_usd: float) -> None:
        """Purge old default-baseline equity points (e.g. $10,000) when syncing real MT5 balance ($25,000) before any trades."""
        with self._lock, self._connect() as conn:
            total_tr = conn.execute("SELECT COALESCE(SUM(total_trades), 0) FROM sub_accounts").fetchone()[0]
            open_cnt = conn.execute("SELECT COUNT(*) FROM positions WHERE status = 'OPEN'").fetchone()[0]
            if int(total_tr) == 0 and int(open_cnt) == 0:
                conn.execute(
                    "DELETE FROM equity_history WHERE ABS(equity_usd - ?) > 1.0",
                    (float(new_base_equity_usd),),
                )

    def get_equity_history(self, limit: int = 300) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM equity_history ORDER BY snap_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def set_daemon_state(self, key: str, payload: dict[str, Any]) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO daemon_state (key, value_json, updated_at_utc) VALUES (?, ?, ?)",
                (key, json.dumps(payload), now_iso),
            )

    def get_daemon_state(self, key: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value_json FROM daemon_state WHERE key = ?", (key,)).fetchone()
            if row is None:
                return dict(default or {})
            return json.loads(row["value_json"])

    def push_command(self, command: str, payload: dict[str, Any] | None = None) -> int:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO operator_commands (command, payload_json, status, created_at_utc) VALUES (?, ?, 'PENDING', ?)",
                (command, json.dumps(payload or {}), now_iso),
            )
            return int(cur.lastrowid)

    def pop_pending_commands(self) -> list[dict[str, Any]]:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM operator_commands WHERE status = 'PENDING' ORDER BY cmd_id ASC"
            ).fetchall()
            out = []
            for r in rows:
                conn.execute(
                    "UPDATE operator_commands SET status = 'PROCESSED', processed_at_utc = ? WHERE cmd_id = ?",
                    (now_iso, int(r["cmd_id"])),
                )
                d = dict(r)
                d["payload"] = json.loads(d["payload_json"])
                out.append(d)
            return out
