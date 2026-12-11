"""Institutional Dark-Theme (`#0B0F19`) Uzbek Operator Control Center (`src/gui/control_center.py`).

Decoupled Architecture:
- Communicates with `src/live/engine_daemon.py` exclusively via WAL SQLite IPC (`data/live_state/quant_ledger.db`).
- If `engine_daemon` is not running yet, spawns it as an independent detached background process in safe `SHADOW` mode
  so closing this GUI window NEVER interrupts live position monitoring or risk guards!
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from live.engine_daemon import seconds_until_next_candle_close
from live.sub_account_ledger import SubAccountLedger

# Institutional Hedge-Fund Dark Palette
BG_MAIN = "#0B0F19"
BG_CARD = "#131A2A"
BG_PANEL = "#172033"
BORDER_SUBTLE = "#24324D"
FG_PRIMARY = "#F1F5F9"
FG_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_GREEN = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"


def _format_mm_ss(seconds: int) -> str:
    s = max(0, int(seconds))
    m, rem = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{rem:02d}" if h > 0 else f"{m:02d}:{rem:02d}"


class OperatorControlCenterApp:
    """Non-blocking Uzbek Hedge-Fund Operator GUI connected via decoupled SQLite IPC."""

    def __init__(self, root: tk.Tk, ledger: SubAccountLedger | None = None, auto_spawn_daemon: bool = True) -> None:
        self.root = root
        self.ledger = ledger or SubAccountLedger()
        self.root.title("NSO QUANT ALPHA — INSTITUTSIONAL BOSHQARUV MARKAZI (STAGE 4)")
        self.root.geometry("1460x900")
        self.root.minsize(1240, 780)
        self.root.configure(bg=BG_MAIN)

        self._auto_spawn_daemon = bool(auto_spawn_daemon)
        self._last_spawn_attempt_mono = 0.0
        self._controls_synced_once = False
        self._configure_ttk_styles()
        self._build_layout()

        if self._auto_spawn_daemon:
            self._ensure_headless_daemon_running()

        self._refresh_ui_non_blocking()

    def _ensure_headless_daemon_running(self) -> None:
        """Spawn detached headless daemon in safe SHADOW mode if telemetry is stale (>15s), absent, or pre-4.1 version."""
        tel = self.ledger.get_daemon_state("telemetry", {})
        upd = tel.get("updated_at_utc")
        has_stage41_schema = isinstance(tel.get("gpu"), dict) and ("capital_mode" in tel)
        is_alive = False
        if upd:
            try:
                dt_upd = dt.datetime.fromisoformat(str(upd))
                age = (dt.datetime.now(dt.timezone.utc) - dt_upd).total_seconds()
                if age < 15.0 and not has_stage41_schema:
                    self.ledger.push_command("SHUTDOWN_DAEMON")
                is_alive = (age < 15.0) and has_stage41_schema
            except Exception:
                is_alive = False

        if not is_alive:
            import time as _time
            if (_time.monotonic() - self._last_spawn_attempt_mono) < 12.0:
                return
            self._last_spawn_attempt_mono = _time.monotonic()
            py_exe = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
            exe = str(py_exe if py_exe.exists() else sys.executable)
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC_DIR)
            subprocess.Popen(
                [exe, "-m", "live.engine_daemon", "--mode", "SHADOW", "--portfolio", "PORTFOLIO_A"],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            self.ledger.log_uzbek_event(
                "Mustaqil fon dvigateli (engine_daemon) xavfsiz SHADOW MODE rejimida ishga tushirildi.", "INFO"
            )

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Dark.TFrame", background=BG_MAIN)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure(
            "Matrix.Treeview",
            background=BG_CARD,
            fieldbackground=BG_CARD,
            foreground=FG_PRIMARY,
            rowheight=27,
            borderwidth=0,
            font=("Consolas", 9),
        )
        style.configure(
            "Matrix.Treeview.Heading",
            background=BG_PANEL,
            foreground=ACCENT_CYAN,
            font=("Segoe UI", 9, "bold"),
            borderwidth=1,
        )
        style.map("Matrix.Treeview", background=[("selected", "#1E3A5F")], foreground=[("selected", "#FFFFFF")])
        style.configure(
            "Exposure.Horizontal.TProgressbar",
            troughcolor=BG_MAIN,
            background=ACCENT_GREEN,
            bordercolor=BORDER_SUBTLE,
            lightcolor=ACCENT_GREEN,
            darkcolor=ACCENT_GREEN,
        )

    def _build_layout(self) -> None:
        # 1. Header Telemetry Bar
        hdr = tk.Frame(self.root, bg=BG_PANEL, padx=14, pady=8, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        hdr.pack(fill=tk.X, padx=10, pady=(8, 4))

        self.lbl_mt5_status = tk.Label(
            hdr, text="MT5: TEKSHIRILMOQDA...", bg=BG_PANEL, fg=ACCENT_AMBER, font=("Segoe UI", 10, "bold")
        )
        self.lbl_mt5_status.pack(side=tk.LEFT, padx=(0, 18))

        self.lbl_engine_badge = tk.Label(
            hdr, text="DVIGATEL: SHADOW REJIMI", bg="#1E293B", fg=ACCENT_CYAN, font=("Segoe UI", 10, "bold"), padx=10, pady=2
        )
        self.lbl_engine_badge.pack(side=tk.LEFT, padx=8)

        self.lbl_gpu_badge = tk.Label(
            hdr,
            text="GPU: CUDA TEKSHIRILMOQDA...",
            bg="#0F2922",
            fg=ACCENT_GREEN,
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=2,
        )
        self.lbl_gpu_badge.pack(side=tk.LEFT, padx=8)

        self.lbl_clocks = tk.Label(
            hdr, text="UTC: --:--:-- | Toshkent: --:--:--", bg=BG_PANEL, fg=FG_MUTED, font=("Consolas", 10, "bold")
        )
        self.lbl_clocks.pack(side=tk.RIGHT)

        # 6 KPI Cards Row
        kpi_row = tk.Frame(self.root, bg=BG_MAIN)
        kpi_row.pack(fill=tk.X, padx=10, pady=4)
        self.kpi_vars: dict[str, tk.Label] = {}
        kpi_defs = [
            ("balance", "BALANS ($)"),
            ("equity", "EQUITY ($)"),
            ("daily_pnl", "KUNLIK PnL ($ / %)"),
            ("open_pnl", "OCHIQ FOYDA/ZARAR ($)"),
            ("dd", "PORTFEL DRAWDOWN (%)"),
            ("slippage", "O'RTACHA SLIPPAGE (pts)"),
        ]
        for idx, (key, title) in enumerate(kpi_defs):
            kpi_row.columnconfigure(idx, weight=1)
            card = tk.Frame(kpi_row, bg=BG_CARD, padx=12, pady=8, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=4)
            tk.Label(card, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
            val_lbl = tk.Label(card, text="--", bg=BG_CARD, fg=FG_PRIMARY, font=("Consolas", 13, "bold"))
            val_lbl.pack(anchor="w", pady=(3, 0))
            self.kpi_vars[key] = val_lbl

        # 1B. Live GPU CUDA Monte-Carlo & Cross-Asset Regime Strip
        gpu_bar = tk.Frame(self.root, bg=BG_PANEL, padx=12, pady=5, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        gpu_bar.pack(fill=tk.X, padx=10, pady=2)
        self.lbl_gpu_analytics = tk.Label(
            gpu_bar,
            text="GPU DOIMIY TAHLIL (16,384 Monte-Carlo Yo'lak): Yuklanmoqda...",
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            font=("Consolas", 9, "bold"),
        )
        self.lbl_gpu_analytics.pack(side=tk.LEFT)
        tk.Button(
            gpu_bar,
            text="MT5 Balansni Sinxronlash",
            command=self._on_sync_mt5_balance,
            bg="#1E293B",
            fg=ACCENT_CYAN,
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=1,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # 2. Control & Risk Deck
        deck = tk.Frame(self.root, bg=BG_CARD, padx=12, pady=8, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        deck.pack(fill=tk.X, padx=10, pady=4)

        self.btn_start_pause = tk.Button(
            deck,
            text="PAUZA / DAVOM ETTIRISH",
            command=self._on_toggle_pause,
            bg=ACCENT_GREEN,
            fg="#05130D",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.btn_start_pause.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(deck, text="Portfel:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.cmb_portfolio = ttk.Combobox(
            deck,
            values=[
                "PORTFOLIO_A (Oltin Ansambli)",
                "PORTFOLIO_B (Multi-Asset Core-5)",
                "CUSTOM (Tanlangan Modellar 100%)",
            ],
            state="readonly",
            width=28,
        )
        self.cmb_portfolio.current(0)
        self.cmb_portfolio.bind("<<ComboboxSelected>>", self._on_portfolio_changed)
        self.cmb_portfolio.pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(deck, text="Kapital Bazasi:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.cmb_capital = ttk.Combobox(
            deck,
            values=[
                "MT5 To'liq Balans ($25,000)",
                "$10,000 (Real Kapital Simulyatsiyasi)",
            ],
            state="readonly",
            width=29,
        )
        self.cmb_capital.current(0)
        self.cmb_capital.bind("<<ComboboxSelected>>", self._on_capital_mode_changed)
        self.cmb_capital.pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(deck, text="Ijro:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.cmb_mode = ttk.Combobox(
            deck,
            values=[
                "SHADOW (Virtual sinov)",
                "LIVE_DEMO (Exness Demo)",
            ],
            state="readonly",
            width=22,
        )
        self.cmb_mode.current(0)
        self.cmb_mode.bind("<<ComboboxSelected>>", self._on_mode_changed)
        self.cmb_mode.pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(deck, text="Risk:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.cmb_risk = ttk.Combobox(deck, values=["0.25x", "0.50x", "1.00x", "1.50x"], state="readonly", width=6)
        self.cmb_risk.current(2)
        self.cmb_risk.bind("<<ComboboxSelected>>", self._on_risk_changed)
        self.cmb_risk.pack(side=tk.LEFT, padx=(4, 10))

        # XAUUSDr Gross Exposure Progress Bar
        tk.Label(deck, text="XAU Exp:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.pb_gold_exp = ttk.Progressbar(
            deck, style="Exposure.Horizontal.TProgressbar", orient=tk.HORIZONTAL, length=95, mode="determinate", maximum=100.0
        )
        self.pb_gold_exp.pack(side=tk.LEFT, padx=4)
        self.lbl_gold_exp = tk.Label(deck, text="0.0% / Limit", bg=BG_CARD, fg=FG_PRIMARY, font=("Consolas", 8))
        self.lbl_gold_exp.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_kill = tk.Button(
            deck,
            text="FAVQULODDA KILL-SWITCH",
            command=self._on_emergency_kill_switch,
            bg=ACCENT_RED,
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
        )
        self.btn_kill.pack(side=tk.RIGHT)

        # 3. Sub-Account & Models Matrix (SA_01 .. SA_05) with Direct ON/OFF Toggles & SL Risk ($)
        sa_frame = tk.Frame(self.root, bg=BG_CARD, padx=8, pady=6, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        sa_frame.pack(fill=tk.X, padx=10, pady=4)

        sa_top = tk.Frame(sa_frame, bg=BG_CARD)
        sa_top.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            sa_top,
            text="SUB-ACCOUNT VA MODELLAR MATRITSASI ('Faol' ustuni yoki checkbox orqali ON/OFF -> 100% Normallashtirish)",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        chk_bar = tk.Frame(sa_top, bg=BG_CARD)
        chk_bar.pack(side=tk.RIGHT)
        self.sa_check_vars: dict[str, tk.BooleanVar] = {}
        for sid in ("SA_01", "SA_02", "SA_03", "SA_04", "SA_05"):
            var = tk.BooleanVar(value=True)
            self.sa_check_vars[sid] = var
            cb = tk.Checkbutton(
                chk_bar,
                text=sid,
                variable=var,
                command=lambda s=sid: self._on_checkbox_toggle_sa(s),
                bg=BG_CARD,
                fg=FG_PRIMARY,
                selectcolor=BG_PANEL,
                activebackground=BG_CARD,
                activeforeground=ACCENT_GREEN,
                font=("Consolas", 8, "bold"),
                cursor="hand2",
            )
            cb.pack(side=tk.LEFT, padx=4)

        sa_cols = ("enabled", "sa_id", "model", "asset", "weight", "equity", "dd", "state", "timer", "lot", "sl_risk", "spread", "health")
        self.tree_sa = ttk.Treeview(sa_frame, columns=sa_cols, show="headings", height=5, style="Matrix.Treeview")
        headers_sa = {
            "enabled": ("Faol", 68),
            "sa_id": ("Sub-Account", 92),
            "model": ("Model", 148),
            "asset": ("Aktiv (TF)", 106),
            "weight": ("Vazn (%)", 75),
            "equity": ("Sub-Equity ($)", 110),
            "dd": ("Sub-DD (%)", 82),
            "state": ("Holati", 95),
            "timer": ("Keyingi Sham", 92),
            "lot": ("HAR-RV Lot", 85),
            "sl_risk": ("SL Risk ($)", 90),
            "spread": ("Spred (pt)", 92),
            "health": ("Model Sog'lig'i", 115),
        }
        for c_id, (txt, w) in headers_sa.items():
            self.tree_sa.heading(c_id, text=txt)
            self.tree_sa.column(c_id, width=w, anchor=tk.CENTER)
        self.tree_sa.bind("<ButtonRelease-1>", self._on_tree_sa_clicked)
        self.tree_sa.pack(fill=tk.X)

        # 4. Middle Split: Open Positions Table (Left) + Live Equity/Drawdown Matplotlib Chart (Right)
        mid = tk.Frame(self.root, bg=BG_MAIN)
        mid.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        mid.columnconfigure(0, weight=5)
        mid.columnconfigure(1, weight=6)
        mid.rowconfigure(0, weight=1)

        pos_frame = tk.Frame(mid, bg=BG_CARD, padx=8, pady=6, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        pos_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

        pos_hdr = tk.Frame(pos_frame, bg=BG_CARD)
        pos_hdr.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            pos_hdr, text="FAOL POZITSIYALAR (SHADOW / LIVE DEMO)", bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT)
        tk.Button(
            pos_hdr,
            text="Tanlangan Bitimni Yopish",
            command=self._on_close_selected_position,
            bg="#334155",
            fg=FG_PRIMARY,
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=2,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        p_cols = ("ticket", "sa_id", "asset", "dir", "lot", "entry", "sl", "tp", "pnl")
        self.tree_pos = ttk.Treeview(pos_frame, columns=p_cols, show="headings", height=7, style="Matrix.Treeview")
        p_headers = {
            "ticket": ("Ticket", 85),
            "sa_id": ("Sub-Acc", 65),
            "asset": ("Aktiv", 75),
            "dir": ("Yo'nalish", 68),
            "lot": ("Lot", 55),
            "entry": ("Kirish", 78),
            "sl": ("SL", 78),
            "tp": ("TP", 78),
            "pnl": ("Joriy PnL ($)", 92),
        }
        for c_id, (txt, w) in p_headers.items():
            self.tree_pos.heading(c_id, text=txt)
            self.tree_pos.column(c_id, width=w, anchor=tk.CENTER)
        self.tree_pos.pack(fill=tk.BOTH, expand=True)

        chart_frame = tk.Frame(mid, bg=BG_CARD, padx=6, pady=6, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        chart_frame.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.fig = Figure(figsize=(6.2, 2.7), dpi=100, facecolor=BG_CARD)
        self.ax_eq = self.fig.add_subplot(211, facecolor=BG_MAIN)
        self.ax_dd = self.fig.add_subplot(212, facecolor=BG_MAIN)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 5. Human-Readable Uzbek Live Audit Log
        log_frame = tk.Frame(self.root, bg=BG_CARD, padx=8, pady=6, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        log_frame.pack(fill=tk.X, padx=10, pady=(4, 8))
        tk.Label(
            log_frame, text="JONLI AUDIT JURNALI (O'ZBEK TILIDA HODISALAR OQIMI)", bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(0, 3))
        self.txt_log = tk.Text(
            log_frame, height=6, bg=BG_MAIN, fg="#E2E8F0", font=("Consolas", 9), relief=tk.FLAT, state=tk.DISABLED
        )
        self.txt_log.pack(fill=tk.X)

    # --- Operator Actions (Non-Blocking IPC Commands) ---
    def _on_toggle_pause(self) -> None:
        tel = self.ledger.get_daemon_state("telemetry", {})
        cur_paused = bool(tel.get("paused", False))
        if tel.get("kill_switch_blocked"):
            if messagebox.askyesno("Kill-Switch Qulfi", "Kill-Switch blokini yechib PAUZA rejimiga qaytarilsinmi?"):
                self.ledger.push_command("RESET_KILL_SWITCH")
            return
        self.ledger.push_command("SET_PAUSED", {"paused": not cur_paused})

    def _on_portfolio_changed(self, _event: Any = None) -> None:
        sel = self.cmb_portfolio.get()
        if "PORTFOLIO_A" in sel:
            p_code = "PORTFOLIO_A"
        elif "PORTFOLIO_B" in sel:
            p_code = "PORTFOLIO_B"
        else:
            p_code = "CUSTOM"
        self.ledger.push_command("SET_PORTFOLIO", {"portfolio": p_code})

    def _on_capital_mode_changed(self, _event: Any = None) -> None:
        sel = self.cmb_capital.get()
        cm_code = "FIXED_10K" if "10,000" in sel else "MT5_FULL"
        self.ledger.push_command("SET_CAPITAL_MODE", {"capital_mode": cm_code})

    def _on_checkbox_toggle_sa(self, sa_id: str) -> None:
        new_state = bool(self.sa_check_vars[sa_id].get())
        self.cmb_portfolio.current(2)  # CUSTOM (Tanlangan Modellar 100%)
        self.ledger.push_command("TOGGLE_SUB_ACCOUNT", {"sa_id": sa_id, "enabled": new_state})

    def _on_tree_sa_clicked(self, event: Any) -> None:
        col = self.tree_sa.identify_column(event.x)
        row_id = self.tree_sa.identify_row(event.y)
        if col == "#1" and row_id:
            vals = self.tree_sa.item(row_id, "values")
            if len(vals) >= 2:
                sa_token = str(vals[1]).split(" ")[0].strip()
                if sa_token in self.sa_check_vars:
                    flipped = not bool(self.sa_check_vars[sa_token].get())
                    self.sa_check_vars[sa_token].set(flipped)
                    self.cmb_portfolio.current(2)
                    self.ledger.push_command("TOGGLE_SUB_ACCOUNT", {"sa_id": sa_token, "enabled": flipped})

    def _on_mode_changed(self, _event: Any = None) -> None:
        sel = self.cmb_mode.get()
        mode_code = "SHADOW" if "SHADOW" in sel else "LIVE_DEMO"
        if mode_code == "LIVE_DEMO":
            ok = messagebox.askyesno(
                "LIVE DEMO Rejimiga O'tishni Tasdiqlang",
                "Diqqat! Tizim Exness DEMO hisobiga haqiqiy demo savdo orderlarini yuborishni boshlaydi "
                "(REAL hisoblar qat'iy bloklangan). Davom etasizmi?",
            )
            if not ok:
                self.cmb_mode.current(0)
                return
        self.ledger.push_command("SET_EXEC_MODE", {"exec_mode": mode_code})

    def _on_risk_changed(self, _event: Any = None) -> None:
        val = float(self.cmb_risk.get().replace("x", ""))
        self.ledger.push_command("SET_RISK_MULT", {"risk_multiplier": val})

    def _on_sync_mt5_balance(self) -> None:
        self.ledger.push_command("SYNC_MT5_CAPITAL")

    def _on_close_selected_position(self) -> None:
        sel = self.tree_pos.selection()
        if not sel:
            messagebox.showinfo("Pozitsiya tanlanmagan", "Yopish uchun jadvaldan ochiq pozitsiyani tanlang.")
            return
        vals = self.tree_pos.item(sel[0], "values")
        ticket = int(vals[0])
        if messagebox.askyesno("Bitimni Yopish", f"Order #{ticket} zudlik bilan yopilsinmi?"):
            self.ledger.push_command("CLOSE_TICKET", {"ticket": ticket})

    def _on_emergency_kill_switch(self) -> None:
        ok = messagebox.askyesno(
            "FAVQULODDA KILL-SWITCH TASDIG'I",
            "BARCHA OCHIQ POZITSIYALAR ZUDLIK BILAN YOPILSIN VA ROBOT BLOKLANSINMI?",
            icon="warning",
        )
        if ok:
            self.ledger.push_command("EMERGENCY_KILL_SWITCH")

    # --- Periodic Non-Blocking UI Refresh ---
    def _refresh_ui_non_blocking(self) -> None:
        now_utc = dt.datetime.now(dt.timezone.utc)
        now_tash = now_utc + dt.timedelta(hours=5)
        self.lbl_clocks.configure(
            text=f"UTC: {now_utc.strftime('%H:%M:%S')}  |  Toshkent: {now_tash.strftime('%H:%M:%S')}"
        )

        tel = self.ledger.get_daemon_state("telemetry", {})
        if self._auto_spawn_daemon:
            self._ensure_headless_daemon_running()
        connected = bool(tel.get("connected", False))
        self.lbl_mt5_status.configure(
            text=str(tel.get("mt5_status", "UZILGAN")),
            fg=ACCENT_GREEN if connected else ACCENT_RED,
        )

        eng_st = str(tel.get("engine_state", "SHADOW REJIMI"))
        st_color = (
            ACCENT_RED
            if "KILL" in eng_st
            else (ACCENT_AMBER if "PAUZA" in eng_st else (ACCENT_CYAN if "SHADOW" in eng_st else ACCENT_GREEN))
        )
        self.lbl_engine_badge.configure(text=f"DVIGATEL: {eng_st}", fg=st_color)
        self.btn_start_pause.configure(
            text="START (DAVOM ETTIRISH)" if tel.get("paused") else "PAUZA QILISH",
            bg=ACCENT_AMBER if tel.get("paused") else ACCENT_GREEN,
        )

        # Sync dropdown controls with live daemon state
        if tel:
            p_str = str(tel.get("portfolio", "PORTFOLIO_A"))
            p_idx = 0 if p_str == "PORTFOLIO_A" else (1 if p_str == "PORTFOLIO_B" else 2)
            if not self._controls_synced_once or p_str == "CUSTOM":
                self.cmb_portfolio.current(p_idx)
            if not self._controls_synced_once:
                self._controls_synced_once = True
                self.cmb_capital.current(1 if str(tel.get("capital_mode", "MT5_FULL")) == "FIXED_10K" else 0)
                self.cmb_mode.current(1 if str(tel.get("exec_mode", "SHADOW")) == "LIVE_DEMO" else 0)
                rm_map = {0.25: 0, 0.50: 1, 1.00: 2, 1.50: 3}
                self.cmb_risk.current(rm_map.get(round(float(tel.get("risk_multiplier", 1.0)), 2), 2))
            mt5_raw_bal = float(tel.get("mt5_raw_balance_usd", 25_000.0))
            if mt5_raw_bal > 0:
                self.cmb_capital.configure(
                    values=[
                        f"MT5 To'liq Balans (${mt5_raw_bal:,.0f})",
                        "$10,000 (Real Kapital Simulyatsiyasi)",
                    ]
                )

        # GPU CUDA Telemetry Update
        gpu_info = tel.get("gpu", {}) if isinstance(tel.get("gpu"), dict) else {}
        if gpu_info:
            cuda_ok = bool(gpu_info.get("cuda_active", False))
            dev_short = str(gpu_info.get("device_name", "GPU")).replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
            comp_ms = float(gpu_info.get("compute_ms", 0.0))
            vram_mb = float(gpu_info.get("vram_used_mb", 0.0))
            self.lbl_gpu_badge.configure(
                text=f"GPU: {dev_short} ({'CUDA FAOL' if cuda_ok else 'CPU'} | {comp_ms:.1f}ms | {vram_mb:.0f}MB)",
                fg=ACCENT_GREEN if cuda_ok else ACCENT_AMBER,
            )
            reg_uz = str(gpu_info.get("market_regime_uz", "NORMAL"))
            reg_fg = ACCENT_RED if "EKSTREMAL" in reg_uz else (ACCENT_AMBER if "YUQORI" in reg_uz else ACCENT_CYAN)
            cvar_thr = float(gpu_info.get("cvar_throttle_mult", 1.0)) * 100.0
            of_cnt = len(tel.get("orderflow_sleeves", []) or [])
            self.lbl_gpu_analytics.configure(
                text=(
                    f"GPU 16,384-MC RISK (24s):  VaR(99%): {float(gpu_info.get('var_99_pct', 0.0)):.2f}%  |  "
                    f"CVaR(99%): -${float(gpu_info.get('cvar_99_usd', 0.0)):,.2f} (-{float(gpu_info.get('cvar_99_pct', 0.0)):.2f}%)  |  "
                    f"CVaR Throttle: {cvar_thr:.0f}%  |  Bozor: {reg_uz}  |  BTC OF Sleeves: {of_cnt}"
                ),
                fg=reg_fg,
            )

        # KPI Cards
        bal = float(tel.get("balance_usd", 25_000.0))
        eq = float(tel.get("equity_usd", 25_000.0))
        dpnl = float(tel.get("daily_pnl_usd", 0.0))
        dpct = float(tel.get("daily_pnl_pct", 0.0))
        opnl = float(tel.get("open_pnl_usd", 0.0))
        dd = float(tel.get("portfolio_dd_pct", 0.0))
        slip = float(tel.get("avg_slippage_pts", 0.0))

        self.kpi_vars["balance"].configure(text=f"${bal:,.2f}")
        self.kpi_vars["equity"].configure(text=f"${eq:,.2f}")
        self.kpi_vars["daily_pnl"].configure(
            text=f"{dpnl:+,.2f}$ ({dpct:+.2f}%)", fg=ACCENT_GREEN if dpnl >= 0 else ACCENT_RED
        )
        self.kpi_vars["open_pnl"].configure(
            text=f"{opnl:+,.2f}$", fg=ACCENT_GREEN if opnl >= 0 else ACCENT_RED
        )
        self.kpi_vars["dd"].configure(text=f"{dd:.2f}%", fg=ACCENT_RED if dd >= 3.0 else FG_PRIMARY)
        self.kpi_vars["slippage"].configure(text=f"{slip:.2f} pt")

        # Gold Exposure Progress Bar
        g_pct = float(tel.get("gold_exposure_ratio_pct", 0.0))
        g_usd = float(tel.get("gold_exposure_usd", 0.0))
        g_cap = float(tel.get("gold_exposure_cap_usd", 150.0))
        self.pb_gold_exp["value"] = min(100.0, g_pct)
        self.lbl_gold_exp.configure(text=f"${g_usd:.0f}/${g_cap:.0f} ({g_pct:.0f}%)")

        # Sub-Account Matrix
        for item in self.tree_sa.get_children():
            self.tree_sa.delete(item)
        timers = tel.get("candle_timers_sec", {})
        for sa in self.ledger.get_sub_accounts():
            sid = str(sa["sa_id"])
            is_en = bool(int(sa.get("is_enabled", 1))) and float(sa.get("weight_pct", 0.0)) > 0.0
            if sid in self.sa_check_vars:
                self.sa_check_vars[sid].set(is_en)
            rem_sec = int(timers.get(sid, seconds_until_next_candle_close(str(sa["timeframe"]), now_utc)))
            sl_risk_val = float(sa.get("recommended_sl_risk_usd", 0.0))
            sp_stat = str(sa.get("spread_status", "")).strip()
            if not sp_stat:
                sp_num = float(sa.get("last_spread_pts", 0.0))
                sp_stat = "STALE_QUOTE" if sp_num < 0 else f"{sp_num:.1f}"
            self.tree_sa.insert(
                "",
                tk.END,
                values=(
                    "[✓] ON" if is_en else "[  ] OFF",
                    f"{sid} (#{sa['magic']})",
                    sa["label"],
                    f"{sa['mt5_symbol']} ({sa['timeframe']})",
                    f"{float(sa['weight_pct']):.1f}%",
                    f"${float(sa['virtual_equity']):,.2f}",
                    f"{float(sa['drawdown_pct']):.2f}%",
                    sa["position_state"] if is_en else "O'CHIRILGAN",
                    _format_mm_ss(rem_sec),
                    f"{float(sa['recommended_lot']):.2f}" if is_en else "0.00",
                    f"${sl_risk_val:,.2f}" if is_en else "$0.00",
                    sp_stat,
                    sa["health_status"],
                ),
            )

        # Open Positions Table
        cur_mode = str(tel.get("exec_mode", "SHADOW"))
        for item in self.tree_pos.get_children():
            self.tree_pos.delete(item)
        for p in self.ledger.get_open_positions(exec_mode=cur_mode):
            self.tree_pos.insert(
                "",
                tk.END,
                values=(
                    p["ticket"],
                    p["sa_id"],
                    p["mt5_symbol"],
                    "BUY" if int(p["direction"]) > 0 else "SELL",
                    f"{float(p['lots']):.2f}",
                    f"{float(p['entry_price']):.3f}",
                    f"{float(p['sl_price']):.3f}",
                    f"{float(p['tp_price']):.3f}",
                    f"{float(p['unrealized_pnl']):+,.2f}$",
                ),
            )

        # Live Equity & Drawdown Chart
        hist = self.ledger.get_equity_history(limit=150)
        self.ax_eq.clear()
        self.ax_dd.clear()
        self.ax_eq.set_facecolor(BG_MAIN)
        self.ax_dd.set_facecolor(BG_MAIN)
        if hist:
            eq_arr = np.array([float(h["equity_usd"]) for h in hist], dtype=np.float64)
            dd_arr = -np.array([float(h["drawdown_pct"]) for h in hist], dtype=np.float64)
            xs = np.arange(len(eq_arr))
            self.ax_eq.plot(xs, eq_arr, color=ACCENT_CYAN, linewidth=1.6)
            self.ax_dd.fill_between(xs, dd_arr, 0.0, color=ACCENT_RED, alpha=0.35)
            self.ax_dd.plot(xs, dd_arr, color=ACCENT_RED, linewidth=1.1)
        self.ax_eq.set_title("Jonli Equity Curve ($)", color=FG_PRIMARY, fontsize=8.5, pad=3)
        self.ax_dd.set_title("Portfel Drawdown (%)", color=FG_MUTED, fontsize=8, pad=2)
        for ax in (self.ax_eq, self.ax_dd):
            ax.tick_params(colors=FG_MUTED, labelsize=7.5)
            ax.grid(True, color=BORDER_SUBTLE, linewidth=0.5, alpha=0.5)
        self.fig.tight_layout(pad=0.7)
        self.canvas.draw_idle()

        # Uzbek Audit Log Stream
        logs = self.ledger.get_recent_logs(limit=40)
        log_text = "\n".join(str(r["message_uz"]) for r in logs)
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.insert(tk.END, log_text)
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

        self.root.after(2000, self._refresh_ui_non_blocking)


def main() -> None:
    root = tk.Tk()
    OperatorControlCenterApp(root, auto_spawn_daemon=True)
    root.mainloop()


if __name__ == "__main__":
    main()
