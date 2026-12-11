# NSO Project — Institutional Quantitative Alpha & Order Flow Research Factory

Production-grade quantitative research, statistical overfitting audit, live multi-strategy execution engine, and high-frequency order flow data infrastructure built in Python (`Numba` + `Polars` + `PyTorch CUDA`).

---

## 1. Repository Architecture

```text
NSO_project/
├── src/
│   ├── market_data_factory/     # Stage 0: Exness MT5 tick & bar ingestion, quality gate & cost verification
│   ├── engine/                  # Stage 1 (Carbon): Causal backtest, cost/slippage, HAR-RV risk & Purged WFA
│   ├── models/                  # Stage 2 (Hydrogen): 20 mathematical quant models (MODEL_01 .. MODEL_20)
│   ├── validation/              # Stage 1 & 3: Anti-Leakage Gate + DSR, CSCV/PBO, White Reality Check & FDR
│   ├── cli/                     # Single-model & batch validation CLI entry points
│   ├── live/                    # Stage 4/4.1: MT5 DEMO-locked gateway, SQLite sub-accounts, TCA & CUDA VaR/CVaR
│   └── gui/                     # Stage 4/4.1: Decoupled dark-theme Operator Control Center (Tkinter + Matplotlib)
├── btc_alpha_factory/           # Crypto Perpetuals Factory: Binance UM aggTrades -> Polars Streaming Order Flow
│   ├── src/                     # Async downloader, Polars ZSTD processor, 18 microstructure features & CUDA loader
│   ├── docs/                    # Canonical 38-column Feature Dictionary & Milestone 00 Data Semantics Audit
│   └── project_state/           # Crash-safe autonomous checkpoint & forensic resume state machine
├── docs/                        # 20-Model Mathematical Catalog & Live Production Roadmap
├── reports/                     # Stage 3 & 4 Statistical Audits, Master Matrix & 300-DPI OOS Heatmaps
├── scripts/                     # Statistical audit, portfolio synergy & live MT5 dry-run diagnostics
├── tests/                       # 53 unit, anti-leakage & Stage 4.1 production guard tests
└── launch_control_center.bat    # One-click launcher (starts safely in SHADOW paper-execution mode)
```

---

## 2. Core Quantitative Capabilities

1. **Strict Causality & Anti-Leakage Enforcement (`tests/anti_leakage/`):**
   - Signals evaluated strictly at `Close(t)` and routed at `Open(t+1)`.
   - Automated perturbation gates block future shifts, centered windows, full-sample normalization, and WFA partition leakage before any backtest executes.
2. **Verified Institutional Transaction Cost Accounting (`src/engine/cost_engine.py`):**
   - Exness Raw Spread real Bid/Ask ticks, `$7.00/lot` round-turn FX/Metals commission (`$0.00` Indices/Oil), historical overnight + Wednesday `3x` swaps, and `0 / 1 / 2`-tick adverse slippage stress testing.
3. **Multiple-Testing & Overfitting Audit (`src/validation/multiple_testing.py`):**
   - `266` experiments audited via **Deflated Sharpe Ratio (DSR)**, **CSCV Probability of Backtest Overfitting (PBO)**, **White's Reality Check**, and **Benjamini-Hochberg FDR**.
4. **Hedge-Fund Live Execution & CUDA Risk Scanner (`src/live/` & `src/gui/`):**
   - Hard `ACCOUNT_TRADE_MODE_DEMO` security lock (`SecurityViolationError` blocks real accounts), SQLite WAL virtual sub-accounts (`SA_01 .. SA_05`) with `magic + bar_close_utc` idempotency, `MODEL_20` Yang-Zhang HAR-RV target-volatility sizing, `2.0%` hard per-trade dollar SL risk cap, `60s` `STALE_QUOTE` guard, and real-time **16,384-path PyTorch CUDA Student-t Monte-Carlo VaR/CVaR** telemetry.
5. **BTC Perpetual Order Flow Pipeline (`btc_alpha_factory/`):**
   - Zero-Pandas **Polars streaming** ingestion of tick-level `BTCUSDT` `aggTrades` from `data.binance.vision` into ZSTD Parquet bars (`1m..1d`) with Taker Delta, CVD, Whale Volume (`>= $100k`), Absorption, VPIN-proxy, and `float32` CUDA tensor windowing.

---

## 3. Quick Start & Verification

```powershell
# 1. Create virtual environment and install dependencies
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt

# 2. Run full unit, anti-leakage & production test suites
.\venv\Scripts\pytest.exe -q
.\venv\Scripts\pytest.exe btc_alpha_factory\tests -q

# 3. Launch Operator Control Center (defaults to safe SHADOW paper mode)
.\launch_control_center.bat

# 4. Build & verify BTCUSDT Order Flow Parquet + CUDA tensors
.\venv\Scripts\python.exe btc_alpha_factory\main.py build --start 2025-12-01 --end 2025-12-07 --timeframes 1m,5m,15m,1h
.\venv\Scripts\python.exe btc_alpha_factory\scripts\verify_data.py --timeframe 1m
```

> **Data Policy:** Raw tick archives (`*.zip`), multi-GB Parquet datasets (`*.parquet`), and runtime SQLite ledgers (`*.db`) are intentionally excluded via `.gitignore` and generated locally via the deterministic factory pipelines.
