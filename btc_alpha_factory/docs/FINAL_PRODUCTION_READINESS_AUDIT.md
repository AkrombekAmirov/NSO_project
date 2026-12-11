# FINAL PRODUCTION-READINESS AUDIT — UNIFIED NSO QUANT ALPHA & BTC ORDER FLOW SYSTEM

**Audit Date (UTC):** `2026-12-11`  
**Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4,096 MiB VRAM, CUDA `12.6`, PyTorch `2.14.1+cu126`, XGBoost `3.2.0`)  
**Dataset:** Contiguous `BTCUSDT` Perpetual Futures (`2025-12-01` -> `2026-12-09`, `538,533` 1m bars; `5m=107,707`, `15m=35,903`, `30m=17,952`, `1h=8,976`)  
**Contract Status:** `CONTRACT_VALID (schema=2.0.0, promoted_sleeves=0)`  
**System Verdict:** `PRODUCTION_SHADOW_READY` (MT5 Core-5 `SA_01..SA_05` active in `SHADOW` with 4-Asset CUDA CVaR Throttle; BTC Order Flow sleeves safely quarantined at `0` promoted until maker/fee-rebate or higher-horizon alpha passes all 8 OOS gates)

---

## 1. Phase A & Phase C Forensic Defects Found & Fixed

| # | Module | Defect Discovered | Surgical Fix Applied |
|---|---|---|---|
| 1 | `btc_alpha_factory/src/validation/` & `main.py` | `MILESTONE_03` statistical gates (`gates.py`), atomic SHA-256 publisher (`artifact_exporter.py`), `research-run`, and `validate-contract` CLI commands were missing after jumping from `MILESTONE_02` to `MILESTONE_04`. | Implemented `gates.py`, `artifact_exporter.py`, `research_runner.py`, `test_statistical_gates_and_contract.py` (`3/3 PASSED`), and wired `research-run` + `validate-contract` into `btc_alpha_factory/main.py`. |
| 2 | `src/live/sub_account_ledger.py` | SQLite WAL connections lacked `PRAGMA busy_timeout=15000;` risking transient `database is locked` errors under concurrent daemon + GUI polling. | Added `conn.execute("PRAGMA busy_timeout=15000;")` inside `_connect()` (pre-edit backup saved). |
| 3 | `src/live/crypto_market_feed.py` | Running `python -m src.live.engine_daemon` triggered `ModuleNotFoundError: No module named 'src.features'` because `sys.modules["src"]` was already bound to root `NSO_project/src/`. | Replaced ambiguous `from src.features import ...` with deterministic `importlib.util.spec_from_file_location` loading `btc_alpha_factory/src/features.py` directly. |
| 4 | `btc_alpha_factory/src/validation/research_runner.py` | Initial signal threshold grid `(0.65, 1.00, 1.35)` exceeded the `tanh`-bounded `(-1, +1)` regime-gated score domain; `torch.cuda.reset_peak_memory_stats(dev_t)` failed prior to CUDA context initialization. | Calibrated threshold grid to `(0.15, 0.25, 0.40)` (zero relaxation of any OOS statistical gate) and moved `torch.cuda.reset_peak_memory_stats()` after GPU bundle load. |

---

## 2. Real CUDA GPU Alpha Discovery — Complete Honest OOS Audit Table

**Protocol:** 5-fold Purged & Embargoed Walk-Forward (`min_train_fraction=0.40`, `purge + max(24, ceil(0.01*N))`), strictly IS-fitted 4-state Hamilton HMM + native XGBoost Meta-Labeler + Platt calibration, `open[t+1]` execution, worst-case SL-first intrabar resolution, `100% Taker` Binance UM Futures cost (`4.5 bps` fee + `0.5 bps` half-spread + sqrt market impact per side), `N_trials = 360` per timeframe (`1,440` total GPU triple-barrier evaluations).

**Non-Negotiable Promotion Gates (Zero-Cheating Invariant):**
`DSR >= 0.95` | `PBO <= 0.30` | `WRC p <= 0.05` | `Newey-West p <= 0.05` | `BH-FDR q <= 0.10` | `PF 1x >= 1.25` | `PF 2x >= 1.15` | `Max DD <= 12.0%` | `OOS Trades >= 100 (5m/15m) or >= 50 (30m/1h)`.

### 2.1. `BTCUSDT 15m` (`35,903` bars | `86.72s` on `cuda:0` | Peak VRAM `131.1 MB`)

| Candidate | OOS Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_01_RAW_GATED_15m` | 57 | -0.281 | 0.930 | 0.743 | 9.00% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_01_META_FILTERED_15m` | 9 | -0.520 | 0.711 | 0.539 | 2.32% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_02_RAW_GATED_15m` | 122 | -1.623 | 0.760 | 0.575 | 15.59% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_02_META_FILTERED_15m` | 65 | +0.116 | 1.027 | 0.787 | 4.97% | 0.000 | 0.829 | 0.967 | `REJECTED` |
| `ALPHA_03_RAW_GATED_15m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_03_META_FILTERED_15m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_04_RAW_GATED_15m` | 275 | -0.900 | 0.886 | 0.670 | 25.58% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_04_META_FILTERED_15m` | 59 | -4.199 | 0.324 | 0.229 | 17.64% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_05_RAW_GATED_15m` | 45 | -0.337 | 0.904 | 0.691 | 8.91% | 0.000 | 0.829 | 1.000 | `REJECTED` |
| `ALPHA_05_META_FILTERED_15m` | 4 | +0.318 | 1.377 | 0.978 | 0.99% | 0.000 | 0.829 | 0.970 | `REJECTED` |

### 2.2. `BTCUSDT 5m` (`107,707` bars | `167.01s` on `cuda:0` | Peak VRAM `380.3 MB`)

| Candidate | OOS Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_01_RAW_GATED_5m` | 23 | +0.334 | 1.157 | 0.832 | 1.62% | 0.000 | 0.529 | 0.910 | `REJECTED` |
| `ALPHA_01_META_FILTERED_5m` | 3 | -1.143 | 0.277 | 0.180 | 1.02% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_02_RAW_GATED_5m` | 543 | -7.640 | 0.515 | 0.307 | 49.33% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_02_META_FILTERED_5m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_03_RAW_GATED_5m` | 1 | -1.287 | 0.000 | 0.000 | 0.70% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_03_META_FILTERED_5m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_04_RAW_GATED_5m` | 580 | -5.463 | 0.626 | 0.387 | 44.21% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_04_META_FILTERED_5m` | 77 | -2.113 | 0.585 | 0.393 | 10.95% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_05_RAW_GATED_5m` | 102 | -2.713 | 0.584 | 0.365 | 12.42% | 0.000 | 0.529 | 1.000 | `REJECTED` |
| `ALPHA_05_META_FILTERED_5m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.529 | 1.000 | `REJECTED` |

### 2.3. `BTCUSDT 30m` (`17,952` bars | `29.91s` on `cuda:0` | Peak VRAM `62.87 MB`)

| Candidate | OOS Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_01_RAW_GATED_30m` | 42 | -0.320 | 0.908 | 0.741 | 6.20% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_01_META_FILTERED_30m` | 13 | -1.124 | 0.577 | 0.478 | 6.11% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_02_RAW_GATED_30m` | 96 | -0.075 | 0.984 | 0.783 | 9.92% | 0.001 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_02_META_FILTERED_30m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_03_RAW_GATED_30m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_03_META_FILTERED_30m` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_04_RAW_GATED_30m` | 152 | -0.253 | 0.961 | 0.748 | 18.88% | 0.001 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_04_META_FILTERED_30m` | 111 | -1.961 | 0.695 | 0.522 | 17.40% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_05_RAW_GATED_30m` | 35 | -1.780 | 0.506 | 0.372 | 9.86% | 0.000 | 0.871 | 1.000 | `REJECTED` |
| `ALPHA_05_META_FILTERED_30m` | 7 | -0.295 | 0.803 | 0.515 | 1.67% | 0.000 | 0.871 | 1.000 | `REJECTED` |

### 2.4. `BTCUSDT 1h` (`8,976` bars | `15.80s` on `cuda:0` | Peak VRAM `33.82 MB`)

| Candidate | OOS Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_01_RAW_GATED_1h` | 52 | -2.028 | 0.580 | 0.480 | 14.48% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_01_META_FILTERED_1h` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_02_RAW_GATED_1h` | 95 | -0.377 | 0.916 | 0.786 | 21.73% | 0.001 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_02_META_FILTERED_1h` | 14 | -1.015 | 0.627 | 0.556 | 7.86% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_03_RAW_GATED_1h` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_03_META_FILTERED_1h` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_04_RAW_GATED_1h` | 99 | -1.325 | 0.764 | 0.618 | 21.38% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_04_META_FILTERED_1h` | 11 | -1.934 | 0.273 | 0.178 | 4.05% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_05_RAW_GATED_1h` | 11 | -0.107 | 0.934 | 0.682 | 2.91% | 0.000 | 0.814 | 1.000 | `REJECTED` |
| `ALPHA_05_META_FILTERED_1h` | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.814 | 1.000 | `REJECTED` |

### 2.5. Quantitative Interpretation
- **Zero-Cheating Gate Worked Exactly as Designed:** Under realistic `100% Taker` Binance UM Futures execution (`~10+ bps` round-turn friction) and strict worst-case SL-first intrabar resolution, none of the 40 intraday `BTCUSDT` Order Flow candidates generated statistically significant net positive edge (`0 / 40 PROMOTED`).
- **Actionable Next Research Direction (Future Phase):** Short-horizon `5m–15m` Order Flow signals on BTC perpetuals are structurally overwhelmed by `9–11 bps` taker fees; future research should test **Maker limit-order execution** (`2.0 bps` maker fee) or **multi-hour (`4h/1d`) funding-rate + open-interest + CVD-slope** macro-microstructure features before promoting any `SA_06..SA_09` sleeve.
- **Capital Safety:** `btc_alpha_factory/results/leaderboard.json` cleanly publishes `promoted_sleeves: []` (`schema=2.0.0`), so `engine_daemon.py` runs the audited Stage 3 MT5 Core-5 portfolio (`SA_01..SA_05`) in `SHADOW` mode while keeping `BTCUSDT` active in the 4-asset CUDA CVaR risk scanner.

---

## 3. 24/7 SHADOW Mode Operator Runbook

1. Ensure **MetaTrader 5** is open and logged into your **Exness Raw Spread DEMO** account (`Exness-MT5Trial15`; `MT5Gateway` enforces `SecurityViolationError` if a REAL account is detected).
2. From the repository root (`D:\ASOSIYMALUMOTLAR\PyCharmProject\NSO_project`), run:
   ```powershell
   .\start_shadow_system.ps1
   ```
3. The launcher automatically:
   - Verifies `.\venv\Scripts\python.exe` and runs `validate-contract` (`PASS: CONTRACT_VALID`).
   - Starts the headless `engine_daemon.py --mode SHADOW --portfolio PORTFOLIO_B` in a dedicated window (safe even if you close the GUI later).
   - Opens the dark-theme **Institutional Operator Control Center** (`src/gui/control_center.py`) showing live KPIs, `SA_01..SA_05` strategy matrix, `SL Risk ($)`, `CVaR Throttle %`, and emergency `KILL-SWITCH`.
4. To re-run GPU alpha research at any time without stopping the daemon:
   ```powershell
   .\venv\Scripts\python.exe btc_alpha_factory\main.py research-run --timeframe 15m --device auto --export-artifacts
   ```
