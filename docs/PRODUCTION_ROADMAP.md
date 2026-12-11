# Institutional Quant Alpha — Production Roadmap & Forward-Testing Governance (Stage 4+)

## 1. End-to-End Engineering Summary (Stages 0 → 4)

| Stage | Milestone | Key Verified Deliverables |
|---|---|---|
| **Data Factory** | Exness Raw Spread Ingestion & Cleaning | `22.1M+` M1 bars, `437.1M+` historical ticks (`2026-01-13 -> 2026-12-09`), SHA-256 `data_manifest.json`, quarantine isolation, canonical `M1..D1` Parquet store. |
| **Stage 1 (Carbon)** | Unified Causal Engine & Pre-Flight Cost Audit | Verified `$3.50/side` FX/Gold commission & `$0.00` Index/Oil commission (`VERIFIED_EXNESS_RAW`), `Close(t) -> Open(t+1)` causal contract, `BAR_ONLY` conservative SL priority + `2026+` Numba `@njit` tick verification, 5-mode `AntiLeakageGate`. |
| **Stage 2 (Hydrogen)** | 20-Model Mathematical Implementation | `MODEL_01 .. MODEL_20` across `DirectAlpha`, `FilterOverlay`, `FeatureTransform`, and `VolatilityRisk` archetypes (`266` verified backtest checkpoints). |
| **Stage 3 (Carbon)** | Independent Statistical & Multiple-Testing Audit | Deflated Sharpe Ratio ($N=266$), CSCV & WFA Probability of Backtest Overfitting (PBO), White's Reality Check, BH-FDR, 300-DPI heatmaps, forensic anomaly identification. |
| **Stage 4 (Carbon)** | Hedge-Fund Production Engine & Operator Control Center | Resolved all 5 Stage 3 risk/allocation flaws, 6 fault-tolerant `src/live/` modules, SQLite WAL virtual sub-accounts (`SA_01..SA_05`), decoupled headless daemon + Uzbek dark-theme GUI (`#0B0F19`). |

---

## 2. Five Stage 3 Structural Flaws Resolved in Stage 4

1. **`SHADOWED_BY_BASE_SL_PRECEDENCE` Eliminated (`src/engine/risk_engine.py`):**
   - `RiskEngine.compute_order_lots` now prioritizes **`MODEL_20` (Yang-Zhang OHLC HAR-RV)** inverse-volatility position sizing ($L_t \propto 1 / \hat{\sigma}_{\text{HAR-RV}, t}$) while **simultaneously preserving** each alpha model's `sl_distance_price` on the order and applying a `2.5x` extreme tail-stop cap.
2. **Continuous Drawdown De-Leveraging (`src/engine/risk_engine.py`):**
   - Replaced the binary `25%` cliff with a smooth linear de-leveraging ramp: `1.00x` sizing up to `3.0%` sub-account DD, linearly scaling down to `0.25x` at `20.0%` DD, and automatically restoring `1.00x` upon reaching a new High-Water Mark.
3. **`LOW_SAMPLE` Bayesian Shrinkage & Trade-Count Ramp-Up (`src/live/portfolio_allocator.py`):**
   - `SA_04` (`US500r M30`) and `SA_05` (`USTECr M15`) receive an automatic **`0.50x` Bayesian confidence haircut** (`25.8% -> 12.9%`, `4.1% -> 2.05%`), plus an additional **`0.50x` ramp-up cap** during their first `50` live trades (`6.45%` and `1.025%` initial effective weights; unallocated weight remains in cash reserve).
4. **Cross-Model `XAUUSDr` Net Exposure Cap (`src/live/portfolio_allocator.py`):**
   - Concurrent aligned signals across `SA_01 (MODEL_03 H4)`, `SA_02 (MODEL_08 H4)`, and `SA_03 (MODEL_10+14 H1)` are capped so aggregate open directional Gold SL risk never exceeds **`1.50%` of total account equity** (scaled by operator risk multiplier).
5. **Idempotent Closed-Bar Execution & Post-Trade TCA (`src/live/sub_account_ledger.py`, `execution_tca_engine.py`):**
   - Atomic SQLite `PRIMARY KEY (magic + bar_close_utc)` guarantees zero duplicate orders on terminal reconnects or GUI restarts; every fill logs realized slippage and latency to `data/live_state/tca_execution_log.csv`.

---

## 3. Phase 1 Gate: 4–6 Week Exness Demo Forward-Test KPI Criteria

Before advancing any strategy sleeve beyond `DEMO`, the system must run continuously for **4 to 6 weeks** (`>= 20` active trading days in `SHADOW` + `LIVE_DEMO` on `Exness-MT5Trial15`) and satisfy **ALL 6 mandatory KPI gates**:

| KPI Metric | Acceptance Threshold | Failure / Escalation Action |
|---|---|---|
| **1. Live vs Backtest Sharpe Ratio Retention** | $\text{Sharpe}_{\text{Live}} / \text{Sharpe}_{\text{OOS\_Backtest}} > \mathbf{0.75}$ | Hold in Demo; inspect regime & session TCA decay. |
| **2. Mean Realized Adverse Slippage** | $< \mathbf{1.5\text{ ticks}}$ per side (`XAUUSDr < 1.5 pt`, `US500r < 1.5 pt`) | Tighten `Spread Spike Guard` from `2.5x` to `1.8x` median spread. |
| **3. Statistical Drift Quarantine Count** | `AUTO_QUARANTINE == 0` across active sleeves (`OnlineDriftMonitor`) | Quarantined sleeve stays disabled pending full Walk-Forward refit. |
| **4. Realized Portfolio Max Drawdown** | $< \mathbf{4.0\%}$ (hard Kill-Switch triggers at `5.0%`) | Trigger root-cause post-mortem if DD reaches `3.5%`. |
| **5. Execution & Reconciliation Integrity** | `0` duplicate orders, `0` un-reconciled orphan tickets, `> 99.5%` daemon uptime | Halt deployment until IPC/gateway bug is eliminated. |
| **6. Minimum Sample Accumulation** | `>= 30` closed forward-test trades across portfolio (`>= 50` before `SA_04/SA_05` full ramp) | Extend forward-test window until trade count threshold is met. |

---

## 4. Phased Capital Deployment Protocol (Post-Demo Gate Approval)

> **Important Security Note:** In the current Stage 4 codebase, `MT5Gateway.verify_demo_lock_or_raise()` enforces a hard cryptographic-grade code lock (`SecurityViolationError`) blocking any non-DEMO account. Transitioning to Phase 2+ requires a dedicated signed release branch after formal sign-off on the 6 KPIs above.

1. **Stage 4A — `SHADOW MODE` Burn-In (Days 1–7):**
   - Run `Portfolio A` (`100% FULL_SAMPLE` Gold Ensemble) at `1.00x` virtual sizing in `SHADOW` mode. Verify candle-close timing, SQLite idempotency, and Uzbek audit log clarity.
2. **Stage 4B — `LIVE DEMO` Execution & TCA Audit (Weeks 2–6):**
   - Switch to `LIVE_DEMO` on `Exness-MT5Trial15` (`Portfolio A` for Weeks 2–3, `Portfolio B` with Bayesian `LOW_SAMPLE` shrinkage for Weeks 4–6). Measure real broker `IOC/FOK` fill latency and `tca_execution_log.csv` slippage distribution.
3. **Stage 5A — Micro-Capital Seed (`10%` Target Risk Budget, `0.25x` Risk Multiplier, Weeks 7–10):**
   - Deploy `Portfolio A` (`SA_01, SA_02, SA_03` only) at `0.25x` risk multiplier (`0.25%` base risk/trade, `0.375%` max aggregate `XAUUSDr` cap).
4. **Stage 5B — Graduated Scale-Up (`0.50x -> 1.00x`, Week 11+):**
   - Step up from `0.25x` to `0.50x` only after `40+` profitable micro-live trades with `Slippage < 1.5 ticks` and `Drift = HEALTHY`. Enable `Portfolio B` (`SA_04, SA_05`) only after `12+ months` total market history and `50+` forward trades confirm `LOW_SAMPLE` index stability.
