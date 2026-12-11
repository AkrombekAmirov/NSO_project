# Stage 4 Post-Fix Portfolio Audit Report (`MODEL_20` HAR-RV + DD De-Leveraging + Exposure Caps)

## 1. Mandatory Stage 3 Fixes Verified
- **Fix #1 (`SHADOWED_BY_BASE_SL_PRECEDENCE` Resolved):** `RiskEngine.compute_order_lots` now prioritizes `MODEL_20` (Yang-Zhang HAR-RV) inverse-volatility sizing (`1 / sigma_HAR_RV`) while preserving each model's `sl_distance_price` on the order.
- **Fix #2 (`IS_DD` Continuous Drawdown De-leveraging):** Linear lot scaling (`1.00x -> 0.25x` between `3%` and `20%` sub-account DD, restoring `1.00x` at High-Water Mark) eliminated the permanent 25% halt cliff on `SA_03` (`MODEL_10 + MODEL_14` `XAUUSD H1`).
- **Fix #3 (`LOW_SAMPLE` Bayesian Shrinkage & Ramp-Up):** `SA_04` (`US500r`) and `SA_05` (`USTECr`) receive a `0.50x` Bayesian weight cap (`25.8% -> 12.9%`, `4.1% -> 2.05%`) plus an additional `0.50x` Trade-Count Ramp-Up for the first `50` live trades.
- **Fix #4 (Cross-Model `XAUUSDr` Net Exposure Cap):** Total directional SL risk across `SA_01 + SA_02 + SA_03` is capped at `<= 1.5%` of total account equity.

## 2. Sub-Account Pre-Fix vs Post-Fix Sleeve Comparison (`1-Tick` Verified)

| SA ID | Configuration | Instrument (TF) | Full Max DD (%) | Full Net ($) | OOS Trades | OOS Net ($) | OOS Sharpe | OOS PF | OOS Max DD (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SA_01` | `MODEL_03 (Pre-Fix)` | `XAUUSD (H4)` | 20.93% | $2966.47 | 174 | $2810.00 | **1.5103** | 1.8823 | **8.12%** |
| `SA_01` | `MODEL_03 + M20_HAR_RV` | `XAUUSD (H4)` | 22.01% | $-346.83 | 186 | $3443.82 | **1.1630** | 1.6093 | **13.66%** |
| `SA_02` | `MODEL_08 (Pre-Fix)` | `XAUUSD (H4)` | 8.42% | $4051.54 | 85 | $802.46 | **1.2925** | 2.0119 | **2.97%** |
| `SA_02` | `MODEL_08 + M20_HAR_RV` | `XAUUSD (H4)` | 13.60% | $7510.36 | 193 | $2012.93 | **1.3130** | 1.5475 | **6.54%** |
| `SA_03` | `MODEL_10+MODEL_14 (Pre-Fix)` | `XAUUSD (H1)` | 25.26% | $742.71 | 751 | $3217.57 | **2.0506** | 1.3104 | **5.22%** |
| `SA_03` | `MODEL_10+MODEL_14 + M20_HAR_RV` | `XAUUSD (H1)` | 25.13% | $711.73 | 821 | $7127.08 | **2.0865** | 1.2935 | **8.42%** |
| `SA_04` | `MODEL_11 (Pre-Fix)` | `SPX500 (M30)` | 3.47% | $2321.80 | 80 | $482.49 | **2.8088** | 1.6417 | **1.53%** |
| `SA_04` | `MODEL_11 + M20_HAR_RV` | `SPX500 (M30)` | 6.73% | $3846.96 | 80 | $761.66 | **2.2652** | 1.4950 | **3.03%** |
| `SA_05` | `MODEL_07+MODEL_15 (Pre-Fix)` | `NAS100 (M15)` | 24.92% | $7745.23 | 410 | $1374.26 | **1.3268** | 1.0833 | **16.32%** |
| `SA_05` | `MODEL_07+MODEL_15 + M20_HAR_RV` | `NAS100 (M15)` | 23.53% | $1084.06 | 410 | $-64.62 | **0.2294** | 0.9969 | **19.32%** |

## 3. Updated Post-Fix Portfolio A & Portfolio B Performance

| Portfolio Configuration | Active OOS Days | OOS Net ($) | OOS Return (%) | OOS Daily Sharpe | OOS Sortino | OOS Max DD (%) | Daily PF | Portfolio DSR | Effective Weights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Portfolio A (Gold Full-Sample, ~2.6yr OOS, 1-Tick Verified)** | 573 | $1826.41 | 18.26% | **0.9597** | 1.6310 | **6.49%** | 1.1909 | 0.7618 | `SA_01:33.3%, SA_02:33.3%, SA_03:33.3%` |
| **Portfolio A (Gold Full-Sample, ~2.6yr OOS, 2-Tick Stress)** | 573 | $1854.18 | 18.54% | **0.9719** | 1.6530 | **6.50%** | 1.1937 | 0.7676 | `SA_01:33.3%, SA_02:33.3%, SA_03:33.3%` |
| **Portfolio B (Core-5 Bayesian Shrunk, Ramp-Up <50tr, 1-Tick)** | 90 | $480.76 | 4.81% | **2.3138** | 5.6702 | **1.19%** | 1.6264 | 0.8949 | `SA_02:34.1%, SA_04:6.5%, SA_03:19.2%, SA_01:16.9%, SA_05:1.0%` |
| **Portfolio B (Core-5 Bayesian Shrunk, Steady >=50tr, 1-Tick)** | 90 | $537.10 | 5.37% | **2.5146** | 5.8633 | **1.21%** | 1.6599 | 0.9157 | `SA_02:34.1%, SA_04:12.9%, SA_03:19.2%, SA_01:16.9%, SA_05:2.1%` |
| **Portfolio B (Core-5 Bayesian Shrunk, Steady >=50tr, 2-Tick)** | 90 | $534.94 | 5.35% | **2.5049** | 5.8360 | **1.22%** | 1.6566 | 0.9145 | `SA_02:34.1%, SA_04:12.9%, SA_03:19.2%, SA_01:16.9%, SA_05:2.1%` |
