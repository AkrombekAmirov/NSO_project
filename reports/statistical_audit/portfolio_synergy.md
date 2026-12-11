# Multi-Model Portfolio & Alpha-Filter Synergy Analysis (Stage 3 Carbon)

## 1. DirectAlpha + FilterOverlay Combination Lift (`FINAL_COST_VERIFIED_MODE`, 1-Tick Slippage)

| Sleeve ID | Base Alpha | Filter Overlay | Instrument | TF | OOS Trades | OOS Net Profit ($) | OOS Daily Sharpe | OOS Max DD (%) |
|---|---|---|---|---|---:|---:|---:|---:|
| `XAU_M03_RAW` | `MODEL_03` | `NONE` | `XAUUSD` | `H4` | 174 | 2810.00 | 1.1905 | 8.12% |
| `XAU_M03_HAMILTON14` | `MODEL_03` | `MODEL_14` | `XAUUSD` | `H4` | 174 | 649.00 | 0.6662 | 6.69% |
| `XAU_M08_RAW` | `MODEL_08` | `NONE` | `XAUUSD` | `H4` | 85 | 802.46 | 1.0648 | 2.97% |
| `XAU_M08_ENTROPY13` | `MODEL_08` | `MODEL_13` | `XAUUSD` | `H4` | 78 | 458.92 | 0.7409 | 3.04% |
| `XAU_M10_H1_RAW` | `MODEL_10` | `NONE` | `XAUUSD` | `H1` | 314 | 8195.51 | 1.6447 | 10.87% |
| `XAU_M10_H1_HAMILTON14` | `MODEL_10` | `MODEL_14` | `XAUUSD` | `H1` | 751 | 3217.57 | 1.5994 | 5.22% |
| `SPX_M11_M30_RAW` | `MODEL_11` | `NONE` | `SPX500` | `M30` | 80 | 482.49 | 2.3497 | 1.53% |
| `SPX_M11_M30_ENTROPY13` | `MODEL_11` | `MODEL_13` | `SPX500` | `M30` | 35 | 176.05 | 1.3925 | 1.07% |
| `NAS_M10_M15_RAW` | `MODEL_10` | `NONE` | `NAS100` | `M15` | 212 | 1453.52 | 1.1108 | 16.08% |
| `NAS_M10_M15_SPREAD15` | `MODEL_10` | `MODEL_15` | `NAS100` | `M15` | 240 | 1668.78 | 1.3070 | 15.44% |

## 2. Synchronized OOS Daily Return Correlation Matrix (`2026-08-25 -> 2026-12-08` Active Trading Days)

| Sleeve | `SLEEVE_1_XAU_M08_H4` | `SLEEVE_2_XAU_M10_H1_F14` | `SLEEVE_3_SPX_M11_M30` | `SLEEVE_4_NAS_M07_M15` | `SLEEVE_5_XAU_M03_H4` |
|---|---:|---:|---:|---:|---:|
| `SLEEVE_1_XAU_M08_H4` | 1.0000 | 0.2152 | -0.0181 | 0.0513 | 0.2679 |
| `SLEEVE_2_XAU_M10_H1_F14` | 0.2152 | 1.0000 | -0.0548 | 0.0978 | 0.6697 |
| `SLEEVE_3_SPX_M11_M30` | -0.0181 | -0.0548 | 1.0000 | 0.0317 | -0.1181 |
| `SLEEVE_4_NAS_M07_M15` | 0.0513 | 0.0978 | 0.0317 | 1.0000 | 0.0219 |
| `SLEEVE_5_XAU_M03_H4` | 0.2679 | 0.6697 | -0.1181 | 0.0219 | 1.0000 |

## 3. Equal-Weight vs Causal Inverse-Volatility Multi-Strategy Portfolio Simulations

> **Causal Guarantee:** Inverse-Volatility weights $w_k \propto 1 / \hat{\sigma}_{k,\text{IS}}$ are calibrated strictly on In-Sample daily return standard deviations prior to the purge/embargo boundary.

| Portfolio Configuration | Active OOS Days | OOS Net Profit ($) | OOS Return (%) | OOS Sharpe | OOS Sortino | OOS Max DD (%) | Daily PF | Portfolio DSR | Allocation Weights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Core-3 Multi-Asset (1-Tick Verified) — Equal-Weight** | 90 | $829.95 | 8.30% | **1.8098** | 3.1823 | **5.00%** | 1.3824 | 0.7922 | `SLEEVE_1_XAU_M08_H4:33.3%, SLEEVE_3_SPX_M11_M30:33.3%, SLEEVE_4_NAS_M07_M15:33.3%` |
| **Core-3 Multi-Asset (2-Tick Verified) — Equal-Weight** | 90 | $825.09 | 8.25% | **1.7995** | 3.1623 | **5.00%** | 1.3799 | 0.7904 | `SLEEVE_1_XAU_M08_H4:33.3%, SLEEVE_3_SPX_M11_M30:33.3%, SLEEVE_4_NAS_M07_M15:33.3%` |
| **Core-3 Multi-Asset (1-Tick Verified) — Causal Inv-Vol** | 90 | $315.24 | 3.15% | **2.6116** | 5.1653 | **0.69%** | 1.6034 | 0.9135 | `SLEEVE_1_XAU_M08_H4:53.3%, SLEEVE_3_SPX_M11_M30:40.3%, SLEEVE_4_NAS_M07_M15:6.4%` |
| **Core-3 Multi-Asset (2-Tick Verified) — Causal Inv-Vol** | 90 | $312.08 | 3.12% | **2.5871** | 5.1025 | **0.70%** | 1.5957 | 0.9108 | `SLEEVE_1_XAU_M08_H4:53.3%, SLEEVE_3_SPX_M11_M30:40.3%, SLEEVE_4_NAS_M07_M15:6.4%` |
| **All-5 Multi-Strategy (1-Tick Verified) — Equal-Weight** | 90 | $651.07 | 6.51% | **2.2080** | 3.8452 | **2.93%** | 1.4703 | 0.8541 | `SLEEVE_1_XAU_M08_H4:20.0%, SLEEVE_2_XAU_M10_H1_F14:20.0%, SLEEVE_3_SPX_M11_M30:20.0%, SLEEVE_4_NAS_M07_M15:20.0%, SLEEVE_5_XAU_M03_H4:20.0%` |
| **All-5 Multi-Strategy (2-Tick Verified) — Equal-Weight** | 90 | $648.17 | 6.48% | **2.1981** | 3.8258 | **2.94%** | 1.4679 | 0.8526 | `SLEEVE_1_XAU_M08_H4:20.0%, SLEEVE_2_XAU_M10_H1_F14:20.0%, SLEEVE_3_SPX_M11_M30:20.0%, SLEEVE_4_NAS_M07_M15:20.0%, SLEEVE_5_XAU_M03_H4:20.0%` |
| **All-5 Multi-Strategy (1-Tick Verified) — Causal Inv-Vol** | 90 | $333.26 | 3.33% | **3.0055** | 5.7735 | **0.60%** | 1.6856 | 0.9425 | `SLEEVE_1_XAU_M08_H4:34.1%, SLEEVE_2_XAU_M10_H1_F14:19.2%, SLEEVE_3_SPX_M11_M30:25.8%, SLEEVE_4_NAS_M07_M15:4.1%, SLEEVE_5_XAU_M03_H4:16.9%` |
| **All-5 Multi-Strategy (2-Tick Verified) — Causal Inv-Vol** | 90 | $331.19 | 3.31% | **2.9875** | 5.7300 | **0.60%** | 1.6801 | 0.9412 | `SLEEVE_1_XAU_M08_H4:34.1%, SLEEVE_2_XAU_M10_H1_F14:19.2%, SLEEVE_3_SPX_M11_M30:25.8%, SLEEVE_4_NAS_M07_M15:4.1%, SLEEVE_5_XAU_M03_H4:16.9%` |
| **Full-Sample Gold 3-Model Ensemble (~2.6yr OOS, 1-Tick) — Equal-Weight** | 558 | $2189.52 | 21.90% | **1.8712** | 3.4593 | **2.42%** | 1.4169 | 0.9847 | `FS_XAU_M03_H4:33.3%, FS_XAU_M08_H4:33.3%, FS_XAU_M10_H1_F14:33.3%` |
| **Full-Sample Gold 3-Model Ensemble (~2.6yr OOS, 1-Tick) — Causal Inv-Vol** | 558 | $1825.05 | 18.25% | **1.8509** | 3.4510 | **2.31%** | 1.4208 | 0.9839 | `FS_XAU_M03_H4:26.4%, FS_XAU_M08_H4:48.2%, FS_XAU_M10_H1_F14:25.4%` |
