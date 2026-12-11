# Phase A: Cost & Data Pre-Flight Audit Report (Gate Opened)

- **Generated (UTC):** `2026-12-09T07:53:05.556598+00:00`
- **Live MT5 Cross-Check:** `CONNECTED (DEMO VERIFIED)`
- **`data_manifest.json` SHA-256:** `2d1fc87d25fce541fa588a23f3f8f3b243408e7b4106170121a9db77ea14bbce`
- **`cost_schedule.csv` SHA-256:** `9143a5e76f3374043e9860ea2d2958bf9a303c85886b5bb28331f54767cc72c8`
- **`BAR_ONLY` Cutoff (UTC):** Prior to `2026-01-13T00:00:00+00:00` (no synthetic ticks generated)

## 1. Verified Instrument Readiness & Cost Schedule

| Canonical | MT5 Symbol | Sample Regime | Tick Spread Med (pts) | Spread (Price Units) | Spread ($/Lot) | M1 Spread All / 2026 Med (pts) | Spread Flag | Comm/Side ($) | Comm RT ($) | Comm Status | Gate Status |
|---|---|---|---:|---:|---:|---|---:|---:|---|---|---|
| `XAUUSD` | `XAUUSDr` | `FULL_SAMPLE` | 90.0 | `0.09` | $9.00 | 0.0 / 80.0 | `ALIGNED` | $3.50 | $7.00 | `VERIFIED_EXNESS_RAW` | **`BACKTEST_READY`** |
| `SPX500` | `US500r` | `LOW_SAMPLE` | 3.0 | `0.03` | $0.03 | 0.0 / 3.0 | `SPREAD_MISMATCH_FLAG` | $0.00 | $0.00 | `VERIFIED_EXNESS_RAW` | **`BACKTEST_READY`** |
| `NAS100` | `USTECr` | `LOW_SAMPLE` | 6.0 | `0.06` | $0.06 | 11.0 / 14.0 | `SPREAD_MISMATCH_FLAG` | $0.00 | $0.00 | `VERIFIED_EXNESS_RAW` | **`BACKTEST_READY`** |
| `USOIL` | `USOILr` | `FULL_SAMPLE` | 5.0 | `0.005` | $5.00 | 0.0 / 5.0 | `ALIGNED` | $0.00 | $0.00 | `VERIFIED_EXNESS_RAW` | **`BACKTEST_READY`** |
| `EURUSD` | `EURUSDr` | `FULL_SAMPLE` | 0.0 | `0.0` | $0.00 | 0.0 / 0.0 | `ALIGNED` | $3.50 | $7.00 | `VERIFIED_EXNESS_RAW` | **`BACKTEST_READY`** |
| `GBPUSD` | `GBPUSDr` | `FULL_SAMPLE` | 1.0 | `1e-05` | $1.00 | 0.0 / 1.0 | `ALIGNED` | $3.50 | $7.00 | `VERIFIED_EXNESS_RAW` | **`BACKTEST_READY`** |

## 2. Specific Pre-Flight Findings

- XAUUSDr 90-pt spread audit: point=0.001 (3 digits), 90.0 pts = $0.090/oz ($9.00 per 1.0 lot of 100 oz) + $7.00 RT commission = $16.00 total RT cost/lot.
- EURUSDr spread audit: Tick median=0.0 pts (avg=0.3232 pts, >90% zero-spread raw quotes), M1 bar spread all-history median=0.0 pts (avg=0.0639 pts), 2026 overlap M1 median=0.0 pts (avg=0.9172 pts) -> flag=ALIGNED.
- `flag_extreme_move` verified intact across all 6 canonical M1 datasets; SHA-256 hashes match `data_manifest.json` 100%.
- `US500r` and `USTECr` explicitly marked `LOW_SAMPLE` (~17.5 months history from 2025-06-22).
