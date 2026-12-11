# Final Market Data Factory Audit Report

- **Generated (UTC):** 2026-12-09 06:42:16 UTC
- **Source:** `exness_mt5_demo` (`Exness-MT5Trial15`, `DEMO`)
- **Scope:** Data Discovery -> Extraction -> Cleaning -> Validation -> Storage -> Audit Gate
- **Trading / Models:** None executed (strictly read-only data factory).

## 1. Instrument Coverage & Backtest Readiness Gate

| Instrument | MT5 Symbol | M1 Range (UTC) | M1 Clean Bars | Clean Ticks | Median Spread (pts) | Missing % | Quality | Commission | Readiness Gate |
|---|---|---|---:|---:|---:|---:|---|---|---|
| `XAUUSD` | `XAUUSDr` | `2014-01-14 -> 2026-12-09` | 3,390,182 | 87,260,125 | 90.0 | 0.0% | `WARNING` | `MANUAL_VERIFICATION_REQUIRED` | `PENDING_COMMISSION_VERIFICATION` |
| `SPX500` | `US500r` | `2025-06-22 -> 2026-12-09` | 519,381 | 58,179,591 | 3.0 | 0.0% | `PASS` | `MANUAL_VERIFICATION_REQUIRED` | `PENDING_COMMISSION_VERIFICATION` |
| `NAS100` | `USTECr` | `2025-06-22 -> 2026-12-09` | 519,938 | 221,677,653 | 6.0 | 0.0% | `PASS` | `MANUAL_VERIFICATION_REQUIRED` | `PENDING_COMMISSION_VERIFICATION` |
| `USOIL` | `USOILr` | `2017-01-03 -> 2026-12-09` | 3,456,565 | 42,888,662 | 5.0 | 0.0% | `WARNING` | `MANUAL_VERIFICATION_REQUIRED` | `PENDING_COMMISSION_VERIFICATION` |
| `EURUSD` | `EURUSDr` | `2007-01-01 -> 2026-12-09` | 7,271,356 | 11,583,412 | 0.0 | 0.0% | `PASS` | `MANUAL_VERIFICATION_REQUIRED` | `PENDING_COMMISSION_VERIFICATION` |
| `GBPUSD` | `GBPUSDr` | `2008-01-02 -> 2026-12-09` | 6,949,839 | 15,521,001 | 1.0 | 0.0% | `PASS` | `MANUAL_VERIFICATION_REQUIRED` | `PENDING_COMMISSION_VERIFICATION` |

## 2. Audit Gate Policy Notes

- **Raw Immutability:** All raw Parquet chunks in `data/raw/exness_mt5_demo/` are untouched and SHA-256 hashed in `data/metadata/data_manifest.json`.
- **Quarantine:** Invalid/duplicate/incomplete rows are isolated in `data/interim/quarantine/`.
- **Commission Gate:** Because MetaTrader 5 `symbol_info()` does not expose Exness Raw Spread per-lot commission programmatically, commission fields are stored as `NULL` with `MANUAL_VERIFICATION_REQUIRED`. Per Section 13, instruments are held at `PENDING_COMMISSION_VERIFICATION` until commissions are manually verified against Exness official contract specifications.
- **Tick Coverage:** Periods without tick history are explicitly classified as `BAR_ONLY`; no synthetic ticks were generated.
