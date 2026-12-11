# MILESTONE 00 — Repository, Data Semantics & Microstructure Audit Report

- **Project:** `btc_alpha_factory`
- **Audited UTC:** `2026-12-10`
- **Hardware & CUDA:** `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`torch 2.14.1+cu126`, `cuda:0` active, deterministic CPU/GPU `float32` parity verified `< 1e-6`).
- **Git Status:** Git binary unavailable on host (`git_available = false`). **Timestamped SHA-256 Snapshot Mode** activated (`checkpoints/source/`, `checkpoints/tests/`, `checkpoints/reports/`).

---

## 1. Consolidated Parquet Inventory (`BTCUSDT` UM Perpetual)

All 7 supported timeframes are built, ZSTD-compressed, and verified on disk:

| Timeframe | Rows (Bars) | Max `|V - (V_buy + V_sell)|` | Max `|Δ - (V_buy - V_sell)|` | Trade Count Err | VWAP Outside `[Low, High]` | Nulls / NaNs |
|---|---:|---:|---:|---:|---:|---:|
| `1m` | `539,973` | `5.57e-10` | `0.0` | `0` | `0` | `0 / 0` |
| `5m` | `107,995` | `1.21e-09` | `0.0` | `0` | `0` | `0 / 0` |
| `15m` | `35,999` | `1.92e-09` | `0.0` | `0` | `0` | `0 / 0` |
| `30m` | `18,000` | `3.06e-09` | `0.0` | `0` | `0` | `0 / 0` |
| `1h` | `9,000` | `3.80e-09` | `0.0` | `0` | `0` | `0 / 0` |
| `4h` | `2,250` | `7.92e-09` | `0.0` | `0` | `0` | `0 / 0` |
| `1d` | `375` | `2.19e-08` | `0.0` | `0` | `0` | `0 / 0` |

---

## 2. Forensic Timestamp & Gap Semantics Findings

Across `539,973` 1-minute bars (`0` duplicate timestamps, `0` non-monotonic timestamps, `0` OHLC violations), exactly **`2` timestamp intervals `> 60s`** exist:

1. **Boundary Shard Discontinuity (`2025-11-01 23:59:00 UTC -> 2025-12-01 00:00:00 UTC`, `29 days`):**
   - `data/bars/BTCUSDT/1m/` contains the 1-day Phase 1 smoke shard (`BTCUSDT-1m-2025-11-01.parquet`, `1,440` bars) followed by the contiguous 374-day batch (`2025-12` through `2026-12-09`, **`538,533` 1m bars**).
   - **Mandatory Phase 2A Loader Rule:** Either filter `start="2025-12-01"` (yielding the strictly contiguous `538,533`-bar institutional research sample) or ingest `2025-11` (`2025-11-02..2025-11-30`) so rolling multi-hour state does not bridge across November 2025. Original shard preserved untouched per data-protection policy.
2. **Exchange Scheduled Maintenance (`2026-10-27 00:02:00 UTC -> 2026-10-27 00:30:00 UTC`, `28 minutes`):**
   - Genuine Binance UM matching-engine halt (`0` trades executed). Zero synthetic bar interpolation applied.

---

## 3. Microstructure & GPU `float32` Precision Semantics

1. **Taker Aggressor Polarity (`is_buyer_maker`):**
   - Verified in `src/processor.py`: `is_buyer_maker == False` $\implies$ aggressive Taker Buy (`buy_volume`); `is_buyer_maker == True` $\implies$ aggressive Taker Sell (`sell_volume`).
2. **Raw Archive Preservation:**
   - Updated `FactoryConfig.delete_raw_after_processing = False` (preserving pre-edit backup in `checkpoints/source/_pre_edit_backups/`) so raw archives are never deleted unless explicitly requested via `--delete-raw`.
3. **`float32` GPU Tensor Precision Note:**
   - Unbounded cumulative `cvd` reaches `-157,307.24 BTC` over 375 days; in IEEE-754 `float32` (24-bit significand), ULP at `1.6e5` is `~0.0156 BTC`. All Phase 2A alpha models requiring high-precision short-horizon flow differences on GPU must consume `delta` (`ohlcv_delta[:, 5]`) or bounded trailing windows (`cvd_15`, `cvd_60`, `cvd_240`, `ofi_ratio`), never differencing `float32` `cvd` post-transfer.
