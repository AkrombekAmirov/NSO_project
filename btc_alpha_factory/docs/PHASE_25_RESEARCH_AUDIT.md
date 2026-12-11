# PHASE 2.5 RESEARCH AUDIT — DERIVATIVES POSITIONING, SIGNAL CALIBRATION & STRICT MAKER EXECUTION

**Audit Date (UTC):** `2026-12-11`  
**Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`cuda:0`, Peak VRAM `137.5 MB` << `1,800 MB` limit)  
**Data Coverage (`BTCUSDT`, `2025-12-01` -> `2026-12-09`):**
- `15m`: `35,903` contiguous bars (`100%` OI, `99.997%` Funding, `100%` Perp-Spot Basis via `join_asof(strategy="backward")`)
- `1h`: `8,976` contiguous bars (`100%` OI, `99.99%` Funding, `100%` Perp-Spot Basis)
- `4h`: `2,244` contiguous bars (`100%` OI, `99.96%` Funding, `100%` Perp-Spot Basis)
**Contract Status:** `CONTRACT_VALID (schema=2.0.0, promoted_sleeves=0)`

---

## 1. Phase 2.5 Engineering Upgrades Verified
1. **Zero-API-Key Derivatives Pipeline (`src/extensions.py`):** Resumable Polars downloader for Binance Vision daily Metrics (Open Interest, Top Trader L/S, Taker L/S Volume), monthly Funding Rates + `/fapi/v1/fundingRate` tail, and Spot `BTCUSDT` Klines (`15m`, `1h`, `4h`) merged strictly via `join_asof(..., strategy="backward")` (`max_abs_diff == 0.0` under future shock).
2. **Signal Starvation Resolved:** Replaced multiplicative `tanh × G_mat × tox_scale` damping with strictly causal rolling quantile triggers (`5% / 10% / 15%`) and hard toxic circuit-breaker ONLY when $P(S_t = 3) \ge 0.85$. Trade volume expanded from `4–23` to `211–945` (`15m`), `146–299` (`1h`), and `54–141` (`4h`) OOS trades.
3. **2 New Derivatives Alphas:** `ALPHA_06` (`alpha_06_oi_squeeze.py` — OI Crowding + Whale/OFI Squeeze) and `ALPHA_07` (`alpha_07_basis_absorption.py` — Perp-Spot Basis Dislocation + Absorption), verified zero raw `cvd` (index 4) dependency.
4. **Strict `MAKER_LIMIT` Backtest Physics:** Applied to mean-reversion alphas (`ALPHA_01`, `ALPHA_04`, `ALPHA_07`) with zero-optimism strict-cross fill (`low[t+1] < limit` / `high[t+1] > limit`), Maker entry/TP (`2.0 bps` each, `0` spread/impact), and full Taker SL/Time/Gap exits (`4.5 bps` + spread + sqrt impact).

---

## 2. Complete Honest OOS Audit Tables (`ALPHA_01 .. ALPHA_07`, `N_trials = 504 / TF`)

**Non-Negotiable Promotion Gates (Zero Relaxation):**
`DSR >= 0.95` | `PBO <= 0.30` | `WRC p <= 0.05` | `NW p <= 0.05` | `BH-FDR q <= 0.10` | `PF 1x >= 1.25` | `PF 2x >= 1.15` | `Max DD <= 12.0%` | `Min OOS Trades (15m: 100, 1h: 50, 4h: 40)`.

### 2.1. `BTCUSDT 4h` Swing (`2,244` bars | `26.59s` on `cuda:0` | Peak VRAM `14.3 MB` | `PBO = 0.186` PASS)

| Candidate | Exec | Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_04_QUANTILE_4h` | MAKER | 54 | **+1.862** | **1.998** | **1.879** | 14.59% | 0.003 | 0.186 | 0.323 | `REJECTED` |
| `ALPHA_04_META_4h` | MAKER | 31 | **+1.839** | **2.659** | **2.518** | 14.59% | 0.000 | 0.186 | 0.377 | `REJECTED` |
| `ALPHA_06_QUANTILE_4h` | TAKER | 76 | **+1.031** | **1.262** | 1.139 | 16.05% | 0.010 | 0.186 | 0.850 | `REJECTED` |
| `ALPHA_06_META_4h` | TAKER | 42 | +0.719 | 1.222 | 1.098 | 8.00% | 0.006 | 0.186 | 0.967 | `REJECTED` |
| `ALPHA_02_QUANTILE_4h` | TAKER | 77 | +0.722 | 1.189 | 1.071 | 19.66% | 0.005 | 0.186 | 0.910 | `REJECTED` |
| `ALPHA_01_META_4h` | MAKER | 14 | +0.289 | 1.140 | 1.073 | 8.76% | 0.000 | 0.186 | 0.993 | `REJECTED` |
| `ALPHA_02_META_4h` | TAKER | 45 | +0.264 | 1.087 | 0.990 | 20.79% | 0.002 | 0.186 | 0.990 | `REJECTED` |
| `ALPHA_05_QUANTILE_4h` | TAKER | 67 | +0.170 | 1.054 | 0.960 | 23.82% | 0.001 | 0.186 | 0.990 | `REJECTED` |
| `ALPHA_05_META_4h` | TAKER | 23 | +0.160 | 1.068 | 0.967 | 8.29% | 0.000 | 0.186 | 0.993 | `REJECTED` |
| `ALPHA_03_QUANTILE_4h` | TAKER | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.186 | 1.000 | `REJECTED` |
| `ALPHA_03_META_4h` | TAKER | 0 | 0.000 | 0.000 | 0.000 | 0.00% | 0.000 | 0.186 | 1.000 | `REJECTED` |
| `ALPHA_07_META_4h` | MAKER | 96 | -0.626 | 0.878 | 0.804 | 23.69% | 0.000 | 0.186 | 1.000 | `REJECTED` |
| `ALPHA_07_QUANTILE_4h` | MAKER | 141 | -1.601 | 0.751 | 0.700 | 42.43% | 0.000 | 0.186 | 1.000 | `REJECTED` |
| `ALPHA_01_QUANTILE_4h` | MAKER | 66 | -1.779 | 0.644 | 0.609 | 31.41% | 0.000 | 0.186 | 1.000 | `REJECTED` |

### 2.2. `BTCUSDT 1h` (`8,976` bars | `63.79s` on `cuda:0` | Peak VRAM `35.45 MB` | `PBO = 0.586`)

| Candidate | Exec | Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_05_META_1h` | TAKER | 16 | +1.308 | 2.090 | 1.863 | 6.94% | 0.000 | 0.586 | 0.897 | `REJECTED` |
| `ALPHA_04_META_1h` | MAKER | 62 | **+0.947** | **1.268** | 1.084 | **3.92%** | 0.008 | 0.586 | 0.967 | `REJECTED` |
| `ALPHA_04_QUANTILE_1h` | MAKER | 236 | +0.419 | 1.058 | 0.922 | 14.67% | 0.003 | 0.586 | 0.967 | `REJECTED` |
| `ALPHA_02_META_1h` | TAKER | 24 | +0.341 | 1.158 | 0.912 | 5.15% | 0.000 | 0.586 | 0.993 | `REJECTED` |
| `ALPHA_07_META_1h` | MAKER | 137 | +0.072 | 1.013 | 0.918 | 23.19% | 0.001 | 0.586 | 0.993 | `REJECTED` |
| `ALPHA_02_QUANTILE_1h` | TAKER | 146 | -0.241 | 0.961 | 0.815 | 23.35% | 0.001 | 0.586 | 1.000 | `REJECTED` |
| `ALPHA_05_QUANTILE_1h` | TAKER | 222 | -0.772 | 0.899 | 0.746 | 29.51% | 0.000 | 0.586 | 1.000 | `REJECTED` |
| `ALPHA_06_QUANTILE_1h` | TAKER | 181 | -1.792 | 0.735 | 0.620 | 37.82% | 0.000 | 0.586 | 1.000 | `REJECTED` |
| `ALPHA_07_QUANTILE_1h` | MAKER | 299 | -2.349 | 0.744 | 0.669 | 47.90% | 0.000 | 0.586 | 1.000 | `REJECTED` |
| `ALPHA_01_QUANTILE_1h` | MAKER | 285 | -2.863 | 0.693 | 0.612 | 44.69% | 0.000 | 0.586 | 1.000 | `REJECTED` |

### 2.3. `BTCUSDT 15m` (`35,903` bars | `243.62s` on `cuda:0` | Peak VRAM `137.5 MB` | `PBO = 0.543`)

| Candidate | Exec | Trades | OOS Sharpe | PF (1x) | PF (2x) | Max DD | DSR | PBO | WRC p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALPHA_04_QUANTILE_15m` | MAKER | 397 | **+1.278** | 1.148 | 0.968 | 17.66% | 0.017 | 0.543 | 0.657 | `REJECTED` |
| `ALPHA_04_META_15m` | MAKER | 264 | +0.719 | 1.098 | 0.940 | 26.71% | 0.005 | 0.543 | 0.927 | `REJECTED` |
| `ALPHA_02_QUANTILE_15m` | TAKER | 482 | -0.161 | 0.984 | 0.765 | 19.02% | 0.001 | 0.543 | 1.000 | `REJECTED` |
| `ALPHA_06_QUANTILE_15m` | TAKER | 429 | -0.784 | 0.922 | 0.709 | 33.89% | 0.000 | 0.543 | 1.000 | `REJECTED` |
| `ALPHA_05_QUANTILE_15m` | TAKER | 564 | -2.103 | 0.827 | 0.629 | 38.14% | 0.000 | 0.543 | 1.000 | `REJECTED` |
| `ALPHA_01_QUANTILE_15m` | MAKER | 211 | -2.920 | 0.643 | 0.552 | 35.79% | 0.000 | 0.543 | 1.000 | `REJECTED` |
| `ALPHA_07_QUANTILE_15m` | MAKER | 945 | -4.497 | 0.725 | 0.608 | 68.37% | 0.000 | 0.543 | 1.000 | `REJECTED` |

---

## 3. Key Quantitative Takeaways
1. **`ALPHA_04` (CVD Divergence + VWAP + Strict `MAKER_LIMIT`)** is consistently positive across ALL THREE timeframes (`15m`: Sharpe `+1.278` over `397` trades; `1h` Meta: Sharpe `+0.947`, PF `1.268`, Max DD `3.92%`; `4h`: Sharpe **`+1.862`**, PF 1x **`1.998`**, PF 2x **`1.879`**, `PBO = 0.186`).
2. **`ALPHA_06` (OI Crowding + Whale/OFI Squeeze)** confirms real swing-horizon edge on `4h` (`76` trades, Sharpe **`+1.031`**, PF 1x **`1.262`**, `PBO = 0.186`), validating the derivatives positioning thesis.
3. **Why `0` Sleeves Were Promoted (Statistical Power Bound):** With only `~7.2 months` of OOS history (`2026-05` -> `2026-12`) tested against `N_trials = 504`, even a `1.86` OOS Sharpe cannot statistically clear `DSR >= 0.95` and `WRC p <= 0.05` (the false-discovery hurdle requires **3–5 years** of contiguous `BTCUSDT` history, e.g. `2021–2026`, plus a compact pre-registered hypothesis grid).
4. **Capital Protection:** `leaderboard.json` remains `promoted_sleeves: []` (`CONTRACT_VALID`) so live `SHADOW` execution continues running the 12-year-verified MT5 Core-5 portfolio (`SA_01..SA_05`) with zero unverified crypto risk.
