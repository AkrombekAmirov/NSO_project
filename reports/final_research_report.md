# Institutional Quant Alpha Research & Backtest Factory — Final Research & Statistical Audit Report (Stage 3 Carbon)

- **Audit Authority:** Stage 3 Carbon — Independent Quantitative Research Audit & Portfolio Construction
- **Broker & Cost Schedule:** Exness Raw Spread DEMO (`Exness-MT5Trial15`, `VERIFIED_EXNESS_RAW`, `$7.00/lot` RT commission on FX/Metals, `$0.00` spread-only on Indices/Oil, actual overnight + Wednesday `3x` swaps, `0 / 1 / 2` tick adverse slippage).
- **Code & Data Integrity:** `0` lines of `src/models/` (`MODEL_01..MODEL_20`), `src/engine/`, or `data_manifest.json` Parquet datasets were altered during Stage 3. All `40/40` original unit & anti-leakage tests (`+3` multiple-testing tests = `43/43 PASSED`) were re-verified.

---

## 1. Executive Summary & Final Audit Verdict

Out of **`266` logged backtest experiments** (`192` unique `Model × Instrument × Timeframe` primary configurations evaluated under `FINAL_COST_VERIFIED_MODE` with `1-tick` adverse slippage per side):
- **94.8% (`182 / 192`) were REJECTED** by institutional friction, minimum trade-count (`>= 30` OOS trades), architectural shadowing checks, or Multiple-Testing / PBO statistical filters.
- **Only `2` configurations (`1.04%`) achieved unconditional `PASSED` status** across full multi-decade history (`FULL_SAMPLE` 2014–2026 `XAUUSDr`), maintaining positive In-Sample/Full-Sample Net Profit, positive OOS Net Profit, `OOS Profit Factor > 1.88` at `2-tick` slippage, `PBO < 0.27`, and `Newey-West p < 0.032`:
  1. **`MODEL_03` (Multi-Horizon TSMOM Ensemble) on `XAUUSD H4`** (`OOS Sharpe = 1.5103`, `OOS PF = 1.8823`, `2-tick PF = 1.8821`, `OOS Net = +$2,810.00`, `Full Net = +$2,966.47`, `174` OOS trades, `WRC p = 0.0325`, `DSR = 0.4955`, `PBO = 0.1828`).
  2. **`MODEL_08` (Causal Rolling Quantile Tail-Channel) on `XAUUSD H4`** (`OOS Sharpe = 1.2925`, `OOS PF = 2.0119`, `2-tick PF = 2.0114`, `OOS Max DD = 2.97%`, `IS Net = +$2,458.67`, `OOS Net = +$802.46`, `Full Net = +$4,051.54`, `85` OOS trades, `PBO = 0.2686`).
- **`8` configurations (`4.17%`) earned `CONDITIONAL` approval** for diversified sleeve allocation under strict forward-testing gates:
  - **`4` `CONDITIONAL (IS_REGIME_DRAWDOWN)` sleeves on `XAUUSD` (`FULL_SAMPLE`):** Led by **`MODEL_10` (Causal MTF Lagged Cascade) on `XAUUSD H1`** (`OOS Sharpe = 2.1431`, `OOS PF = 1.6326`, `OOS Net = +$8,195.51`, `314` OOS trades, **`DSR = 0.7692`**, **`DSR_Strict_N266 = 0.5474`**, `WRC p = 0.0550`, `PBO = 0.1600`) and **`MODEL_14` (Hamilton Markov Volatility Filter + TSMOM) on `XAUUSD H1`** (`OOS Sharpe = 1.7068`, `OOS Max DD = 4.50%`, `969` OOS trades, `DSR = 0.5542`). These sleeves excelled in modern Gold volatility regimes (2024–2026) but experienced `25%` drawdown circuit-breaker halts during 2014–2019 range-bound Gold.
  - **`4` `CONDITIONAL (LOW_SAMPLE)` sleeves on `SPX500` (`US500r`, 17.5-month history):** Led by **`MODEL_11` (Bollinger-Keltner Squeeze Release) on `SPX500 M30`** (`IS Net = +$1,288.85`, `OOS Net = +$482.49`, `Full Net = +$2,321.80`, `OOS Sharpe = 2.8088`, `OOS PF = 1.6417`, `OOS Max DD = 1.53%`, `PBO = 0.0343`, `2-tick PF = 1.6308`) and **`MODEL_18` (Robust MAD Normalizer) on `SPX500 H1`** (`OOS Sharpe = 2.5562`, `OOS PF = 1.2873`, `OOS Max DD = 2.29%`, `271` OOS trades). Held at `CONDITIONAL` solely because Exness MT5 server provides `US500r`/`USTECr` M1 bars only from `2025-06-22` (`~3.5` months OOS).

---

## 2. Forensic Audit of the 4 Pre-Audit Anomalies

### 2.1. Anomaly #1 — `MODEL_16` (`XAUUSD H1`) `OOS PF = 99.0000`
- **Root Cause Verified in Code (`src/models/model_16.py` & `scripts/run_overlay_feature_vol_batch.py`):**
  Fixed-window fractional differentiation truncates $\omega_k = -\omega_{k-1}(d - k + 1)/k$ once $|\omega_k| < 10^{-3}$. Unlike the infinite series $\sum_{k=0}^\infty \omega_k = 0$, the **truncated finite weight sum is strictly positive** ($\sum_{k=0}^K \omega_k > 0$). Applied to positive log-prices $\ln C_t > 0$, `ffd_log_close` remained permanently $> 0$ after warmup. Because `_FeatureEvalAdapter` thresholded raw `ffd_log_close > 0.0` without de-meaning, `MODEL_16` opened **exactly `1` passive buy-and-hold Long trade** (`OOS_Trades = 1`, `0` losing trades), hitting `metrics_engine.py:117` (`neg_loss < 1e-12 -> return 99.0`).
- **Audit Action:** Flagged **`REJECTED (INSUFFICIENT_OOS_TRADES)`** across all 6 instruments (`1 < 30` minimum OOS trades), masked in heatmaps, and excluded from all rankings.

### 2.2. Anomaly #2 — `MODEL_19` vs `MODEL_20` Duplicate Output (`OOS Sharpe = 1.1385`, `OOS PF = 1.2120`, `Net = -$1,775.10`)
- **Root Cause Verified in Code (`src/engine/risk_engine.py:96-104` & `scripts/run_overlay_feature_vol_batch.py:100-112`):**
  In the batch evaluator, `MODEL_19` (GJR-GARCH) and `MODEL_20` (Yang-Zhang HAR-RV) were paired with `_OverlayTaggedAlpha(Model03TSMOMEnsemble)`, which emits a **non-null ATR stop-loss** `sl_distance_price = 2.5 * ATR_14 > 0`. Inside `RiskEngine.compute_order_lots`, the `if/elif` branch checks `elif sl_distance_price is not None and sl_distance_price > 0` **before** `elif volatility_price is not None`. Consequently, `volatility_price` was completely shadowed by `MODEL_03`'s ATR stop-loss sizing, reproducing `MODEL_03`'s exact equity curve for both models!
- **Audit Action:** Marked the 12 shadowed registry rows as `REJECTED (SHADOWED_BY_BASE_SL)` in `master_matrix.csv`, and executed an **unshadowed standalone Class 4 Volatility Sizing Benchmark** (`sl_distance_price = None`, Section 4.4 below), proving that **`MODEL_20` (Yang-Zhang HAR-RV)** lifts `XAUUSD H1` OOS Sharpe from `0.4568` (fixed fallback) to **`1.0420` (`+0.5852` lift, `+$7,289.87` OOS Net)** vs **`0.7525`** for `MODEL_19` (GJR-GARCH).

### 2.3. Anomaly #3 — `OOS Net Profit` vs `Full-Sample Net Profit` Divergence
- **Root Cause Verified (`src/cli/run_single_model.py:134-153`):**
  `Full_Net_Profit` simulates a single `$10,000` account continuously from bar `0` (`2007`/`2014`) through `2026`, whereas `OOS_Net_Profit` and `OOS_Sharpe` simulate an isolated fresh `$10,000` account strictly on the final 20% OOS partition (`bars[oos_start:oos_end]`). When a strategy hit the `25%` drawdown circuit breaker (`RiskConfig.max_drawdown_halt_pct = 0.25`) during early 2014–2019 In-Sample bars, `Full_Result` halted permanently (`Full_Net_Profit == IS_Net_Profit < 0`), even when the strategy was highly profitable in 2024–2026 OOS (e.g., `MODEL_10 XAUUSD H1`: `IS_Net = -$944.96`, `Full_Net = -$944.96`, **`OOS_Net = +$8,195.51`**).
- **Audit Action:** `IS_Net_Profit`, `OOS_Net_Profit`, and `Full_Net_Profit` are now reported in separate columns across all Stage 3 tables; unconditional `PASSED` requires **both** `OOS_Net_Profit > 0` and `Full_Net_Profit > 0`.

### 2.4. Anomaly #4 — Anti-Leakage Re-Verification
- Executed `.\venv\Scripts\pytest.exe`: **`40 / 40` Stage 1–2 tests + `3 / 3` Stage 3 tests = `43 / 43 PASSED`** (`0` failures), sealing causal invariance, centered-window blocking, IS-only normalization, `Close(t) -> Open(t+1)` shift, and Purged WFA disjointness.

---

## 3. Multiple Testing & Overfitting Audit (DSR, PBO, WRC, BH-FDR)

Full results for all `192` configurations are stored in `reports/statistical_audit/multiple_testing_audit.csv`. Key findings:
1. **Dimensional Time-Invariance:** Using $\sigma_{\{\widehat{SR}_0\}} = 1/\sqrt{T_{\text{OOS}}}$ ensures the annualized False-Strategy Sharpe hurdle depends properly on OOS calendar duration $T_{\text{years}}$ rather than bar granularity. Consequently, `2.58-year` OOS `XAUUSD` strategies face an annualized multiple-testing hurdle of `SR* ≈ 1.48` ($N_{\text{eff}}=45$) to `1.81` ($N=266$), whereas `3.5-month` (`0.29-year`) `LOW_SAMPLE` `SPX500`/`NAS100` strategies face a much higher hurdle (`SR* ≈ 4.3`), mathematically preventing short-sample annualized Sharpe inflation from gaming the DSR gate!
2. **Top DSR & White Reality Check Survivors (`FULL_SAMPLE`):**
   - `MODEL_10` (`XAUUSD H1`): `OOS Sharpe = 2.1431`, `DSR_Eff = 0.7692`, `DSR_Strict_N266 = 0.5474` (`> 0.50` expected max of 266 trials!), `Newey-West p = 0.0018`, `White Reality Check p = 0.0550`, `PBO = 0.1600`.
   - `MODEL_03` (`XAUUSD H4`): `OOS Sharpe = 1.5103`, `OOS PF = 1.8823`, **`White Reality Check p = 0.0325`** (statistically significant at 5% family-wise level!), `Newey-West p = 0.0178`, `DSR_Eff = 0.4955`, `PBO = 0.1828`.
   - `MODEL_14` (`XAUUSD H1`): `OOS Sharpe = 1.7068`, `DSR_Eff = 0.5542`, `Newey-West p = 0.0100`, `PBO = 0.3314`.
   - `MODEL_08` (`XAUUSD H1` & `H4`): `H1 DSR_Eff = 0.5319` (`NW p = 0.0111`, `PBO = 0.2457`); `H4 OOS PF = 2.0119` (`NW p = 0.0311`, `PBO = 0.2686`, `Full Net = +$4,051.54`).

---

## 4. Independent Rankings by Model Class (`reports/model_comparison/`)

### 4.1. Class 1 — `DirectAlphaModel` (`MODEL_01 .. MODEL_11`)
1. **`MODEL_03` (Multi-Horizon TSMOM Ensemble)** — **`PASSED`** on `XAUUSD H4` (`OOS PF 1.8823`, `OOS Net +$2,810`, `Full Net +$2,966`, `PBO 0.1828`).
2. **`MODEL_08` (Rolling Quantile Tail-Channel)** — **`PASSED`** on `XAUUSD H4` (`OOS PF 2.0119`, `OOS Max DD 2.97%`, `Full Net +$4,052`) & `CONDITIONAL` on `XAUUSD H1` (`OOS Sharpe 1.6659`, `OOS Net +$3,015`).
3. **`MODEL_10` (Causal MTF Lagged Cascade)** — Highest `FULL_SAMPLE` OOS Sharpe (`2.1431`, `OOS Net +$8,196` on `XAUUSD H1`, `DSR 0.7692`) & `+$6,589` Full Net on `NAS100 M15`.
4. **`MODEL_11` (Bollinger-Keltner Squeeze Release)** — Best `LOW_SAMPLE` Index breakout model (`SPX500 M30`: `OOS Sharpe 2.8088`, `OOS PF 1.6417`, `OOS Max DD 1.53%`, `PBO 0.0343`; `NAS100 H1`: `OOS Sharpe 1.5874`, `OOS PF 1.4156`).
5. **`MODEL_02` (2-D Kalman Slope)** & **`MODEL_07` (Symmetric CUSUM)** — Strong intraday US index momentum (`SPX500 M15` `OOS Sharpe 2.3457` & `2.8315`; `XAUUSD H4` Kalman `OOS PF 1.3318`, `WFA Stability 0.80`).

### 4.2. Class 2 — `FilterOverlayModel` (`MODEL_12 .. MODEL_15` vs `MODEL_03` Benchmark)
1. **`MODEL_13` (Kaufman Efficiency & Shannon Entropy Gate):** Delivered **`+3.81` Sharpe lift** on `SPX500 H1` (`-2.2907 -> +1.5205`, cutting Max DD by **`-8.34` pct pts** from `12.90%` to `4.56%`) and `+1.33` Sharpe lift on `NAS100 H1` (`-0.3870 -> +0.9412`).
2. **`MODEL_14` (Causal 2-State Hamilton Markov Volatility Filter):** On `XAUUSD H1`, boosted `MODEL_03` OOS Sharpe from `1.1385` to **`1.7068` (`+0.5683`)** while slashing OOS Max Drawdown by **`-7.04` pct pts** (`11.54% -> 4.50%`)! When paired with `MODEL_10` on `XAUUSD H1`, cut Max DD in half (`10.87% -> 5.22%`).
3. **`MODEL_15` (Session Liquidity & Spread-Quantile Gate):** Improved `NAS100 M15` (`MODEL_10 + MODEL_15`) OOS Daily Sharpe from `1.1108` to **`1.3070`** and OOS Net Profit from `+$1,453.52` to **`+$1,668.78`** by blocking `21:00–22:59 UTC` rollover spread spikes.
4. **`MODEL_12` (Rolling Hurst $H_t$ Gate):** Lifted `NAS100 H1` OOS Sharpe by `+1.49` (`-0.3870 -> +1.0983`, `OOS PF 1.1826`).

### 4.3. Class 3 — `FeatureTransformModel` (`MODEL_16 .. MODEL_18`)
1. **`MODEL_18` (Rolling Robust MAD & Winsorized Normalizer):** Clear Class 3 winner (`SPX500 H1`: `OOS Sharpe 2.5562`, `OOS PF 1.2873`, `OOS Max DD 2.29%`, `IS Net +$211`, `OOS Net +$684`, `Full Net +$690`; `NAS100 H1`: `OOS Sharpe 0.9097`).
2. **`MODEL_17` (One-Sided Causal Polynomial Denoiser):** Strong #1 overall performer in the 2025–2026 common window on `USOIL H1` (`OOS Sharpe 3.1661`, `OOS PF 1.4256`, `OOS Net +$3,990`), weak over 19-year FX history due to high turnover.
3. **`MODEL_16` (Truncated FFD):** Disqualified (`INSUFFICIENT_OOS_TRADES`, `1` trade) unless paired with rolling mean centering (`MODEL_18`).

### 4.4. Class 4 — `VolatilityRiskModel` (`MODEL_19 .. MODEL_20`, Unshadowed Sizing Benchmark)
1. **`MODEL_20` (Yang-Zhang OHLC HAR-RV Volatility Forecaster):** Clear Class 4 winner — on unshadowed `XAUUSD H1`, lifted OOS Sharpe from `0.4568` (fixed fallback) to **`1.0420` (`+0.5852` lift)** and `OOS PF` from `1.0743` to **`1.1640`** (`+$7,289.87` OOS Net across `771` trades).
2. **`MODEL_19` (Asymmetric GJR-GARCH(1,1)):** Lifted unshadowed `XAUUSD H1` OOS Sharpe to `0.7525` (`+0.2957` lift, `OOS PF 1.1009`), trailing `MODEL_20` because close-to-close GARCH reacts more slowly than intrabar OHLC Yang-Zhang range variance.

---

## 5. Best Model Suitability by Instrument

- **`XAUUSD` (`XAUUSDr` — Flagship Institutional Alpha Asset):** Strongest structural trend & breakout persistence across 12.9 years (`MODEL_03 H4`, `MODEL_08 H4`, `MODEL_10 + MODEL_14 H1`, `MODEL_20` Yang-Zhang sizing).
- **`SPX500` (`US500r` — `LOW_SAMPLE` Conditional):** Strong volatility-compression breakout & robust Z-score dynamics (`MODEL_11 M30`, `MODEL_18 H1`, `MODEL_02 M15`, `MODEL_13` Entropy Gate). Zero commission (`$0.00`) makes M15/M30 highly cost-efficient.
- **`NAS100` (`USTECr` — `LOW_SAMPLE` Conditional):** Best suited to structural break / cascade momentum with rollover spread gating (`MODEL_07 M15`, `MODEL_10 + MODEL_15 M15`, `MODEL_11 H1`, `MODEL_12 H1`).
- **`USOIL` (`USOILr`):** Multi-year structural regime shifts hurt static 2017–2026 parameters, but in the 2025–2026 common regime `MODEL_17` (`OOS Sharpe 3.17`) and `MODEL_08` (`OOS Sharpe 2.06`) performed strongly. Keep on watch-list only.
- **`EURUSD` (`EURUSDr`) & `GBPUSD` (`GBPUSDr`):** **No model passed institutional Stage 3 hurdles.** Over 18–19 years, G10 spot FX intraday returns exhibit strong noise and `$7.00/lot` round-turn commission + slippage erodes thin H1/M15 edges (`MODEL_03 EURUSD D1` had `+$955` Full Net Profit, `MODEL_01 GBPUSD H1` had `+$631` Full Net Profit, but both had negative 2023–2026 OOS Sharpe). **Exclude spot FX from initial capital deployment.**

---

## 6. "Apples-to-Apples" Common Window Summary (`2025-06-22 -> 2026-12-09`, `H1`)

Evaluated over the exact same `17.5-month` macro window across all 6 instruments (`reports/model_comparison/apples_to_apples_2025_2026.csv`):
- **Both `IS > 0` and `OOS > 0` consistent winners across instruments:**
  - `USOIL H1` — `MODEL_17` (`IS Sharpe 0.38`, `OOS Sharpe 3.17`, `OOS PF 1.43`, `Window Full Net +$650`) & `MODEL_08` (`OOS Sharpe 2.06`, `OOS PF 1.43`, `Window Full Net +$936`).
  - `SPX500 H1` — `MODEL_18` (`IS Sharpe 0.35`, `OOS Sharpe 2.56`, `OOS PF 1.29`, `Window Full Net +$690`).
  - `XAUUSD H1` — `MODEL_10` (`IS Sharpe 2.13`, `OOS Sharpe 1.68`, `OOS PF 1.57`, `Window Full Net +$4,485`) & `MODEL_06` (`OOS Sharpe 2.09`, `OOS PF 1.24`, `Window Full Net +$696`).
  - `NAS100 H1` — `MODEL_11` (`IS Sharpe 1.50`, `OOS Sharpe 1.59`, `OOS PF 1.42`, `Window Full Net +$696`).
- **Key Takeaway:** When `XAUUSD` is restricted to the same 2025–2026 window as `SPX500`/`NAS100`, `MODEL_10 XAUUSD H1` achieves `IS Sharpe = +2.13` and `Full Net = +$4,485`, confirming that its negative 12-year `Full_Net_Profit` came exclusively from the pre-2020 low-volatility Gold regime.

---

## 7. Transaction Cost & Slippage Stress Analysis (`0 -> 1 -> 2` Ticks)

1. **H4 / H1 / M30 Low-Turnover Sleeves Are Virtually Immune to 2-Tick Slippage:**
   - `MODEL_03 XAUUSD H4`: `0-tick PF = 1.8825` $\to$ `1-tick PF = 1.8823` $\to$ **`2-tick PF = 1.8821`** (`99.98%` PF retention; `0.001` tick size on `XAUUSDr` costs only `$0.20/lot` per tick round-turn vs `$9.00` spread + `$7.00` commission).
   - `MODEL_08 XAUUSD H4`: `0-tick PF = 2.0124` $\to$ **`2-tick PF = 2.0114`** (`99.95%` retention).
   - `MODEL_11 SPX500 M30`: `0-tick PF = 1.6528` $\to$ **`2-tick PF = 1.6308`** (`98.67%` retention).
2. **High-Turnover M15 FX Strategies Collapse Under Commission + Slippage:**
   - On `EURUSDr` and `GBPUSDr` (`1 tick = 1 point = $1.00/lot` per side = `$2.00/lot` RT at 1-tick, `$4.00/lot` RT at 2-tick, plus `$7.00/lot` commission), strategies exceeding `1,500` trades paid `$2,500–$3,500` in friction on a `$10,000` account, driving Net PnL negative even when `RESEARCH_MODE` Gross PnL was positive.
3. **Overnight Swap Impact:** Long-holding H4/D1 Gold trend strategies pay meaningful `swap_long = -467.9 pts` (`~$46.79/lot/night`, `3x` Wednesday); despite paying `$1,364–$1,571` in verified swaps, `MODEL_03` and `MODEL_08` on `XAUUSD H4` remained strongly net profitable.

---

## 8. Multi-Model Portfolio Construction & OOS Correlation Synergy

Detailed results and matrices are saved in `reports/statistical_audit/portfolio_synergy.md` and `oos_correlation_matrix.csv`.
1. **Near-Zero / Negative Cross-Asset OOS Return Correlations:**
   - `XAUUSD MODEL_08 (H4)` vs `SPX500 MODEL_11 (M30)`: **`r = -0.0181`**
   - `XAUUSD MODEL_10+MODEL_14 (H1)` vs `SPX500 MODEL_11 (M30)`: **`r = -0.0548`**
   - `SPX500 MODEL_11 (M30)` vs `NAS100 MODEL_07 (M15)`: **`r = +0.0317`**
   - `XAUUSD MODEL_08 (H4)` vs `NAS100 MODEL_07 (M15)`: **`r = +0.0513`**
2. **Portfolio Simulation Highlights (`FINAL_COST_VERIFIED_MODE`):**
   - **100% `FULL_SAMPLE` Gold 3-Model Ensemble (`~2.6-Year` OOS = `558` active trading days, Equal-Weight: `33.3% MODEL_03 H4 + 33.3% MODEL_08 H4 + 33.3% MODEL_10+14 H1`):**
     - **OOS Daily Sharpe = `1.8712`**, **OOS Sortino = `3.4593`**, **OOS Max Drawdown = `2.42%`**, **OOS Return = `+21.90%` (`+$2,189.52`)**, **Portfolio DSR = `0.9847`**!
   - **Recommended Core-3 Multi-Asset Portfolio (Causal IS Inverse-Volatility Weights: `53.3% XAUUSD MODEL_08 H4 + 40.3% SPX500 MODEL_11 M30 + 6.4% NAS100 MODEL_07 M15`):**
     - `1-Tick` Verified: **OOS Daily Sharpe = `2.6116`**, **Sortino = `5.1653`**, **OOS Max DD = `0.69%`**, **Daily PF = `1.6034`**, **Portfolio DSR = `0.9135`**.
     - `2-Tick` Stress: **OOS Daily Sharpe = `2.5871`**, **OOS Max DD = `0.70%`**, **Portfolio DSR = `0.9108`**.
   - **All-5 Multi-Strategy Causal Inverse-Volatility Portfolio (`34.1% XAU_M08_H4 + 25.8% SPX_M11_M30 + 19.2% XAU_M10+14_H1 + 16.9% XAU_M03_H4 + 4.1% NAS_M07_M15`):**
     - `1-Tick` Verified: **OOS Daily Sharpe = `3.0055`**, **Sortino = `5.7735`**, **OOS Max DD = `0.60%`**, **Daily PF = `1.6856`**, **Portfolio DSR = `0.9425`** (`2.9875` Sharpe at `2-tick` slippage!).

---

## 9. Rejected / Unsuitable Models & Post-Mortem Causes

- **`MODEL_06` (Session-Anchored Tick-VWAP Reversion):** `0 / 6` instruments profitable in OOS (`OOS Sharpe -0.82` to `-2.02`). Intraday trend breakouts on Gold and US Indices repeatedly ran over un-gated mean-reversion entries.
- **`MODEL_01` (Linear Rolling OU AR(1)):** Mean-reversion worked briefly on `NAS100 H1` (`OOS Sharpe 1.67`), but generated only `5` OOS trades (`22` total trades -> `REJECTED: INSUFFICIENT_OOS_TRADES`) and bled during strong Gold/Oil trends.
- **`MODEL_16` (Uncentered Truncated FFD):** `1-trade` buy-and-hold threshold bug (`REJECTED: INSUFFICIENT_OOS_TRADES`); requires rolling z-score centering (`MODEL_18`) before signal extraction.
- **All `EURUSDr` & `GBPUSDr` M15/H1 Models:** High round-turn cost-to-volatility ratio (`$7.00` commission + `$2.00` slippage vs compressed G10 FX hourly ranges) rendered high-frequency bar signals negative net of costs.

---

## 10. Technical Blueprint for Stage 4 — Live Exness Demo Forward-Testing & Execution Bot

1. **Deploy Only Audited Portfolio Sleeves on Exness Raw Spread DEMO (`Exness-MT5Trial15`) for 60–90 Days Forward Validation:**
   - Primary Core Allocation (Causal Inv-Vol): `XAUUSDr H4` (`MODEL_08` + `MODEL_03`), `XAUUSDr H1` (`MODEL_10` gated by `MODEL_14` Hamilton Volatility Filter), `US500r M30` (`MODEL_11` Squeeze Release, capped at $\le 25\%$ risk budget until 12+ months live/OOS sample accumulates), and `USTECr M15` (`MODEL_07` / `MODEL_10` gated by `MODEL_15` Rollover Spread Gate, capped at $\le 10\%$ risk budget).
2. **Fix `RiskEngine` Precedence Before Enabling `MODEL_20` Dynamic Sizing in Live Bot:**
   - When combining a `DirectAlphaModel` with `MODEL_20` (Yang-Zhang HAR-RV), compute stop distance directly as `sl_dist = sl_sigma_mult * model_20_sigma_price` so `MODEL_20` drives both stop placement and lot sizing without being shadowed by static ATR(14).
3. **Live Microstructure Execution Guards:**
   - Enforce `MODEL_15` live spread check (`ask - bid <= S_max_p90` and block `21:00–22:59 UTC` rollover entries) on the MT5 order router.
   - Execute strictly on bar-close confirmation (`new bar timestamp detected -> evaluate Close(t) -> submit market/limit order at Open(t+1)` with unique `magic` ID per model sleeve) and log realized fill slippage against our `1-tick` and `2-tick` benchmarks daily.
