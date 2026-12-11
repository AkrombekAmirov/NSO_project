# Stage 3 Statistical Multiple-Testing & Overfitting Audit Summary

- **Total Registry Runs Audited:** `N = 266` (`192` unique `Model × Instrument × TF` configurations at `FINAL_COST_VERIFIED_MODE` `1-tick` slippage + `74` cost/slippage stress runs).
- **Anti-Leakage Re-Verification:** `43 / 43 pytest PASSED` (`40` Stage 1–2 tests + `3` Stage 3 multiple-testing tests; `0` modifications to `src/models/` or `src/engine/`).
- **Statistical Methods (`src/validation/multiple_testing.py`):**
  1. **Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014):** Adjusted for non-normal OOS return skewness $\hat{\gamma}_3$, Pearson kurtosis $\hat{\gamma}_4$, and time-invariant null dispersion $\sigma_{\{\widehat{SR}_0\}} = 1/\sqrt{T_{\text{OOS}}}$ at both effective independent trial count $N_{\text{eff}} = 45$ (`DSR_prob`) and strict raw trial count $N = 266$ (`DSR_Strict_N266_prob`).
  2. **Probability of Backtest Overfitting (PBO, Bailey et al. 2017):** Blended $S=8$ slice Combinatorially Symmetric Cross-Validation ($\binom{8}{4}=70$ splits per cohort) and Purged Walk-Forward IS-to-OOS fold degradation.
  3. **White's Reality Check (2000) & Newey-West HAC / BH-FDR (1995):** Politis-Romano stationary block bootstrap ($B=400$, mean block length `12`) and Benjamini-Hochberg step-up FDR q-values.
  4. **Minimum Trade Gate:** Any run with `OOS_Trades < 30` (`21` configurations, including all `6` `MODEL_16` runs with `1` trade) is automatically disqualified as `REJECTED (INSUFFICIENT_OOS_TRADES)`.

## Audit Gate Distribution (`192` Unique Configurations)

| Audit Verdict | Count | Share (%) | Criteria Summary |
|---|---:|---:|---|
| **`PASSED`** | **2** | 1.04% | `FULL_SAMPLE`, `OOS_Trades >= 30`, `OOS_Net > 0`, `Full_Net > 0`, `NW p <= 0.05`, `PBO <= 0.35`, `2-tick PF >= 1.20` |
| **`CONDITIONAL (IS_REGIME_DRAWDOWN)`** | **4** | 2.08% | `FULL_SAMPLE`, `DSR >= 0.50` or `WRC p <= 0.06`, `OOS_Net > +$2,500`, `PBO <= 0.40`, `2-tick PF >= 1.20`, but `IS_Net < 0` in 2014–2020 |
| **`CONDITIONAL (LOW_SAMPLE)`** | **4** | 2.08% | `LOW_SAMPLE` (`17.5m` US Indices), `IS_Net > 0`, `OOS_Net > 0`, `Full_Net > 0`, `OOS_Sharpe >= 2.30`, `2-tick PF >= 1.22`, `PBO <= 0.50` |
| `REJECTED (SHADOWED_BY_BASE_SL)` | 12 | 6.25% | `MODEL_19` & `MODEL_20` batch wrapper shadowed by `MODEL_03` ATR `sl_distance_price` (re-audited separately in Class 4) |
| `REJECTED (INSUFFICIENT_OOS_TRADES)` | 21 | 10.94% | `OOS_Trades < 30` (includes `MODEL_16` `1-trade` `PF=99.0` cap artifact) |
| `REJECTED (MULTIPLE_TESTING_DEFLATED)` | 22 | 11.46% | Positive nominal OOS PnL, but failed DSR / WRC / PBO overfitting thresholds |
| `REJECTED` | 127 | 66.15% | Negative OOS Net Profit or `OOS_PF < 1.10` after verified Exness Raw Spread + commission + swap + slippage |
