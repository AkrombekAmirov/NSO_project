# Institutional Quant Alpha Catalog — Mathematical & Interface Specification (Models 01–20)

- **Stage:** Stage 1 — Carbon (Architecture & Specification Blueprint)
- **Implementation Status:** **0 / 20 implemented** (strictly reserved for Stage 2+ Hydrogen execution phases).
- **Universal Causal Law:** Every feature, filter, volatility forecast, and signal at index $t$ is measurable with respect to the natural filtration $\mathcal{F}_t = \sigma(\{O_s, H_s, L_s, C_s, V_s, S_s\}_{s \le t})$ at `Close(t)` and executes strictly at `Open(t+1)`:
  $$u_{t+1}^{\text{exec}} = s_t(\mathcal{F}_t), \qquad u_0^{\text{exec}} \equiv 0$$
- **Universal In-Sample Fit Rule:** Any global parameter $\hat{\theta}$ is estimated exclusively on `bars[is_start : is_end]` via `fit_in_sample(is_bars)`. Rolling operators use strictly trailing windows $[t-L+1, t]$.
- **Data Linkage:** All runs bind to verified SHA-256 hashes in `data/metadata/data_manifest.json` and `data/metadata/preflight_gate_status.json` (`VERIFIED_EXNESS_RAW`).

---

## Summary Matrix

| Model ID | Canonical Name | Engine Archetype (`ModelRole`) | Base Class | Primary Horizon |
|---|---|---|---|---|
| `MODEL_01` | Ornstein-Uhlenbeck Discrete AR(1) Mean Reversion | `DIRECT_ALPHA` | `DirectAlphaModel` | M15 / H1 |
| `MODEL_02` | Kalman Filter Dynamic State-Space Slope Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | H1 / H4 |
| `MODEL_03` | Volatility-Scaled Multi-Horizon TSMOM Ensemble | `DIRECT_ALPHA` | `DirectAlphaModel` | H1 / H4 / D1 |
| `MODEL_04` | Donchian-ATR Structural Breakout Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | H1 / H4 |
| `MODEL_05` | Variance-Ratio $VR(q)$ Adaptive Switching Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | M30 / H1 |
| `MODEL_06` | Session-Anchored Tick-VWAP Deviation Reversion | `DIRECT_ALPHA` | `DirectAlphaModel` | M5 / M15 |
| `MODEL_07` | Symmetric CUSUM Structural Break Drift Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | M15 / H1 |
| `MODEL_08` | Causal Rolling Quantile Tail-Channel Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | H1 / H4 |
| `MODEL_09` | Bulk-Volume-Classified (BVC) Order-Flow Momentum | `DIRECT_ALPHA` | `DirectAlphaModel` | M5 / M15 / H1 |
| `MODEL_10` | Causal Multi-Timeframe Lagged Cascade Trend Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | M15 + H1 / H1 + H4 |
| `MODEL_11` | Bollinger-Keltner Volatility Squeeze Release Alpha | `DIRECT_ALPHA` | `DirectAlphaModel` | M30 / H1 |
| `MODEL_12` | Rolling Hurst Exponent ($H_t$) Regime Gate | `FILTER_OVERLAY` | `FilterOverlayModel` | All TFs |
| `MODEL_13` | Kaufman Efficiency & Shannon Entropy Noise Gate | `FILTER_OVERLAY` | `FilterOverlayModel` | All TFs |
| `MODEL_14` | Causal 2-State Hamilton Markov Volatility Filter | `FILTER_OVERLAY` | `FilterOverlayModel` | H1 / H4 / D1 |
| `MODEL_15` | Session Liquidity & Spread-Quantile Cost Gate | `FILTER_OVERLAY` | `FilterOverlayModel` | M1 / M5 / M15 |
| `MODEL_16` | Fixed-Window Fractional Differentiation (FFD) | `FEATURE_TRANSFORMATION` | `FeatureTransformModel` | All TFs |
| `MODEL_17` | One-Sided Causal Polynomial Projection Denoiser | `FEATURE_TRANSFORMATION` | `FeatureTransformModel` | All TFs |
| `MODEL_18` | Causal Rolling Robust MAD & Winsorized Normalizer | `FEATURE_TRANSFORMATION` | `FeatureTransformModel` | All TFs |
| `MODEL_19` | Asymmetric GJR-GARCH(1,1) Volatility & Stop Engine | `VOLATILITY_RISK` | `VolatilityRiskModel` | H1 / H4 / D1 |
| `MODEL_20` | Yang-Zhang OHLC HAR-RV Volatility Forecaster | `VOLATILITY_RISK` | `VolatilityRiskModel` | M15 / H1 / D1 |

---

## Group I — Direct Alpha Models (`ModelRole.DIRECT_ALPHA`)

### `MODEL_01` — Ornstein-Uhlenbeck (OU) Exact Discrete AR(1) Mean Reversion
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Over trailing window $L$, fit exact discrete OU regression on log-prices $y_t = \ln C_t$:
  $$y_t = a_t + b_t y_{t-1} + \varepsilon_t, \qquad b_t = \frac{\sum_{i=t-L+1}^t (y_i - \bar{y}_t)(y_{i-1} - \bar{y}_{t-1})}{\sum_{i=t-L+1}^t (y_{i-1} - \bar{y}_{t-1})^2}$$
  Valid mean-reverting regime requires $0 < b_t < 1$, yielding half-life $\tau_t = -\frac{\ln 2}{\ln b_t}$, equilibrium $\mu_t = \frac{a_t}{1 - b_t}$, and stationary dispersion $\sigma_{\text{eq},t} = \hat{\sigma}_{\varepsilon,t} / \sqrt{1 - b_t^2}$.
  $$z_t = \frac{y_t - \mu_t}{\sigma_{\text{eq},t}}, \qquad s_t = \begin{cases} -\text{sign}(z_t), & |z_t| \ge z_{\text{entry}} \text{ and } \tau_t \le \tau_{\max} \\ 0, & |z_t| \le z_{\text{exit}} \text{ or } b_t \notin (0, 1) \end{cases}$$
- **Parameter Grid:** `L: [60, 120, 240]`, `z_entry: [1.75, 2.25, 2.75]`, `z_exit: [0.25, 0.50]`, `tau_max: [20, 50]`, `atr_sl_mult: [2.0, 3.0]`.

### `MODEL_02` — Kalman Filter Dynamic State-Space Trend & Slope Alpha
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** 2-D local linear trend state $x_t = [\text{level}_t, \text{slope}_t]^\top$ updated strictly via forward recursive predict-update steps using $y_t = \ln C_t$:
  $$\hat{x}_{t|t-1} = F \hat{x}_{t-1|t-1}, \quad P_{t|t-1} = F P_{t-1|t-1} F^\top + Q, \quad F = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$$
  $$K_t = P_{t|t-1} H^\top (H P_{t|t-1} H^\top + R)^{-1}, \quad \hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t(y_t - H \hat{x}_{t|t-1}), \quad H = [1, 0]$$
  Normalized slope t-statistic $z_{\text{slope},t} = \hat{x}_{t|t,2} / \sqrt{P_{t|t,22}}$; signal $s_t = \text{clip}(z_{\text{slope},t} / \kappa, -1, 1) \cdot \mathbb{I}(|z_{\text{slope},t}| \ge z_{\min})$. No Rauch-Tung-Striebel backward smoother is ever permitted.
- **Parameter Grid:** `q_level: [1e-5, 1e-4]`, `q_slope: [1e-6, 1e-5]`, `r_obs: [1e-3, 5e-3]`, `z_min: [1.0, 1.5, 2.0]`, `kappa: [2.5, 3.5]`.

### `MODEL_03` — Volatility-Scaled Multi-Horizon TSMOM Ensemble
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** For lookback horizons $k \in \mathcal{K} = \{k_1, k_2, k_3\}$ and trailing EWMA return volatility $\hat{\sigma}_t$ (decay $\lambda$):
  $$m_{t}^{(k)} = \frac{\ln(C_t / C_{t-k})}{\hat{\sigma}_t \sqrt{k}}, \qquad S_t = \frac{1}{|\mathcal{K}|}\sum_{k \in \mathcal{K}} \tanh\!\left(\frac{m_t^{(k)}}{c}\right), \qquad s_t = \begin{cases} \text{sign}(S_t), & |S_t| \ge \theta \\ 0, & \text{otherwise}\end{cases}$$
- **Parameter Grid:** `horizons: [(12, 48, 120), (24, 96, 240)]`, `ewma_span: [30, 60]`, `theta: [0.25, 0.45]`, `c: [1.5, 2.0]`.

### `MODEL_04` — Donchian-ATR Structural Breakout with Volatility Expansion
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Trailing high/low channel over $[t-L, t-1]$ (strictly excluding current bar $t$ from channel bounds):
  $$U_{t-1} = \max_{t-L \le i \le t-1} H_i, \qquad D_{t-1} = \min_{t-L \le i \le t-1} L_i, \qquad \text{ATR}_t = \text{EMA}_M(\text{TR}_t)$$
  Entry triggers at `Close(t)` when $C_t > U_{t-1}$ (Long, $+1$) or $C_t < D_{t-1}$ (Short, $-1$) conditioned on $\text{ATR}_t > \gamma \cdot \text{SMA}_{2M}(\text{ATR})_t$. Trailing exit on mid-channel $M_{t-1} = (U_{t-1}+D_{t-1})/2$.
- **Parameter Grid:** `L: [20, 55, 100]`, `M: [14, 28]`, `gamma: [0.95, 1.10]`, `sl_atr: [2.0, 3.0]`, `tp_atr: [3.0, 5.0]`.

### `MODEL_05` — Lo-MacKinlay Variance-Ratio $VR(q)$ Adaptive Switching Alpha
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Over rolling window $W$, compute $q$-period variance ratio of log-returns $r_t = \ln(C_t/C_{t-1})$:
  $$VR_t(q) = \frac{\text{Var}_W\!\left(\sum_{j=0}^{q-1} r_{t-j}\right)}{q \cdot \text{Var}_W(r_t)}$$
  When $VR_t(q) > 1 + \delta$ (positive serial correlation), activate trend signal $\text{sign}(C_t - \text{EMA}_L(C)_t)$; when $VR_t(q) < 1 - \delta$ (negative serial correlation), activate mean-reversion Z-score signal $-\text{sign}(z_t) \cdot \mathbb{I}(|z_t| \ge z_0)$; deadzone $[1-\delta, 1+\delta] \implies s_t = 0$.
- **Parameter Grid:** `q: [4, 8]`, `W: [80, 160]`, `delta: [0.10, 0.20]`, `L: [20, 40]`, `z0: [1.75, 2.25]`.

### `MODEL_06` — Session-Anchored Tick-VWAP Deviation Reversion
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Reset at UTC `00:00` session anchor $t_0(t)$. With typical price $P_i = (H_i + L_i + C_i)/3$ and tick volume $V_i$:
  $$\text{VWAP}_t = \frac{\sum_{i=t_0(t)}^t P_i V_i}{\sum_{i=t_0(t)}^t V_i}, \qquad \sigma_{\text{vwap},t}^2 = \frac{\sum_{i=t_0(t)}^t V_i (P_i - \text{VWAP}_t)^2}{\sum_{i=t_0(t)}^t V_i}$$
  $$z_t = \frac{C_t - \text{VWAP}_t}{\max(\sigma_{\text{vwap},t}, \epsilon)}, \qquad s_t = -\text{sign}(z_t)\cdot\mathbb{I}(|z_t| \ge z_{\text{in}})\cdot\mathbb{I}(t - t_0(t) \ge B_{\min})$$
- **Parameter Grid:** `z_in: [2.0, 2.5, 3.0]`, `b_min: [4, 12]`, `sl_sigma: [1.5, 2.5]`, `tp_sigma: [1.5, 2.0]`.

### `MODEL_07` — Symmetric CUSUM Structural Break & Drift Alpha
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Standardized return innovations $e_t = r_t / \hat{\sigma}_{t-1}$ accumulated via symmetric Page-CUSUM filter with threshold $h$:
  $$S_t^+ = \max(0, S_{t-1}^+ + e_t - \nu), \qquad S_t^- = \min(0, S_{t-1}^- + e_t + \nu)$$
  Break event triggers $+1$ when $S_t^+ \ge h$ (resetting $S_t^+ = 0$) and $-1$ when $S_t^- \le -h$ (resetting $S_t^- = 0$), held for fixed horizon $K$ bars or ATR stop.
- **Parameter Grid:** `vol_span: [30, 60]`, `nu: [0.0, 0.1]`, `h: [2.5, 4.0, 5.5]`, `hold_bars: [6, 12, 24]`.

### `MODEL_08` — Causal Rolling Quantile Tail-Channel Alpha
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Empirical trailing quantiles $Q_{\alpha,t} = \text{Quantile}(\{C_{t-L+1},\dots,C_t\}, \alpha)$ and $Q_{1-\alpha,t}$ with IQR scale $\text{IQR}_t = Q_{0.75,t} - Q_{0.25,t}$.
  Breakout mode ($\text{mode}=+1$) enters on upper/lower tail exceedance $C_t > Q_{1-\alpha,t}$ / $C_t < Q_{\alpha,t}$; reversion mode ($\text{mode}=-1$) fades tail spikes when $\text{IQR}_t / \text{Med}_t < \rho_{\max}$.
- **Parameter Grid:** `L: [50, 100, 200]`, `alpha: [0.05, 0.10]`, `mode: [1, -1]`, `sl_iqr_mult: [1.5, 2.5]`.

### `MODEL_09` — Bulk-Volume-Classified (BVC) Order-Flow Imbalance Momentum
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Causal bar buy-volume fraction estimated via standardized close-to-close return CDF $\Phi$:
  $$\hat{V}_t^{\text{buy}} = V_t \cdot \Phi\!\left(\frac{C_t - C_{t-1}}{\hat{\sigma}_{\Delta C, t}}\right), \quad \text{OFI}_t = \frac{\sum_{i=t-L+1}^t (2\hat{V}_i^{\text{buy}} - V_i)}{\sum_{i=t-L+1}^t V_i}$$
  Signal $s_t = \text{sign}(\text{OFI}_t) \cdot \mathbb{I}(|\text{OFI}_t| \ge \tau_{\text{ofi}})$.
- **Parameter Grid:** `L: [12, 24, 48]`, `sigma_span: [30, 60]`, `tau_ofi: [0.15, 0.25, 0.35]`, `sl_atr: [2.0, 3.0]`.

### `MODEL_10` — Causal Multi-Timeframe Lagged Cascade Trend Alpha
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Synthesizes higher-timeframe trend directly from trailing base bars (e.g. $4\times$ or $16\times$ lookback EMAs on base series) so **no incomplete higher-timeframe bar close is ever peeked**:
  $$T_t^{\text{fast}} = \text{EMA}_{L_f}(C)_t - \text{EMA}_{L_s}(C)_t, \qquad T_t^{\text{macro}} = \text{EMA}_{k L_f}(C)_t - \text{EMA}_{k L_s}(C)_t$$
  $$s_t = \text{sign}(T_t^{\text{fast}}) \cdot \mathbb{I}\!\left(\text{sign}(T_t^{\text{fast}}) = \text{sign}(T_t^{\text{macro}})\right) \cdot \mathbb{I}\!\left(\frac{|T_t^{\text{fast}}|}{\text{ATR}_t} \ge \eta\right)$$
- **Parameter Grid:** `L_f: [8, 16]`, `L_s: [24, 48]`, `k_mult: [4, 12]`, `eta: [0.3, 0.6]`.

### `MODEL_11` — Bollinger-Keltner Volatility Squeeze Release Alpha
- **Class:** `DirectAlphaModel` (`DIRECT_ALPHA`)
- **Formulation:** Bollinger half-width $B_t = k_{\text{bb}} \cdot \text{Std}_L(C)_t$ vs Keltner half-width $K_t = k_{\text{kc}} \cdot \text{ATR}_L(t)$. Squeeze state $\text{Sq}_t = \mathbb{I}(B_t < K_t)$. Release fires at bar $t$ if $\text{Sq}_t = 0$ while $\sum_{j=1}^{M} \text{Sq}_{t-j} \ge M_{\min}$, entering in direction of causal linear-regression momentum slope $\beta_L(C)_t$.
- **Parameter Grid:** `L: [20, 40]`, `k_bb: [2.0]`, `k_kc: [1.5, 1.75]`, `M_min: [3, 6]`, `sl_atr: [2.0, 3.0]`.

---

## Group II — Regime & Microstructure Filter Overlays (`ModelRole.FILTER_OVERLAY`)

### `MODEL_12` — Rolling Hurst Exponent ($H_t$) Regime Gate
- **Class:** `FilterOverlayModel` (`FILTER_OVERLAY`)
- **Formulation:** Over trailing window $L$, compute log rescaled range $(R/S)_t$ across sub-lags to estimate $H_t \in (0, 1)$.
  For trend models: $g_t = \mathbb{I}(H_t \ge H_{\text{trend}})$; for mean-reversion models: $g_t = \mathbb{I}(H_t \le H_{\text{mr}})$.
- **Parameter Grid:** `L: [100, 200]`, `H_trend: [0.53, 0.58]`, `H_mr: [0.42, 0.47]`.

### `MODEL_13` — Kaufman Efficiency Ratio & Shannon Entropy Noise Gate
- **Class:** `FilterOverlayModel` (`FILTER_OVERLAY`)
- **Formulation:**
  $$ER_t = \frac{|C_t - C_{t-L}|}{\sum_{i=t-L+1}^t |C_i - C_{i-1}|} \in [0, 1], \qquad \mathcal{H}_t = -\sum_{b=1}^B p_{b,t} \ln p_{b,t} / \ln B$$
  where $p_{b,t}$ are trailing empirical bin frequencies of sign/return quantiles Fitted on IS bin edges. Gate $g_t = \mathbb{I}(ER_t \ge er_{\min}) \cdot \mathbb{I}(\mathcal{H}_t \le h_{\max})$.
- **Parameter Grid:** `L: [20, 40, 80]`, `B: [5]`, `er_min: [0.20, 0.35]`, `h_max: [0.88, 0.95]`.

### `MODEL_14` — Causal 2-State Hamilton Markov Volatility Filter
- **Class:** `FilterOverlayModel` (`FILTER_OVERLAY`)
- **Formulation:** Parameters $\hat{\theta} = (\mu_0, \mu_1, \sigma_0^2, \sigma_1^2, p_{00}, p_{11})$ estimated **exclusively on In-Sample** (`fit_in_sample`). At test/OOS bar $t$, run strictly Hamilton's forward filter recursion (ZERO Kim backward smoothing!):
  $$\xi_{t|t-1} = P^\top \xi_{t-1|t-1}, \qquad \xi_{t|t} = \frac{\xi_{t|t-1} \odot \eta_t}{\mathbf{1}^\top (\xi_{t|t-1} \odot \eta_t)}$$
  where $\eta_{t,j} = \mathcal{N}(r_t \mid \mu_j, \sigma_j^2)$. Emits calm-regime probability gate $g_t = \mathbb{I}(\xi_{t|t, \text{low-vol}} \ge p_{\min})$ (or continuous $\xi_{t|t,\text{low-vol}}$).
- **Parameter Grid:** `p_min: [0.55, 0.70]`, `continuous_gate: [True, False]`.

### `MODEL_15` — Session Liquidity & Spread-Quantile Microstructure Gate
- **Class:** `FilterOverlayModel` (`FILTER_OVERLAY`)
- **Formulation:** Blocks entries during rollover illiquidity (`21:00–23:00 UTC`) or whenever current bar spread exceeds IS-calibrated $q$-quantile spread ceiling $S_{\max}^{(q)}$:
  $$g_t = \mathbb{I}(\text{hour}_{\text{UTC}}(t) \notin \{21, 22\}) \cdot \mathbb{I}(\text{spread}_t \le S_{\max}^{(q)})$$
- **Parameter Grid:** `spread_quantile_cap: [0.90, 0.95]`, `block_rollover_hours: [True]`.

---

## Group III — Causal Feature Transformations (`ModelRole.FEATURE_TRANSFORMATION`)

### `MODEL_16` — Fixed-Window Fractional Differentiation (FFD, López de Prado)
- **Class:** `FeatureTransformModel` (`FEATURE_TRANSFORMATION`)
- **Formulation:** Causal binomial weights $\omega_0 = 1$, $\omega_k = -\omega_{k-1} \frac{d - k + 1}{k}$ truncated at fixed lag $K(d, \tau)$ where $|\omega_K| < \tau$:
  $$\tilde{y}_t^{(d)} = \sum_{k=0}^{K} \omega_k \ln C_{t-k}, \qquad t \ge K$$
  Optimal minimum $d^* \in \{0.1, 0.2, \dots, 0.8\}$ achieving ADF stationarity ($p < 0.05$) is selected **strictly on In-Sample** in `fit_in_sample`.
- **Parameter Grid:** `d_candidates: [0.2, 0.35, 0.5, 0.65]`, `weight_cutoff_tau: [1e-4, 1e-3]`.

### `MODEL_17` — One-Sided Causal Polynomial Projection Denoiser
- **Class:** `FeatureTransformModel` (`FEATURE_TRANSFORMATION`)
- **Formulation:** Fits degree-$p$ polynomial by OLS over trailing window $\{y_{t-L+1}, \dots, y_t\}$ and evaluates the fitted polynomial & first derivative **at the right endpoint $t$** via fixed causal convolution weights $w \in \mathbb{R}^L$:
  $$\hat{y}_t = \sum_{j=0}^{L-1} w_j^{(0)} y_{t-j}, \qquad \hat{y}'_t = \sum_{j=0}^{L-1} w_j^{(1)} y_{t-j}$$
  Strictly one-sided ($j \ge 0$); centered Savitzky-Golay is prohibited.
- **Parameter Grid:** `L: [15, 31, 63]`, `poly_order: [2, 3]`.

### `MODEL_18` — Causal Rolling Robust MAD & Winsorized Normalizer
- **Class:** `FeatureTransformModel` (`FEATURE_TRANSFORMATION`)
- **Formulation:** For any raw causal feature $x_t$, compute trailing median $m_t = \text{Med}_L(x)_t$ and median absolute deviation $\text{MAD}_L(x)_t = \text{Med}_L(|x - m_t|)_t$:
  $$z_t^{\text{rob}} = \text{clip}\!\left(\frac{x_t - m_t}{1.4826 \cdot \max(\text{MAD}_L(x)_t, \epsilon_0)}, -c_{\max}, c_{\max}\right)$$
  where floor $\epsilon_0$ is calibrated strictly on `is_bars`.
- **Parameter Grid:** `L: [60, 120, 250]`, `c_max: [3.5, 5.0]`.

---

## Group IV — Conditional Volatility & Risk Models (`ModelRole.VOLATILITY_RISK`)

### `MODEL_19` — Asymmetric GJR-GARCH(1,1) Conditional Volatility Engine
- **Class:** `VolatilityRiskModel` (`VOLATILITY_RISK`)
- **Formulation:** Parameters $(\omega, \alpha, \gamma, \beta)$ with $\omega > 0$, $\alpha, \beta \ge 0$, $\alpha + \frac{1}{2}\gamma + \beta < 1$ estimated by QMLE **exclusively on In-Sample** (`fit_in_sample`). Causal 1-step-ahead conditional variance forecast at `Close(t)` for bar $t+1$:
  $$\varepsilon_t = r_t - \hat{\mu}_{\text{IS}}, \qquad \hat{\sigma}_{t+1|t}^2 = \omega + \left(\alpha + \gamma \mathbb{I}(\varepsilon_t < 0)\right)\varepsilon_t^2 + \beta \hat{\sigma}_{t|t-1}^2$$
  Converted to price units $\hat{\sigma}_{P, t+1|t} = C_t \cdot \hat{\sigma}_{t+1|t}$ for `Open(t+1)` position sizing and dynamic stops.
- **Parameter Grid:** `vol_floor_bps: [2.0, 5.0]`, `sl_sigma_mult: [2.0, 3.0]`.

### `MODEL_20` — Yang-Zhang OHLC Range-Based HAR-RV Volatility Forecaster
- **Class:** `VolatilityRiskModel` (`VOLATILITY_RISK`)
- **Formulation:** Causal single-bar & rolling Yang-Zhang variance combining overnight jump $o_t = \ln(O_t/C_{t-1})$, open-to-close $c_t = \ln(C_t/O_t)$, and Rogers-Satchell intrabar variance $rs_t = \ln(H_t/C_t)\ln(H_t/O_t) + \ln(L_t/C_t)\ln(L_t/O_t)$:
  $$\hat{v}_t^{\text{YZ}} = \sigma_{o,t}^2 + k \sigma_{c,t}^2 + (1-k)\overline{rs}_t$$
  Heterogeneous Autoregressive (Corsi HAR) linear projection fitted **exclusively on In-Sample** over short/medium/long horizons $(h_1, h_2, h_3)$:
  $$\ln \hat{v}_{t+1|t} = \hat{\beta}_0 + \hat{\beta}_1 \ln \bar{v}_{t}^{(h_1)} + \hat{\beta}_2 \ln \bar{v}_{t}^{(h_2)} + \hat{\beta}_3 \ln \bar{v}_{t}^{(h_3)}$$
- **Parameter Grid:** `yz_window: [14, 24]`, `har_lags: [(1, 6, 24), (4, 24, 120)]`.

---

## `LOW_SAMPLE` Regime Protocol (`US500r`, `USTECr`)
Because `US500r` and `USTECr` span `2025-06-22 -> 2026-12-09` (~17.5 months):
1. D1 parameter grids with lookbacks $L > 100$ are disabled on D1 (use M15, M30, H1, or H4).
2. Purged Walk-Forward automatically caps at `n_folds = 3` with adaptive proportional embargo (`data_loader.py` & `walk_forward.py`).
3. Hyperparameter combinations are restricted to $\le 6$ grid points per model to prevent small-sample selection bias.
