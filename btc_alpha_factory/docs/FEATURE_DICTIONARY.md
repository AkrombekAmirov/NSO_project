# BTC Alpha Factory — Canonical Order Flow & Microstructure Feature Dictionary

- **Instrument:** `BTCUSDT` UM Perpetual Futures (`data.binance.vision/data/futures/um`)
- **Timezone & Alignment:** Strictly UTC `[t, t + Δt)` left-closed, right-open bar truncation (`dt.truncate(tf)`).
- **Causality Contract:** Every bar and feature value at timestamp `t` uses strictly trades executing in `[t_start, t_close)` and historical bars `<= t`. Zero centered windows, zero future shifts, zero full-sample normalization.

---

## 1. Canonical Order Flow Base Bar Columns (`20` Columns)

| # | Column | Polars Dtype | GPU Tensor | Units | Exact Mathematical / Microstructure Definition |
|---:|---|---|---|---|---|
| 1 | `timestamp` | `Datetime('us','UTC')` | `timestamp_ms` (`int64`) | UTC epoch | Bar opening boundary `floor(transact_time_ms, Δt)` |
| 2 | `open` | `Float64` | `ohlcv_delta[:,0]` | USDT | First `aggTrade` price in `[t, t+Δt)` |
| 3 | `high` | `Float64` | `ohlcv_delta[:,1]` | USDT | Maximum `aggTrade` price in `[t, t+Δt)` |
| 4 | `low` | `Float64` | `ohlcv_delta[:,2]` | USDT | Minimum `aggTrade` price in `[t, t+Δt)` |
| 5 | `close` | `Float64` | `ohlcv_delta[:,3]` | USDT | Last `aggTrade` price in `[t, t+Δt)` |
| 6 | `volume` | `Float64` | `ohlcv_delta[:,4]` | BTC | $\sum_i q_i = V_{\text{buy}} + V_{\text{sell}}$ |
| 7 | `quote_volume` | `Float64` | — | USDT | $\sum_i p_i q_i$ (total traded USD notional) |
| 8 | `buy_volume` | `Float64` | — | BTC | Taker Buy volume ($\sum_{i:\neg\text{is\_buyer\_maker}} q_i$, aggressive market buys lifting Ask) |
| 9 | `sell_volume` | `Float64` | — | BTC | Taker Sell volume ($\sum_{i:\text{is\_buyer\_maker}} q_i$, aggressive market sells hitting Bid) |
| 10 | `buy_quote_volume` | `Float64` | — | USDT | $\sum_{i:\neg\text{is\_buyer\_maker}} p_i q_i$ |
| 11 | `sell_quote_volume` | `Float64` | — | USDT | $\sum_{i:\text{is\_buyer\_maker}} p_i q_i$ |
| 12 | `trade_count` | `UInt32` | — | count | Number of `aggTrades` inside bar |
| 13 | `buy_trade_count` | `UInt32` | — | count | Count of taker buy `aggTrades` |
| 14 | `sell_trade_count` | `UInt32` | — | count | Count of taker sell `aggTrades` |
| 15 | `whale_buy_volume` | `Float64` | — | BTC | $\sum_{i:\neg\text{is\_buyer\_maker} \land p_i q_i \ge \$100\text{k}} q_i$ |
| 16 | `whale_sell_volume` | `Float64` | — | BTC | $\sum_{i:\text{is\_buyer\_maker} \land p_i q_i \ge \$100\text{k}} q_i$ |
| 17 | `whale_trade_count` | `UInt32` | — | count | Count of `aggTrades` with notional $p_i q_i \ge \$100,000$ |
| 18 | `delta` | `Float64` | `ohlcv_delta[:,5]` | BTC | $\Delta_t = V_{\text{buy},t} - V_{\text{sell},t}$ |
| 19 | `quote_delta` | `Float64` | — | USDT | $\Delta^{\$}_t = Q_{\text{buy},t} - Q_{\text{sell},t}$ |
| 20 | `vwap` | `Float64` | — | USDT | $\text{VWAP}_t = Q_t / \max(V_t, 10^{-12})$ |

---

## 2. Derived Institutional Order Flow & Microstructure Features (`18` Columns -> `features` CUDA Tensor `float32`)

| Tensor Idx | Column | Formula (`<= t` strictly causal) | Range / Units | Microstructure Signal Interpretation |
|---:|---|---|---|---|
| `0` | `ret_1` | $\ln(C_t / C_{t-1})$ (`0.0` at $t=0$) | log return | Bar-to-bar logarithmic price return |
| `1` | `log_vol` | $\ln(\max(V_t, 10^{-12}))$ | log BTC | Log-compressed base trading activity |
| `2` | `ofi_ratio` | $\Delta_t / (V_t + \varepsilon)$ | $[-1, +1]$ | Normalized bar Order Flow Imbalance |
| `3` | `imbalance_flag` | $+1$ if $V_{\text{buy}}/V_{\text{sell}} \ge 3.0$; $-1$ if inverse $\ge 3.0$; else $0$ | $\{-1, 0, +1\}$ | Discrete 3:1 aggressive directional sweep flag |
| `4` | `cvd` | $\sum_{k=0}^{t} \Delta_k$ | BTC | Cumulative Volume Delta *(Note: unbounded drift; models should prefer rolling `cvd_*` or first differences)* |
| `5` | `cvd_15` | $\sum_{k=t-14}^{t} \Delta_k$ | BTC | Short-horizon 15-bar cumulative order flow pressure |
| `6` | `cvd_60` | $\sum_{k=t-59}^{t} \Delta_k$ | BTC | Medium-horizon 60-bar cumulative order flow pressure |
| `7` | `cvd_240` | $\sum_{k=t-239}^{t} \Delta_k$ | BTC | Macro-intraday 240-bar cumulative order flow pressure |
| `8` | `cvd_zscore_60` | $(\text{CVD}_{60,t} - \mu_{60}(\text{CVD}_{60})) / (\sigma_{60}(\text{CVD}_{60}) + \varepsilon)$ | Z-score | Causal standardized 60-bar CVD regime extremity |
| `9` | `cvd_zscore_240` | $(\text{CVD}_{240,t} - \mu_{240}(\text{CVD}_{240})) / (\sigma_{240}(\text{CVD}_{240}) + \varepsilon)$ | Z-score | Causal standardized 240-bar CVD regime extremity |
| `10` | `whale_delta` | $(W_{\text{buy},t} - W_{\text{sell},t}) / (V_t + \varepsilon)$ | $[-1, +1]$ | Institutional (`>= $100k`) net directional volume share |
| `11` | `whale_ratio` | $(W_{\text{buy},t} + W_{\text{sell},t}) / (V_t + \varepsilon)$ | $[0, 1]$ | Fraction of bar volume executed by `>= $100k` prints |
| `12` | `absorption_score` | $\min\!\left(100, \frac{(|\Delta_t|/V_t)\cdot(V_t/\overline{V}_{60,t})}{|C_t - O_t|/C_t + 10^{-4}}\right)$ | $[0, 100]$ | Limit-order absorption (heavy directional aggression failing to move price) |
| `13` | `vwap_dev_bps` | $10^4 \cdot (C_t - \text{VWAP}_t) / (\text{VWAP}_t + \varepsilon)$ | bps | Intrabar close dislocation vs volume-weighted execution price |
| `14` | `avg_trade_size` | $V_t / \max(N_t, 1)$ | BTC / trade | Mean `aggTrade` clip size (institutional block activity proxy) |
| `15` | `vpin_proxy_60` | $\left(\sum_{k=t-59}^t |\Delta_k|\right) / \left(\sum_{k=t-59}^t V_k + \varepsilon\right)$ | $[0, 1]$ | 60-bar Order Flow Toxicity (time-bucket VPIN approximation) |
| `16` | `rv_15` | $\sqrt{15}\cdot \text{std}_{15}(r_t)$ | log vol | 15-bar realized return volatility |
| `17` | `rv_60` | $\sqrt{60}\cdot \text{std}_{60}(r_t)$ | log vol | 60-bar realized return volatility |
