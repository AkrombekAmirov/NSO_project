# NSO QUANT ALPHA — UNIFIED ORDER FLOW & INSTITUTIONAL EXECUTION ARCHITECTURE (`architecture.md`)

- **Document Status:** Single Source of Truth (SSOT) for Autonomous Execution (**Antigravity**)
- **Repository Baseline:** `NSO_project` | Branch: `feature/next_001` | Commit: `46a7fd3f6c00a28a544dd8a9a82d1094a6910b70`
- **Target Runtime Hardware:** Windows 11/10 (`.\venv\Scripts\python.exe`), `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4 GB` VRAM, `cuda:0`, `torch 2.14.1+cu126`, `float32` contiguous) with deterministic CPU fallback
- **Execution Safety Posture:** Strict **SHADOW-FIRST** and **Exness MT5 DEMO-LOCKED** (`SecurityViolationError` invariant); zero live real-money routing until explicit multi-gate promotion

---

## SECTION 1: Executive Diagnosis & System Unification Blueprint

### 1.1 Forensic Audit Findings (`feature/next_001` @ `46a7fd3`)

Cross-referencing `reports/final_research_report.md`, `reports/statistical_audit/multiple_testing_summary.md`, `reports/statistical_audit/post_fix_portfolio_audit.md`, `btc_alpha_factory/docs/MILESTONE_00_DATA_SEMANTICS_AUDIT.md`, `src/`, and `btc_alpha_factory/` reveals four structural realities that dictate this unification:

1. **Broker Bar Alpha Ceiling & Multiple-Testing Attrition (`src/models/model_01..20.py`):**
   - Across `N = 266` audited runs (`192` unique `Model × Instrument × TF` configurations under `FINAL_COST_VERIFIED_MODE`), only **`2 / 192` (`1.04%`)** achieved `PASSED` (`MODEL_03 XAUUSD H4`: `OOS PF 1.8823`, `WRC p = 0.0325`, `PBO = 0.1828`; `MODEL_08 XAUUSD H4`: `OOS PF 2.0119`, `OOS Max DD 2.97%`, `PBO = 0.2686`).
   - `127` configs (`66.15%`) failed net of Exness Raw Spread costs (`$7.00/lot` commission + spread + swap + slippage), `22` (`11.46%`) were deflated by DSR/WRC/PBO, and `21` (`10.94%`) failed `MIN_STATISTICAL_OOS_TRADES = 30` (including `MODEL_16` uncentered FFD `1-trade` bug and `MODEL_01` OU `5` OOS trades).
   - **Critical Failure Mode:** `MODEL_06` (un-gated Tick-VWAP reversion) failed `0 / 6` instruments (`OOS Sharpe -0.82` to `-2.02`) because broker OHLCV lacks aggressive taker vs passive limit-order separation; `EURUSDr` and `GBPUSDr` failed completely due to high friction-to-range ratios.
2. **Post-Fix HAR-RV Degradation Diagnosis (`post_fix_portfolio_audit.md`):**
   - Fixing `SHADOWED_BY_BASE_SL_PRECEDENCE` in `RiskEngine.compute_order_lots` improved `SA_02` (`XAUUSD H4` Full Net `$4,051 -> $7,510`) and `SA_03` (`XAUUSD H1` OOS Net `$3,217 -> $7,127`), **but degraded Portfolio A OOS Sharpe from `1.8712` (`DSR 0.9847`) to `0.9597` (`DSR 0.7618`)** and **broke `SA_05` (`NAS100 M15`: OOS Sharpe `1.3268 -> 0.2294`, OOS PF `0.9969`, OOS Net `-$64.62`)**.
   - **Root Cause:** Unbounded inverse-volatility sizing (`1 / sigma_HAR_RV`) without a Meta-Labeling edge probability $p_t$ and without a volatility floor over-leverages low-volatility chop regimes where pure price-bar signals suffer false breakouts.
3. **Production-Grade Infrastructure Already Exists (`src/live/` & `btc_alpha_factory/`):**
   - `src/live/` already implements institutional-grade decoupled SQLite WAL IPC (`SubAccountLedger`), DEMO-locked MT5 connectivity (`MT5Gateway`), 5 pre-trade risk guards + TCA CSV logger (`ExecutionTCAEngine`), 16,384-path Student-$t$ ($\nu=6$) CUDA Cholesky VaR/CVaR + Mahalanobis turbulence (`GPURegimeAndMonteCarloScanner`), Page-Hinkley + Rolling Z-score drift quarantine (`OnlineDriftMonitor`), and a non-blocking Tkinter operator GUI (`OperatorControlCenterApp`).
   - `btc_alpha_factory/` already holds verified ZSTD Parquet bars & 18 causal Order Flow features across all 7 timeframes (`1m`..`1d`, zero NaNs/nulls, zero VWAP/volume accounting errors), `float32` CUDA `to_gpu_tensors` + zero-copy `iter_sliding_windows_gpu`, and an atomic SHA-256 checkpoint engine (`ProjectStateManager`, `MILESTONE_00` verified at `CP_003_20261210T131232Z_MILESTONE_00_COMPLETE`).
4. **Forensic Data Semantics Hazards (`MILESTONE_00_DATA_SEMANTICS_AUDIT.md`):**
   - **29-Day Shard Discontinuity:** `BTCUSDT-1m-2025-11-01.parquet` (1,440 bars) jumps 29 days to `2025-12-01 00:00:00 UTC`. All Phase 2 training/evaluation MUST filter `start="2025-12-01"` (`538,533` contiguous `1m` bars through `2026-12-09`) unless November 2025 is backfilled.
   - **28-Minute Exchange Maintenance Halt:** `2026-10-27 00:02:00 UTC -> 2026-10-27 00:30:00 UTC` (genuine Binance UM halt, zero synthetic bars). All rolling/barrier operators MUST enforce an explicit `gap_reset_mask`.
   - **IEEE-754 `float32` Precision Hazard on `cvd` (index `4`):** Cumulative `cvd` reaches `-157,307.24 BTC` (ULP `~0.0156 BTC`). Post-transfer differencing of `float32` `cvd` on GPU is strictly forbidden; models must consume bounded windows (`cvd_15`, `cvd_60`, `cvd_240`, `ofi_ratio`) or `ohlcv_delta[:, 5]`.

### 1.2 Keep, Refactor & Deprecate Matrix

| Disposition | Existing Modules / Assets | Engineering Rationale & Action |
|---|---|---|
| **KEEP & REUSE (Zero Regression)** | `src/live/mt5_gateway.py`, `src/live/sub_account_ledger.py`, `src/live/execution_tca_engine.py`, `src/validation/multiple_testing.py`, `src/validation/leakage_tests.py`, `btc_alpha_factory/src/downloader.py`, `btc_alpha_factory/src/processor.py`, `btc_alpha_factory/src/features.py`, `btc_alpha_factory/src/state_manager.py`, all 58 existing `pytest` cases | Battle-tested institutional safety locks (`SecurityViolationError`, WAL SQLite idempotency, DSR/PBO/WRC/HAC/BH-FDR, 5-point anti-leakage gate, verified Polars streaming Order Flow pipeline, SHA-256 checkpointing). |
| **REFACTOR & EXTEND (Additive, Backward-Compatible)** | `btc_alpha_factory/src/dataloader.py`, `src/live/portfolio_allocator.py`, `src/live/gpu_risk_scanner.py`, `src/live/drift_monitor.py`, `src/live/engine_daemon.py`, `src/gui/control_center.py`, `src/engine/risk_engine.py` | Add contiguous `start="2025-12-01"` + `gap_reset_mask` to `dataloader.py`; add Fractional Kelly meta-probability `p_t` & `BTCUSDT` sleeve support (`SA_06..SA_09`) + `sigma_floor` to `PortfolioAllocator`/`RiskEngine`; add `BTCUSDT` 4th asset + CVaR throttle to `GPURegimeAndMonteCarloScanner`; add Feature PSI alongside Page-Hinkley in `OnlineDriftMonitor`; hot-reload atomic `leaderboard.json` artifacts in `engine_daemon.py` & display BTC Order Flow / Regime / Meta-$p_t$ telemetry in `control_center.py`. |
| **RETAIN AS LEGACY SLEEVES (Capped)** | `src/models/model_03.py`, `model_08.py`, `model_10.py`, `model_11.py`, `model_13.py`, `model_14.py`, `model_15.py`, `model_18.py`, `model_20.py` | Keep `SA_01..SA_04` operational for cross-asset Gold/Index diversification (`r ≈ 0` vs BTC) and reuse `MODEL_14`/`MODEL_18`/`MODEL_20` mathematical primitives. |
| **DEPRECATE FROM CAPITAL DEPLOYMENT** | `model_01.py`, `model_04.py`, `model_05.py`, `model_06.py`, `model_07.py` (`SA_05` post-fix PF `0.9969`), `model_09.py`, `model_16.py`, `model_19.py`, all `EURUSDr` & `GBPUSDr` configs | Keep source & unit tests intact for backward compatibility (`58` pytest tests), but permanently exclude from live capital allocation and `leaderboard.json` promotion. |

### 1.3 Unified Repository Layout & Non-Blocking System Topology

```text
NSO_project/
├── architecture.md                              # THIS SSOT DOCUMENT
├── pytest.ini                                   # Unified test discovery (preserves all 58 legacy+factory tests)
├── data/
│   ├── metadata/                                # Canonical MT5 instrument/cost registries (KEEP)
│   └── live_state/
│       ├── quant_ledger.db                      # WAL SQLite IPC shared by engine_daemon <-> control_center (KEEP)
│       └── tca_execution_log.csv                # Post-trade TCA & impact telemetry (EXTEND with crypto/impact cols)
├── btc_alpha_factory/                           # 24/7 GPU RESEARCH FACTORY (OFFLINE / ASYNC PROCESS)
│   ├── config.py                                # FactoryConfig + Phase 2 research/CV/VRAM parameters
│   ├── main.py                                  # Typer CLI: ingest, verify, resume-audit, research-run, export-artifacts
│   ├── docs/                                    # FEATURE_DICTIONARY.md, MILESTONE_00..04 reports
│   ├── project_state/                           # Autonomous checkpoint JSON/MD state (7 mandatory files)
│   ├── checkpoints/                             # SHA-256 source/test/report snapshots (no git dependency)
│   ├── results/                                 # ATOMIC ARTIFACT BOUNDARY (READ-ONLY FOR src/live/)
│   │   ├── leaderboard.json                     # Atomic-swapped SSOT model contract consumed by src/live/ & GUI
│   │   └── artifacts/<model_version>/           # Frozen HMM params, LightGBM/TCN weights, PSI baselines, SHA-256
│   ├── src/
│   │   ├── downloader.py, processor.py, features.py, dataloader.py, state_manager.py
│   │   ├── alphas/                              # Layer 1: base.py, registry.py, alpha_01..05.py
│   │   ├── regime/                              # Layer 2: online_hmm.py (4-state causal Hamilton GPU HMM)
│   │   ├── backtest/                            # Layer 3A: gpu_triple_barrier.py, purged_wfa.py, cost_model.py
│   │   ├── meta/                                # Layer 3B: meta_labeler.py (LightGBM + TCN-Attn + calibration)
│   │   └── validation/                          # Layer 3C: gates.py (reuses src/validation/multiple_testing.py)
│   └── tests/                                   # Phase 1 + Phase 2 unit, causality, parity, barrier, contract tests
└── src/                                         # LIVE / SHADOW EXECUTION STACK (ISOLATED PROCESS)
    ├── engine/                                  # RiskEngine, ExecutionEngine, CostEngine, WalkForward (KEEP/EXTEND)
    ├── validation/                              # leakage_tests.py, multiple_testing.py (SHARED BY BOTH STACKS)
    ├── models/                                  # Legacy model_01..20.py (KEEP for SA_01..04 + regression tests)
    ├── live/
    │   ├── mt5_gateway.py                       # Exness DEMO-locked gateway (KEEP)
    │   ├── crypto_market_feed.py                # NEW: Live Binance UM aggTrades -> 1m/5m/15m Polars Order Flow bars
    │   ├── artifact_loader.py                   # NEW: Atomic SHA-256 verified hot-loader for results/leaderboard.json
    │   ├── portfolio_allocator.py               # EXTEND: Vol-Targeted Fractional Kelly + HAR-RV + 2% SL + CVaR cap
    │   ├── gpu_risk_scanner.py                  # EXTEND: 4-asset (XAU/US500/USTEC/BTC) 16k-MC VaR/CVaR throttle
    │   ├── drift_monitor.py                     # EXTEND: Page-Hinkley + Rolling Z + Feature PSI auto-quarantine
    │   ├── execution_tca_engine.py              # EXTEND: Maker/taker fee + sqrt-impact TCA attribution
    │   ├── sub_account_ledger.py                # EXTEND: Dynamic SA_06..SA_09 Order Flow sleeve registration
    │   └── engine_daemon.py                     # EXTEND: Consumes leaderboard.json artifacts in SHADOW/LIVE_DEMO
    └── gui/
        └── control_center.py                    # EXTEND: Displays Regime P(S_t), Meta p_t, PSI health, BTC sleeves
```

### 1.4 Data-Flow & Process Isolation Diagram

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│            PROCESS A: 24/7 GPU RESEARCH FACTORY (btc_alpha_factory/main.py)            │
│      [OS Priority: BELOW_NORMAL | CUDA VRAM Cap: <= 1.8 GB via set_per_process_...]    │
│                                                                                        │
│  Binance UM aggTrades (.zip)                                                           │
│       │                                                                                │
│       ▼  Polars Streaming (processor.py + features.py -> 18 causal columns, ZSTD)      │
│  data/features/BTCUSDT/{1m,5m,15m,1h}/BTCUSDT-*-features.parquet (start>=2025-12-01)   │
│       │                                                                                │
│       ▼  dataloader.py -> CUDA float32 (B,T,18) + ohlcv_delta (B,T,6) + gap_reset_mask │
│  ┌──────────────────────┐   ┌────────────────────────┐   ┌──────────────────────────┐  │
│  │ Layer 1: 5 Alpha     │──▶│ Layer 2: Causal 4-State│──▶│ Layer 3A: CUDA Vectorized│  │
│  │ Families (alpha_01..5│   │ Online HMM P(S_t|F_t)  │   │ Triple-Barrier (1024 cfg)│  │
│  └──────────────────────┘   └────────────────────────┘   └────────────┬─────────────┘  │
│                                                                       │                │
│  ┌──────────────────────┐   ┌────────────────────────┐                ▼                │
│  │ Hard Statistical Gate│◀──│ Layer 3B: Meta-Labeler │◀── Purged & Embargoed WFA Splits│
│  │ DSR>=0.95, PBO<=0.30 │   │ LightGBM / TCN p_t     │    (Leakage Gate Verified)      │
│  └──────────┬───────────┘   └────────────────────────┘                                 │
│             │  ATOMIC WRITE (.tmp -> fsync -> SHA-256 -> os.replace)                   │
└─────────────┼──────────────────────────────────────────────────────────────────────────┘
              ▼
   ╔══════════════════════════════════════════════════════════════════════╗
   ║  IMMUTABLE ARTIFACT CONTRACT: btc_alpha_factory/results/             ║
   ║  leaderboard.json + artifacts/<ver>/{hmm.pt, meta.lgb, psi.json}     ║
   ╚══════════════════════════════════════════════════════════════════════╝
              │  READ-ONLY POLL (every 60s on closed bar boundary, SHA-256 verified)
              ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│            PROCESS B: LIVE / SHADOW EXECUTION DAEMON (src/live/engine_daemon.py)       │
│        [CUDA VRAM Cap: <= 0.6 GB | Strict SHADOW Default & MT5 DEMO-Lock Active]       │
│                                                                                        │
│  ┌─────────────────────────┐    ┌─────────────────────────┐                            │
│  │ MT5Gateway (DEMO-Lock)  │    │ CryptoMarketFeed (WS/   │                            │
│  │ XAUUSDr/US500r/USTECr   │    │ REST aggTrades -> 18 F) │                            │
│  └───────────┬─────────────┘    └────────────┬────────────┘                            │
│              └──────────────┬────────────────┘                                         │
│                             ▼  Closed-Bar Inference (Close[t] -> Order at Open[t+1])   │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ Layer 4 Sizing & Risk Core:                                                      │  │
│  │  Meta p_t -> Fractional Kelly -> PortfolioAllocator (HAR-RV + 2% SL + 1.5% Cap)  │  │
│  │  × GPURegimeAndMonteCarloScanner (16k-MC CVaR Throttle)                          │  │
│  │  × OnlineDriftMonitor (Page-Hinkley + Z-Score + Feature PSI Auto-Quarantine)     │  │
│  └────────────────────────────────────────┬─────────────────────────────────────────┘  │
│                                           ▼                                            │
│  ExecutionTCAEngine (5 Pre-Trade Guards + Sqrt-Impact Slippage + Shadow / Demo Router) │
│                                           │                                            │
│                                           ▼                                            │
│               WAL SQLite IPC (data/live_state/quant_ledger.db)                         │
└───────────────────────────────────────────┼────────────────────────────────────────────┘
                                            │  NON-BLOCKING READ + COMMAND QUEUE
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│      PROCESS C: OPERATOR CONTROL CENTER GUI (src/gui/control_center.py, Tkinter)       │
│      Closing GUI NEVER stops Process B; Operator toggles SHADOW/DEMO/Kill-Switch       │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

**VRAM Isolation Rule (4 GB RTX 3050 Ti):** Process A invokes `torch.cuda.set_per_process_memory_fraction(0.55, 0)` (max `~2.2 GB` VRAM) and Process B invokes `torch.cuda.set_per_process_memory_fraction(0.20, 0)` (max `~0.8 GB` VRAM), leaving `>= 1.0 GB` headroom for Windows DWM/Tkinter. Neither process can OOM the other.

---

## SECTION 2: Mathematical Feature Space & Microstructure Alpha (Layer 1)

### 2.1 Canonical Phase 2 Tensor Contract (Strictly Zero Invented Columns)

All Layer 1 alpha models operate exclusively on the **18 derived columns** in `btc_alpha_factory/src/features.py` (`FEATURE_COLUMNS`) and the **6 base price/flow columns** returned by `to_gpu_tensors(...)` in `btc_alpha_factory/src/dataloader.py`:

- **Feature Tensor `X`:** `torch.Tensor`, shape `(B, T, 18)`, dtype `torch.float32`, contiguous on `device` (`cuda:0` or `cpu`). Single-series research uses `B = 1`.
- **Price/Delta Tensor `P` (`ohlcv_delta`):** `torch.Tensor`, shape `(B, T, 6)`, dtype `torch.float32`, columns `[0: open, 1: high, 2: low, 3: close, 4: volume, 5: delta]`.
- **Timestamp Tensor `ts_ms`:** `torch.Tensor`, shape `(B, T)`, dtype `torch.int64` (UTC epoch ms).
- **Gap Reset Mask `gap_reset_mask`:** `torch.Tensor`, shape `(B, T)`, dtype `torch.bool`, defined causally as:
  $$\text{gap\_reset\_mask}_{b,t} = \mathbb{I}\!\left(t = 0 \ \lor\ (\text{ts\_ms}_{b,t} - \text{ts\_ms}_{b,t-1}) > 5 \cdot \Delta t_{\text{bar,ms}}\right)$$
  *(Catches the `2026-10-27` 28-minute Binance halt and any residual shard discontinuity; resets recursive EMA/HMM states without forward peeking.)*

| Index | Exact Column (`FEATURE_COLUMNS`) | Tensor Symbol | Phase 2 Usage Policy |
|---:|---|---|---|
| `0` | `ret_1` | $X_{:,:,0}$ | Core log return $\ln(C_t / C_{t-1})$ |
| `1` | `log_vol` | $X_{:,:,1}$ | Log volume activity $\ln(\max(V_t, 10^{-12}))$ |
| `2` | `ofi_ratio` | $X_{:,:,2}$ | Normalized Order Flow Imbalance $\Delta_t / (V_t + \varepsilon) \in [-1, 1]$ |
| `3` | `imbalance_flag` | $X_{:,:,3}$ | Discrete 3:1 sweep indicator $\in \{-1, 0, +1\}$ |
| `4` | `cvd` | $X_{:,:,4}$ | **PROHIBITED FOR GPU DIFFERENCING** (`float32` ULP loss at $-1.57\times 10^5$ BTC); excluded from direct Layer 1/3 inputs |
| `5` | `cvd_15` | $X_{:,:,5}$ | 15-bar cumulative delta (BTC) |
| `6` | `cvd_60` | $X_{:,:,6}$ | 60-bar cumulative delta (BTC) |
| `7` | `cvd_240` | $X_{:,:,7}$ | 240-bar cumulative delta (BTC) |
| `8` | `cvd_zscore_60` | $X_{:,:,8}$ | Causal 60-bar standardized CVD |
| `9` | `cvd_zscore_240` | $X_{:,:,9}$ | Causal 240-bar standardized CVD |
| `10` | `whale_delta` | $X_{:,:,10}$ | Institutional ($\ge \$100\text{k}$) net directional share $\in [-1, 1]$ |
| `11` | `whale_ratio` | $X_{:,:,11}$ | Institutional ($\ge \$100\text{k}$) total volume share $\in [0, 1]$ |
| `12` | `absorption_score` | $X_{:,:,12}$ | Limit-order absorption intensity $\in [0, 100]$ |
| `13` | `vwap_dev_bps` | $X_{:,:,13}$ | Intrabar close dislocation vs bar VWAP (bps) |
| `14` | `avg_trade_size` | $X_{:,:,14}$ | Mean `aggTrade` clip size (BTC/trade) |
| `15` | `vpin_proxy_60` | $X_{:,:,15}$ | 60-bar order flow toxicity $\in [0, 1]$ |
| `16` | `rv_15` | $X_{:,:,16}$ | 15-bar realized log volatility |
| `17` | `rv_60` | $X_{:,:,17}$ | 60-bar realized log volatility |

### 2.2 Causal Primitives Shared Across All Layer 1 Families (`btc_alpha_factory/src/alphas/ops.py`)

Every rolling or recursive operator is strictly trailing ($\le t$) with exact CPU/GPU `float32` parity (`max_abs_diff < 1e-5`):

1. **Causal Trailing Mean & Std** ($\text{SMA}_L(u)_t, \text{STD}_L(u)_t$): Implemented via left-padded `F.pad(u, (L-1, 0), value=0.0)` and `unfold(-1, L, 1)` (or prefix sums in `float64` converted back to `float32` for large $L$) with denominator `count_t = clamp(arange(1, T+1), max=L)`.
2. **Causal Robust Z-Score** ($\mathcal{Z}^{\text{rob}}_L(u)_t$, generalizing `MODEL_18` for GPU tensors):
   $$\mathcal{Z}^{\text{rob}}_L(u)_t = \text{clip}\!\left(\frac{u_t - \text{Med}_L(u)_t}{1.4826 \cdot \text{MAD}_L(u)_t + \varepsilon_{\text{mad}}},\ -4.0,\ +4.0\right), \qquad \varepsilon_{\text{mad}} = 10^{-6}$$
   PyTorch implementation: `w = F.pad(u, (L-1, 0), mode="replicate").unfold(-1, L, 1)` $\to$ `med = w.median(dim=-1).values` $\to$ `mad = (w - med.unsqueeze(-1)).abs().median(dim=-1).values` $\to$ `((u - med) / (1.4826 * mad + 1e-6)).clamp(-4.0, 4.0)`. Output shape matches `u` `(B, T)`.
3. **Causal Gap-Aware EMA** ($\text{EMA}_\lambda(u)_t$): For decay $\lambda = \frac{2}{L+1}$, initialized at $y_0 = u_0$; if `gap_reset_mask[:, t]` is `True`, $y_t = u_t$, else $y_t = \lambda u_t + (1-\lambda) y_{t-1}$. Implemented via causal truncated FIR kernel of length $K = \lceil 6/\lambda \rceil$ (`F.conv1d` left-padded) with exact mask reset across gaps.

---

### 2.3 Five Orthogonal Institutional Order Flow Alpha Families

Each family implements `BaseOrderFlowAlpha.forward(X: Tensor, P: Tensor, gap_reset_mask: Tensor) -> AlphaOutput` returning:
- `raw_score`: `(B, T, 1)` `torch.float32` continuous directional score $\in [-1, +1]$
- `signal`: `(B, T, 1)` `torch.int8` discrete primary entry direction $\in \{-1, 0, +1\}$
- `aux_features`: `(B, T, K_aux)` `torch.float32` orthogonal diagnostic features passed into Layer 3 Meta-Labeling

#### Family 1 (`ALPHA_01`): Absorption & Trapped Liquidity Exhaustion Reversal
- **Microstructure Hypothesis:** When aggressive takers hit into deep passive institutional icebergs (`absorption_score` extreme + sustained directional `ofi_ratio` or `imbalance_flag` sweep), price fails to clear the level and closes back toward/against bar VWAP (`vwap_dev_bps`). Once trapped aggressors exhaust, forced short-covering or long-liquidation snaps price in the **opposite** direction (`-sign(aggression)`).
- **Exact LaTeX Equations:**
  $$A_t = \mathcal{Z}^{\text{rob}}_{L_a}(\text{absorption\_score}_t), \qquad F_t = \text{EMA}_{\lambda_f}(\text{ofi\_ratio}_t) + \gamma_{\text{imb}}\,\text{EMA}_{\lambda_f}(\text{imbalance\_flag}_t)$$
  $$\text{Trap}_t = -\tanh\!\left(\frac{F_t}{\tau_f}\right) \cdot \text{ReLU}\!\left(A_t - \theta_a\right) \cdot \mathbb{I}\!\left(\text{sign}(\text{vwap\_dev\_bps}_t) \neq \text{sign}(F_t)\ \lor\ \frac{|\text{ret\_1}_t|}{\text{rv\_15}_t + \varepsilon} < \delta_r\right)$$
  $$s^{(1)}_t = \tanh\!\left(\text{Trap}_t\right) \in (-1, +1), \qquad d^{(1)}_t = \text{sign}(s^{(1)}_t)\cdot \mathbb{I}\!\left(|s^{(1)}_t| \ge \tau_1\right)$$
- **Exact Code & Tensor Counterparts:**
  - Polars inputs: `absorption_score`, `ofi_ratio`, `imbalance_flag`, `vwap_dev_bps`, `ret_1`, `rv_15`.
  - PyTorch indexing: `abs_sc = X[..., 12]`, `ofi = X[..., 2]`, `imb = X[..., 3]`, `vwap_bps = X[..., 13]`, `ret1 = X[..., 0]`, `rv15 = X[..., 16]`.
  - Variables & shapes: `a_z: (B, T)`, `f_ema: (B, T)`, `stall_mask: (B, T) bool`, `trap_score: (B, T)`, `raw_score = torch.tanh(trap_score).unsqueeze(-1)` `(B, T, 1)`, `aux_features = torch.stack([a_z, f_ema, trap_score], dim=-1)` `(B, T, 3)`.
  - Default causal params: `L_a=60`, `lambda_f=2/(5+1)`, `gamma_imb=0.35`, `tau_f=0.25`, `theta_a=1.25`, `delta_r=0.35`, `tau_1=0.40`.

#### Family 2 (`ALPHA_02`): Whale Delta + OFI Imbalance Momentum Cascade
- **Microstructure Hypothesis:** When institutional clip prints ($\ge \$100\text{k}$, captured by `whale_delta` and `whale_ratio`) align synchronously with broad market taker aggression (`ofi_ratio`, `imbalance_flag`) and elevated clip size (`avg_trade_size`, `log_vol`), informed order flow overwhelms passive book depth and drives short-to-medium momentum continuation.
- **Exact LaTeX Equations:**
  $$W_t = \text{EMA}_{\lambda_w}\!\left(\text{whale\_delta}_t \cdot (1 + \kappa_w\,\text{whale\_ratio}_t)\right), \qquad I_t = \text{EMA}_{\lambda_i}\!\left(\text{ofi\_ratio}_t + 0.25\,\text{imbalance\_flag}_t\right)$$
  $$V^{\text{act}}_t = \sigma\!\left(\mathcal{Z}^{\text{rob}}_{L_v}(\text{log\_vol}_t) + 0.5\,\mathcal{Z}^{\text{rob}}_{L_v}(\text{avg\_trade\_size}_t)\right), \qquad \sigma(z) = \frac{1}{1+e^{-z}}$$
  $$\text{Align}_t = \mathbb{I}\!\left(\text{sign}(W_t) = \text{sign}(I_t)\right), \qquad s^{(2)}_t = \tanh\!\left(\frac{\text{Align}_t \cdot V^{\text{act}}_t \cdot (0.6\,W_t + 0.4\,I_t)}{\tau_w}\right)$$
  $$d^{(2)}_t = \text{sign}(s^{(2)}_t) \cdot \mathbb{I}\!\left(|s^{(2)}_t| \ge \tau_2\right)$$
- **Exact Code & Tensor Counterparts:**
  - Polars inputs: `whale_delta`, `whale_ratio`, `ofi_ratio`, `imbalance_flag`, `avg_trade_size`, `log_vol`.
  - PyTorch indexing: `w_delta = X[..., 10]`, `w_ratio = X[..., 11]`, `ofi = X[..., 2]`, `imb = X[..., 3]`, `avg_sz = X[..., 14]`, `lvol = X[..., 1]`.
  - Variables & shapes: `w_ema: (B, T)`, `i_ema: (B, T)`, `v_act: (B, T)`, `align_mask: (B, T)`, `raw_score: (B, T, 1)`, `aux_features = torch.stack([w_ema, i_ema, v_act], dim=-1)` `(B, T, 3)`.
  - Default causal params: `lambda_w=2/(8+1)`, `lambda_i=2/(8+1)`, `kappa_w=1.5`, `L_v=60`, `tau_w=0.20`, `tau_2=0.45`.

#### Family 3 (`ALPHA_03`): VPIN Toxicity & Realized Volatility Compression-to-Expansion Breakout
- **Microstructure Hypothesis:** Extends our audited `MODEL_11` (Squeeze Release, `SPX500 M30 OOS Sharpe 2.81`) into true crypto Order Flow. When short-horizon volatility compresses tightly below macro volatility (`rv_15 / rv_60` depressed over trailing $M$ bars) and subsequently expands alongside rising `vpin_proxy_60` and directional `cvd_zscore_60` / `ofi_ratio`, an informed volatility breakout is underway (while extreme VPIN saturation $\ge \theta_{\text{tox}}$ is clipped to avoid late-stage cascade chasing).
- **Exact LaTeX Equations:**
  $$\rho_t = \frac{\text{rv\_15}_t}{\text{rv\_60}_t + \varepsilon}, \qquad \text{Comp}_t = \frac{1}{M}\sum_{j=1}^{M} \mathbb{I}\!\left(\rho_{t-j} < \theta_{\text{sq}}\right), \qquad \text{Exp}_t = \text{ReLU}\!\left(\rho_t - \theta_{\text{rel}}\right)$$
  $$\Delta \text{VPIN}_t = \text{vpin\_proxy\_60}_t - \text{EMA}_{\lambda_p}(\text{vpin\_proxy\_60}_t), \qquad \text{ToxCap}_t = \mathbb{I}\!\left(\text{vpin\_proxy\_60}_t < \theta_{\text{tox}}\right)$$
  $$\text{Dir}_t = \tanh\!\left(0.5\,\text{cvd\_zscore\_60}_t + 1.5\,\text{ofi\_ratio}_t + \frac{\text{ret\_1}_t}{\text{rv\_15}_t + \varepsilon}\right)$$
  $$s^{(3)}_t = \tanh\!\left(\gamma_3 \cdot \text{ToxCap}_t \cdot \mathbb{I}(\text{Comp}_t \ge c_{\min}) \cdot \text{Exp}_t \cdot (1 + \text{ReLU}(5\,\Delta \text{VPIN}_t)) \cdot \text{Dir}_t\right)$$
  $$d^{(3)}_t = \text{sign}(s^{(3)}_t) \cdot \mathbb{I}\!\left(|s^{(3)}_t| \ge \tau_3\right)$$
- **Exact Code & Tensor Counterparts:**
  - Polars inputs: `rv_15`, `rv_60`, `vpin_proxy_60`, `cvd_zscore_60`, `ofi_ratio`, `ret_1`.
  - PyTorch indexing: `rv15 = X[..., 16]`, `rv60 = X[..., 17]`, `vpin = X[..., 15]`, `cvd_z60 = X[..., 8]`, `ofi = X[..., 2]`, `ret1 = X[..., 0]`.
  - Note causality on $\text{Comp}_t$: strictly shifted by 1 bar (`F.pad(sq_flag[:, :-1], (1, 0), value=0.0)`) before trailing mean over `M` bars so bar $t$ checks prior compression $t-M \dots t-1$ releasing at bar $t$.
  - Variables & shapes: `vol_ratio: (B, T)`, `comp_frac: (B, T)`, `dvpin: (B, T)`, `raw_score: (B, T, 1)`, `aux_features = torch.stack([vol_ratio, comp_frac, dvpin], dim=-1)` `(B, T, 3)`.
  - Default causal params: `M=12`, `theta_sq=0.65`, `theta_rel=0.90`, `c_min=0.50`, `lambda_p=2/(30+1)`, `theta_tox=0.55`, `gamma_3=2.0`, `tau_3=0.35`.

#### Family 4 (`ALPHA_04`): Multi-Horizon CVD Divergence & VWAP Mean-Reversion
- **Microstructure Hypothesis:** Directly solves why legacy `MODEL_06` (un-gated Tick-VWAP reversion) failed `0 / 6` instruments. Price extension away from bar VWAP (`vwap_dev_bps`) or rolling cumulative return is only mean-reverting when **multi-horizon volume flow disagrees** (`cvd_15` vs `cvd_60`/`cvd_240` exhaustion divergence) AND macro trend pressure (`cvd_zscore_240`) is not strongly accelerating against the fade.
- **Exact LaTeX Equations:**
  $$R^{(15)}_t = \frac{\sum_{j=0}^{14} \text{ret\_1}_{t-j}}{\text{rv\_15}_t + \varepsilon}, \qquad \widetilde{\text{CVD}}^{(15)}_t = \mathcal{Z}^{\text{rob}}_{60}(\text{cvd\_15}_t), \qquad \widetilde{\text{CVD}}^{(60)}_t = \text{cvd\_zscore\_60}_t$$
  $$\text{Div}_t = \widetilde{\text{CVD}}^{(15)}_t - R^{(15)}_t, \qquad \text{Ext}^{\text{vwap}}_t = -\frac{\text{vwap\_dev\_bps}_t}{10^4 \cdot (\text{rv\_15}_t / \sqrt{15} + \varepsilon)}$$
  $$\text{AntiTrendGate}_t = \exp\!\left(-0.5\,\max\!\left(0,\ |\text{cvd\_zscore\_240}_t| - 1.5\right)^2\right)$$
  $$s^{(4)}_t = \tanh\!\left(\text{AntiTrendGate}_t \cdot \left(0.55\,\frac{\text{Div}_t}{2.0} + 0.45\,\tanh\!\left(\frac{\text{Ext}^{\text{vwap}}_t}{2.5}\right)\right)\right), \qquad d^{(4)}_t = \text{sign}(s^{(4)}_t)\cdot \mathbb{I}\!\left(|s^{(4)}_t| \ge \tau_4\right)$$
- **Exact Code & Tensor Counterparts:**
  - Polars inputs: `ret_1`, `rv_15`, `rv_60`, `cvd_15`, `cvd_60`, `cvd_240`, `cvd_zscore_60`, `cvd_zscore_240`, `vwap_dev_bps` *(explicitly NEVER reads `X[..., 4]` raw `cvd`)*.
  - PyTorch indexing: `ret1 = X[..., 0]`, `rv15 = X[..., 16]`, `cvd15 = X[..., 5]`, `cvd_z60 = X[..., 8]`, `cvd_z240 = X[..., 9]`, `vwap_bps = X[..., 13]`.
  - Variables & shapes: `ret_15_norm: (B, T)`, `cvd15_z: (B, T)`, `div_score: (B, T)`, `anti_trend: (B, T)`, `raw_score: (B, T, 1)`, `aux_features = torch.stack([div_score, ext_vwap, anti_trend], dim=-1)` `(B, T, 3)`.
  - Default causal params: `tau_4=0.45`.

#### Family 5 (`ALPHA_05`): Microstructure Block-Size Impulse & Non-Absorbed Delta Continuation
- **Microstructure Hypothesis:** Orthogonal to pure whale-threshold counts (`>= $100k`), rising `avg_trade_size` relative to its causal median paired with raw bar `delta` efficiency (low `absorption_score`, i.e., price moves cleanly per unit of net BTC delta) isolates low-friction directional liquidity vacuums where continuation outpaces reversion.
- **Exact LaTeX Equations:**
  $$B^{\text{sz}}_t = \mathcal{Z}^{\text{rob}}_{60}(\text{avg\_trade\_size}_t), \qquad \tilde{\Delta}_t = \frac{\text{delta}_t}{\text{SMA}_{60}(\text{volume}_t) + \varepsilon}$$
  $$\text{CleanPath}_t = \frac{1}{1 + \text{absorption\_score}_t / 10.0}, \qquad s^{(5)}_t = \tanh\!\left(\text{CleanPath}_t \cdot \text{EMA}_{\lambda_5}\!\left(\tilde{\Delta}_t \cdot \text{ReLU}(0.5 + B^{\text{sz}}_t)\right) \cdot \left(1 - 0.5\,\text{vpin\_proxy\_60}_t\right)\right)$$
  $$d^{(5)}_t = \text{sign}(s^{(5)}_t) \cdot \mathbb{I}\!\left(|s^{(5)}_t| \ge \tau_5\right)$$
- **Exact Code & Tensor Counterparts:**
  - Polars/Tensor inputs: `avg_trade_size` (`X[..., 14]`), `absorption_score` (`X[..., 12]`), `vpin_proxy_60` (`X[..., 15]`), `volume` (`P[..., 4]`), `delta` (`P[..., 5]`).
  - Variables & shapes: `bsz_z: (B, T)`, `delta_norm: (B, T)`, `clean_path: (B, T)`, `raw_score: (B, T, 1)`, `aux_features = torch.stack([bsz_z, delta_norm, clean_path], dim=-1)` `(B, T, 3)`.
  - Default causal params: `lambda_5=2/(6+1)`, `tau_5=0.40`.

### 2.4 Phase 2.5 Optional Data Extensions (Non-Blocking Spec)

Phase 2 core executes immediately on the existing 1-year `BTCUSDT` Parquet dataset (`2025-12-01`..`2026-12-09`) with **zero external dependencies**. Once `MILESTONE_04` passes, Phase 2.5 adds an optional asynchronous join layer (`btc_alpha_factory/src/extensions.py`) using strictly causal `pl.DataFrame.join_asof(..., on="timestamp", strategy="backward")`:

| Extension Feed | Source / Endpoint | Exact Derived Columns (`Phase 2.5`) | Causality Rule |
|---|---|---|---|
| **L2 Order Book Imbalance** | Binance UM WebSocket `btcusdt@depth20@100ms` (live) / Tardis/Binance bookDepth snapshots | `l2_obi_top5`, `l2_obi_top20`, `l2_bid_ask_slope`, `l2_spread_bps` | Snapshot timestamp strictly `<= bar_close_ts` |
| **Forced Liquidations** | Binance UM `btcusdt@forceOrder` stream | `liq_buy_usd_15m`, `liq_sell_usd_15m`, `liq_imbalance_ratio` | Trailing rolling sum `<= t` |
| **Derivatives Positioning** | Binance UM `/futures/data/openInterestHist` (`5m`), `/fapi/v1/fundingRate` (`8h`), Spot `BTCUSDT` klines | `oi_delta_pct_15m`, `funding_rate_8h_bps`, `perp_spot_basis_bps` | Forward-filled strictly from last published print (`join_asof backward`) |
| **MT5 Cross-Asset Macro** | Existing `src/market_data_factory/` (`USTECr`, `XAUUSDr`) + `DXY` | `ustec_ret_1h_lag1`, `xau_ret_1h_lag1`, `dxy_ret_1h_lag1`, `btc_ustec_corr_60` | Strictly closed MT5 bar timestamp `<= btc_bar_close_ts` |

---

## SECTION 3: Unsupervised Market Regime Engine (Layer 2)

### 3.1 Strictly Causal 4-State Online Diagonal-Gaussian HMM (`btc_alpha_factory/src/regime/online_hmm.py`)

Generalizes our audited `MODEL_14` (Hamilton 2-State Markov Volatility Filter, which cut `XAUUSD H1` Max DD by `-7.04` pct pts) into a 4-dimensional microstructure state-space model with **strictly forward Hamilton filtering** (**Kim backward smoothing is explicitly forbidden**).

#### Observable Microstructure Vector ($\mathbf{o}_t \in \mathbb{R}^4$)
Constructed strictly from the existing 18 `FEATURE_COLUMNS`:
$$\mathbf{o}_t = \begin{bmatrix} \mathcal{Z}^{\text{rob}}_{240}\!\left(\ln\!\frac{\text{rv\_15}_t + 10^{-6}}{\text{rv\_60}_t + 10^{-6}}\right) \\ \mathcal{Z}^{\text{rob}}_{240}\!\left(\text{vpin\_proxy\_60}_t\right) \\ \mathcal{Z}^{\text{rob}}_{240}\!\left(|\text{ofi\_ratio}_t|\right) \\ \mathcal{Z}^{\text{rob}}_{240}\!\left(\ln(1 + \text{absorption\_score}_t)\right) \end{bmatrix} \in [-4, 4]^4$$

- PyTorch tensor: `obs: (B, T, 4)`, dtype `torch.float32`.

#### Canonical Market States ($K = 4$, Deterministic Post-Fit Label Alignment)
To prevent HMM label-switching across Walk-Forward folds, after In-Sample EM fitting (`fit_in_sample(obs_train)`), the $K=4$ states are deterministically sorted and bound as:
1. **$S_t = 3$ (*Toxic Liquidation Cascade*):** State with maximum $\mu_{k,0} + \mu_{k,1}$ (highest volatility expansion + VPIN toxicity).
2. **$S_t = 0$ (*Dead / Low-Vol Compression*):** Among remaining 3 states, state with minimum $\mu_{k,0}$ (lowest volatility ratio).
3. **$S_t = 1$ (*Mean-Reverting Chop*):** Among remaining 2 states, state with higher $\mu_{k,3} - \mu_{k,2}$ (higher absorption relative to directional OFI).
4. **$S_t = 2$ (*Institutional Trend*):** Final remaining state (elevated directional OFI, moderate vol, low-to-moderate toxicity).

#### In-Sample Estimation & Online Forward Recursion (Log-Space `float32` Stable)
- **IS Fit Only:** Parameters $\Theta = (\boldsymbol{\pi}, \mathbf{A}, \{\boldsymbol{\mu}_k, \boldsymbol{\sigma}_k^2\}_{k=0}^3)$ are estimated strictly on each WFA fold's training slice using Baum-Welch EM with a sticky Dirichlet transition prior $\alpha_{\text{diag}} = 25.0, \alpha_{\text{off}} = 1.0$ (preventing single-bar regime chatter) and variance floor $\sigma^2_{\min} = 0.05$.
- **Causal Online Filter (`forward_filter(obs, gap_reset_mask)`):**
  At each bar $t$, compute log emission likelihoods:
  $$\ln \eta_{t,k} = -\frac{1}{2}\sum_{d=0}^{3}\left[\ln(2\pi \sigma_{k,d}^2) + \frac{(o_{t,d} - \mu_{k,d})^2}{\sigma_{k,d}^2}\right]$$
  Prediction step (resetting to stationary prior $\ln \boldsymbol{\pi}$ whenever `gap_reset_mask[t]` is `True`):
  $$\ln \xi_{t|t-1, k} = \begin{cases} \ln \pi_k & \text{if } t=0 \text{ or } \text{gap\_reset\_mask}_t \\ \operatorname{logsumexp}_{j=0}^{3}\!\left(\ln \xi_{t-1|t-1, j} + \ln A_{j,k}\right) & \text{otherwise} \end{cases}$$
  Update step:
  $$\ln \xi_{t|t, k} = \left(\ln \xi_{t|t-1, k} + \ln \eta_{t,k}\right) - \operatorname{logsumexp}_{m=0}^{3}\!\left(\ln \xi_{t|t-1, m} + \ln \eta_{t,m}\right), \qquad \xi_{t|t,k} = P(S_t = k \mid \mathcal{F}_t) = \exp(\ln \xi_{t|t,k})$$
- **Tensor Counterparts:**
  - `log_emit: (B, T, 4)`, `log_A: (4, 4)`, `regime_probs: (B, T, 4)` (`torch.float32`, $\sum_k \text{regime\_probs}_{b,t,k} = 1.0 \pm 10^{-5}$).

### 3.2 Regime Gating & Layer 1 / Layer 3 Coupling Rule

Define the structural Regime-Compatibility Matrix $\mathbf{G} \in [0, 1]^{5 \times 4}$ (rows = `ALPHA_01..05`, columns = states `[0: Dead, 1: Chop, 2: Trend, 3: Toxic]`):

$$\mathbf{G} = \begin{bmatrix} 0.20 & 1.00 & 0.35 & 0.10 \\ 0.15 & 0.25 & 1.00 & 0.20 \\ 0.85 & 0.35 & 0.90 & 0.00 \\ 0.30 & 1.00 & 0.20 & 0.00 \\ 0.20 & 0.30 & 1.00 & 0.15 \end{bmatrix}$$

At bar $t$, let $\mathbf{s}_t = [s^{(1)}_t, \dots, s^{(5)}_t]^\top \in [-1,1]^5$ and $\boldsymbol{\xi}_{t|t} = [P(S_t=0|\mathcal{F}_t), \dots, P(S_t=3|\mathcal{F}_t)]^\top$.
1. **Soft Regime-Gated Alpha Vector:**
   $$\mathbf{g}_t = \mathbf{G}\,\boldsymbol{\xi}_{t|t} \in [0, 1]^5, \qquad \tilde{\mathbf{s}}_t = \mathbf{s}_t \odot \mathbf{g}_t$$
2. **Hard Toxic Liquidation Circuit-Breaker:**
   $$\phi_{\text{tox}}(t) = \begin{cases} 0.0 & \text{if } P(S_t = 3 \mid \mathcal{F}_t) \ge 0.75 \\ 1.0 - \frac{\max(0,\, P(S_t = 3 \mid \mathcal{F}_t) - 0.50)}{0.25} & \text{if } 0.50 < P(S_t = 3 \mid \mathcal{F}_t) < 0.75 \\ 1.0 & \text{otherwise} \end{cases}$$
   Final gated ensemble score fed to Layer 3 primary candidate trigger: $\mathbf{s}^{\text{gated}}_t = \phi_{\text{tox}}(t)\,\tilde{\mathbf{s}}_t$.
- **PyTorch Tensor Counterparts:** `G_mat: (5, 4)`, `regime_probs: (B, T, 4)`, `gate_weights = torch.einsum("mk,btk->btm", G_mat, regime_probs)` `(B, T, 5)`, `tox_scale: (B, T, 1)`, `gated_scores = raw_scores * gate_weights * tox_scale` `(B, T, 5)`.

---

## SECTION 4: Hybrid GPU Ensemble & Meta-Labeling "Brain" (Layer 3)

### 4.1 GPU Vectorized Triple-Barrier Backtester (`btc_alpha_factory/src/backtest/gpu_triple_barrier.py`)

Evaluates `C = 1,024+` `(alpha_id, signal_thresh, alpha_tp, beta_sl, horizon_H)` configurations in parallel on `cuda:0` (`RTX 3050 Ti`) in `torch.float32` with strict worst-case intrabar physics.

#### Dynamic Volatility-Scaled Barriers
For a non-zero primary signal $d_{c,t} \in \{-1, +1\}$ decided at bar $t$ close, entry executes **strictly at `open[t+1]`** ($P^{\text{open}}_{t+1} = P_{t+1, 0}$). Using causal bar volatility $\hat{\sigma}_t = \max\!\left(\text{rv\_15}_t / \sqrt{15},\ 0.5 \cdot \text{rv\_60}_t / \sqrt{60},\ \sigma_{\min}\right)$ with $\sigma_{\min} = 5 \times 10^{-4}$ (`5 bps` per bar floor):

$$P^{\text{TP}}_{c,t} = P^{\text{open}}_{t+1} \cdot \exp\!\left(d_{c,t}\,\alpha_c\,\hat{\sigma}_t\,\sqrt{H_c}\right), \qquad P^{\text{SL}}_{c,t} = P^{\text{open}}_{t+1} \cdot \exp\!\left(-d_{c,t}\,\beta_c\,\hat{\sigma}_t\,\sqrt{H_c}\right)$$
$$\text{Vertical Exit Bar} = \min\!\left(t + 1 + H_c,\ T - 1\right)$$

#### Worst-Case Intrabar Resolution & Gap Termination (Zero Optimism Bias)
For each future step offset $h \in \{0, 1, \dots, H_c\}$ (bar index $u = t + 1 + h$):
1. **Gap Check First:** If `gap_reset_mask[u]` is `True` (exchange halt encountered while in trade), trade terminates conservatively at $u-1$ close (`exit_code = 4`).
2. **Stop-Loss Check Strictly Before Take-Profit:**
   $$\text{hit\_sl}_{c,t,h} = \begin{cases} \text{low}_u \le P^{\text{SL}}_{c,t} & \text{if } d_{c,t} = +1 \\ \text{high}_u \ge P^{\text{SL}}_{c,t} & \text{if } d_{c,t} = -1 \end{cases}, \qquad \text{hit\_tp}_{c,t,h} = \begin{cases} \text{high}_u \ge P^{\text{TP}}_{c,t} & \text{if } d_{c,t} = +1 \\ \text{low}_u \le P^{\text{TP}}_{c,t} & \text{if } d_{c,t} = -1 \end{cases}$$
   Let $h_{\text{sl}} = \min\{h : \text{hit\_sl}_{c,t,h}\}$ (or $H_c+1$ if never) and $h_{\text{tp}} = \min\{h : \text{hit\_tp}_{c,t,h}\}$ (or $H_c+1$ if never).
   - If $h_{\text{sl}} \le h_{\text{tp}}$ and $h_{\text{sl}} \le H_c$: **STOP-LOSS WINS** (covers simultaneous intrabar touch $h_{\text{sl}} == h_{\text{tp}}$), gross log return $r^{\text{gross}}_{c,t} = -\beta_c \hat{\sigma}_t \sqrt{H_c}$.
   - Else if $h_{\text{tp}} < h_{\text{sl}}$ and $h_{\text{tp}} \le H_c$: **TAKE-PROFIT WINS**, gross log return $r^{\text{gross}}_{c,t} = +\alpha_c \hat{\sigma}_t \sqrt{H_c}$.
   - Else: **VERTICAL TIME BARRIER**, exit at `close[t + 1 + H_c]`, $r^{\text{gross}}_{c,t} = d_{c,t}\ln\!\left(\frac{C_{t+1+H_c}}{P^{\text{open}}_{t+1}}\right)$.
3. **Net Cost Deduction & Meta-Label Target:**
   $$r^{\text{net}}_{c,t} = r^{\text{gross}}_{c,t} - c^{\text{RT}}_{c,t}, \qquad y_{c,t} = \mathbb{I}\!\left(r^{\text{net}}_{c,t} > 0\right) \in \{0, 1\}$$
   where $c^{\text{RT}}_{c,t}$ is the full round-turn friction from Section 5.3 (taker fees + spread + square-root impact).
4. **Non-Overlapping Portfolio Simulation:** After vectorized barrier labeling on `(C_chunk, T)`, a single-pass deterministic position-lock kernel (`numba` or CUDA scan) enforces `max_concurrent_positions = 1` per `(config_c)` so portfolio Sharpe/PF/DD reflects realizable non-overlapping equity curves without double-counting overlapping triggers.

#### VRAM-Safe Chunking Contract (`RTX 3050 Ti` 4 GB)
- Inputs: `ohlcv_delta: (T, 6)`, `signals: (C, T)` `int8`, `sigma_t: (T,)` `float32`, `alpha_tp: (C,)`, `beta_sl: (C,)`, `H_max: int` (e.g., `48` on `15m` = 12h).
- Unfold `high` and `low` once on GPU: `high_win = high.unfold(0, H_max + 1, 1)` `(T_eff, H_max + 1)` (`~6.9 MB` on `15m` `T=35,903`).
- Process configs in tiles `C_chunk = 128`: intermediate boolean hit tensor `(128, T_eff, H_max+1)` occupies `128 * 35903 * 49 * 1 byte ≈ 225 MB` VRAM — well inside Process A's `2.2 GB` cap, completing `1,024` configs in `< 1.5 seconds` on `cuda:0`.

---

### 4.2 Layer-2 Meta-Labeling Model (`btc_alpha_factory/src/meta/meta_labeler.py`)

Predicts the calibrated probability that a primary Layer 1 signal will clear all transaction costs:
$$p_t = P\!\left(r^{\text{net}}_t > 0 \;\middle|\; \mathcal{F}_t,\ d_t \neq 0\right) \in [0, 1]$$

#### Exact Meta-Feature Tensor (`X_meta`, `F_meta = 33` strictly causal columns)
Constructed ONLY at event bars where $|d_t| = 1$:
- **17 Base Microstructure Features:** All `FEATURE_COLUMNS` **except** index `4` (`cvd`), i.e. indices `[0,1,2,3,5,6,7,8,9,10,11,12,13,14,15,16,17]` (`17` cols).
- **5 Layer 1 Gated Alpha Scores:** `s_gated_01 .. s_gated_05` (`5` cols).
- **4 Layer 2 Regime Probabilities:** `regime_p0 .. regime_p3` (`4` cols).
- **7 Cross-Signal & Microstructure Interaction Features:**
  1. `primary_dir` ($d_t \in \{-1, +1\}$)
  2. `primary_abs_score` ($|s^{\text{gated}}_{\text{primary}, t}|$)
  3. `alpha_consensus` ($\frac{1}{5}\sum_{m=1}^5 \text{sign}(s^{\text{gated}}_{m,t}) \cdot d_t \in [-1, 1]$)
  4. `alpha_dispersion` ($\text{std}_m(s^{\text{gated}}_{m,t})$)
  5. `dir_x_whale_delta` ($d_t \cdot \text{whale\_delta}_t$)
  6. `dir_x_ofi_ratio` ($d_t \cdot \text{ofi\_ratio}_t$)
  7. `vol_compression_ratio` ($\text{rv\_15}_t / (\text{rv\_60}_t + 10^{-6})$)

#### Concurrency & Return-Magnitude Sample Weighting (López de Prado)
Because triple-barrier events overlap in time, each training event $i$ spanning $[t_{i,\text{in}}, t_{i,\text{out}}]$ is assigned uniqueness weight $\bar{u}_i = \frac{1}{t_{i,\text{out}} - t_{i,\text{in}} + 1}\sum_{t=t_{i,\text{in}}}^{t_{i,\text{out}}} \frac{1}{c_t}$ (where $c_t$ is active event concurrency at bar $t$) combined with clipped return magnitude:
$$w_i^{\text{raw}} = \bar{u}_i \cdot \text{clip}\!\left(\frac{|r^{\text{net}}_i|}{\text{median}_{\text{train}}(|r^{\text{net}}|)}, 0.25, 3.0\right), \qquad w_i = \frac{N_{\text{train}}\, w_i^{\text{raw}}}{\sum_j w_j^{\text{raw}}}$$

#### Model A (Primary Production Meta-Model): Regularized LightGBM Classifier
- **Loss Function:** Weighted Binary Log-Loss $\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum_{i=1}^N w_i \left[y_i \ln \hat{p}_i + (1-y_i)\ln(1-\hat{p}_i)\right]$.
- **Bounded Hyperparameter Grid (Max 12 Configs — Anti-Overfitting Cap):**
  - `max_depth`: `[3, 4]`
  - `num_leaves`: `[7, 15]`
  - `min_child_samples`: `[40, 80]`
  - `learning_rate`: `[0.03]` (fixed with early stopping `patience=40` on purged inner validation slice)
  - `colsample_bytree`: `[0.70]`, `subsample`: `[0.80]`, `reg_alpha`: `[1.0]`, `reg_lambda`: `[5.0]`, `n_estimators`: `[600]`.
- **Probability Calibration:** Fit **Platt Logistic Scaling** ($p_t = \sigma(a \cdot \text{logit}(\hat{p}_t) + b)$) strictly on the chronological last 20% of the **In-Sample train fold** (after a `purge_bars` gap inside train); verify Brier Score improvement before accepting calibration.
- **Fallback:** If `lightgbm` is absent in `venv`, seamlessly use `xgboost.XGBClassifier(tree_method="hist", device="cuda")` (already in root `requirements.txt` as `xgboost>=2.1.0`) with identical depth/leaf/regularization bounds.

#### Model B (Challenger Deep GPU Architecture): Causal Dilated TCN + Causal Self-Attention (`cuda:0`)
- **Input Tensor:** `X_seq` of shape `(B, W=60, F_meta=33)` `torch.float32` (extracted via `iter_sliding_windows_gpu`), strictly masked so timestep $w$ only attends to $\le w$.
- **Architecture:**
  1. `LayerNorm(33)` $\to$ `Linear(33, 64)`
  2. 3 Causal Dilated Conv1D Residual Blocks (`kernel_size=3`, dilations `d ∈ {1, 2, 4}`, left-padding `(k-1)*d`, `GELU`, `Dropout(0.20)`, receptive field `1 + 2*(1+2+4) = 15` bars; add `d=8` block for `31`-bar receptive field)
  3. 1-Layer Multi-Head Causal Self-Attention (`embed_dim=64`, `num_heads=4`, explicit additive upper-triangular mask `attn_mask = torch.triu(torch.full((W,W), -inf), diagonal=1)`)
  4. Take final step representation `h[:, -1, :]` `(B, 64)` $\to$ `Linear(64, 1)` $\to$ scalar logit $z_t$.
- **Loss & Training:** Weighted `BCEWithLogitsLoss(reduction='none')` multiplied by $w_i$ + AdamW (`lr=1e-3`, `weight_decay=1e-2`, `CosineAnnealingLR`, `grad_clip=1.0`, `batch_size=256`, max `25` epochs, early stopping on purged inner validation log-loss).
- **Selection Rule:** Model B replaces Model A in `leaderboard.json` **only if** OOS Log-Loss improves by `>= 0.005` AND OOS DSR improves by `>= 0.03` across all WFA folds; otherwise Model A (LightGBM) wins by parsimony.

#### Feature-Importance Pruning Rule (Strictly Inside Training Folds)
- Compute **Purged Mean Decrease Accuracy (MDA)** by permuting each feature $f \in \{1..33\}$ on the inner validation slice across 5 seeds: $\text{MDA}_f = \mathcal{L}_{\text{BCE}}(\text{perm}_f) - \mathcal{L}_{\text{BCE}}(\text{base})$.
- Prune any feature with $\text{MDA}_f \le 0.0$ across $\ge 60\%$ of WFA folds (retaining a mandatory minimum core of `>= 8` features), then refit once on the pruned set.

---

## SECTION 5: Portfolio Sizing, TCA & Risk Integration (Layer 4)

### 5.1 Vol-Targeted Fractional Kelly Coupled with Existing `PortfolioAllocator` & `RiskEngine`

To eliminate the Stage 4 post-fix HAR-RV degradation (`post_fix_portfolio_audit.md`) while preserving every existing safety cap in `src/live/portfolio_allocator.py` and `src/engine/risk_engine.py`:

#### Step 1 — Calibrated Meta-Probability Fractional Kelly Conviction ($c_t \in [0, 1]$)
Given active triple-barrier reward-to-risk ratio $b = \alpha / \beta$ and calibrated meta-probability $p_t \in [0, 1]$ with minimum trade threshold $p_{\min} = \frac{1}{1 + b} + \delta_{\text{margin}}$ ($\delta_{\text{margin}} = 0.03$, enforcing positive net expectancy buffer):

$$f^*_t = \begin{cases} \frac{p_t b - (1 - p_t)}{b} & \text{if } p_t \ge p_{\min} \\ 0 & \text{otherwise} \end{cases}, \qquad c_t = \operatorname{clip}\!\left(\frac{\kappa_{\text{kelly}} \cdot f^*_t}{f_{\text{target}}},\ 0.0,\ 1.0\right)$$

- Default constants: $\kappa_{\text{kelly}} = 0.20$ (Fifth-Kelly institutional conservatism), $f_{\text{target}} = 0.020$ (`2%` reference Kelly edge maps to `conviction = 1.0`).
- **Integration Hook:** Pass $c_t$ directly into `PortfolioAllocator.compute_allocation(..., conviction=c_t)`!

#### Step 2 — Volatility-Floored HAR-RV Sizing + Drawdown De-Leveraging + Hard Caps
Let $E_{\text{sub}}$ be effective sub-account equity, $E_{\text{tot}}$ total portfolio equity, $m_{\text{DD}} \in \{0\} \cup [0.25, 1.00]$ the existing `RiskEngine.compute_drawdown_deleverage_multiplier`, $m_{\text{drift}} \in \{0.0, 0.50, 1.00\}$ from `OnlineDriftMonitor`, and $\lambda_{\text{CVaR}} \in [0.25, 1.00]$ from the GPU MC scanner (Section 5.2). Define the **volatility-floored HAR-RV price sigma**:

$$\hat{\sigma}^{\text{safe}}_{P,t} = \max\!\left(\hat{\sigma}^{\text{HAR-RV}}_{P,t},\ \sigma_{\text{floor}} \cdot P_t\right), \qquad \sigma_{\text{floor}} = 0.0025\ (\text{25 bps floor preventing chop over-leveraging})$$

Then unrounded position size $Q^{\text{raw}}_t$ (in broker lots or BTC contracts, with `dollar_per_unit` $D_u = \text{trade\_tick\_value}/\text{trade\_tick\_size}$):

$$R^{\text{budget}}_t = E_{\text{sub}} \cdot (r_{\text{base}} \cdot m_{\text{risk}}) \cdot c_t \cdot m_{\text{DD}} \cdot m_{\text{drift}} \cdot \lambda_{\text{CVaR}}$$
$$Q^{\text{vol}}_t = \frac{R^{\text{budget}}_t}{\left(k_\sigma \cdot \hat{\sigma}^{\text{safe}}_{P,t}\right) \cdot D_u}, \qquad Q^{\text{sl\_cap}}_t = \frac{0.020 \cdot E_{\text{sub}}}{\Delta^{\text{SL}}_t \cdot D_u}, \qquad Q^{\text{inst\_cap}}_t = \frac{\max\!\left(0,\ 0.015\,E_{\text{tot}}\,m_{\text{risk}} - R^{\text{open}}_{\text{sym}, d}\right)}{\Delta^{\text{SL}}_t \cdot D_u}$$
$$Q^{\text{approved}}_t = \operatorname{round\_step}\!\left(\min\!\left(Q^{\text{vol}}_t,\ Q^{\text{sl\_cap}}_t,\ Q^{\text{inst\_cap}}_t,\ Q^{\text{margin}}_t\right)\right)$$

- Preserves **100% of existing Stage 4.1 invariants**: hard `<= 2.0%` per-trade sub-account SL cap (`max_per_trade_sl_risk_pct = 0.020`), `<= 1.5%` cross-model directional exposure cap (`max_instrument_sl_risk_pct = 0.015`), and minimum viable lot floor when `sub_capital >= $200`.

### 5.2 Coupling with CUDA 16k-MC VaR/CVaR Scanner (`src/live/gpu_risk_scanner.py`)

Extend `GPURegimeAndMonteCarloScanner.scan_live_market(...)` dynamically to support `K = 4` correlated assets (`["XAUUSDr", "US500r", "USTECr", "BTCUSDT"]`) on `cuda:0` (`16,384` Student-$t$ $\nu=6$ paths, `horizon_steps=24`):

$$\lambda_{\text{CVaR}}(t) = \begin{cases} 0.0 & \text{if } \text{cvar\_99\_pct}_t \ge 4.5\% \ \lor\ \text{turbulence\_index}_t \ge 5.0 \\ \operatorname{clip}\!\left(\frac{\text{CVaR}_{\text{target}}}{\max(\text{cvar\_99\_pct}_t,\, 10^{-6})},\ 0.25,\ 1.00\right) & \text{otherwise} \end{cases}$$

where $\text{CVaR}_{\text{target}} = 2.5\%$ (`24h` 99% Expected Shortfall budget). This feeds directly into $R^{\text{budget}}_t$ in Section 5.1 and updates `telemetry["gpu"]["cvar_throttle_mult"]` in SQLite.

### 5.3 Realistic Execution Cost & Square-Root Market Impact Model (`btc_alpha_factory/src/backtest/cost_model.py` & `src/live/execution_tca_engine.py`)

For every backtest fill and live TCA audit row, total one-way execution cost in fractional return terms is:

$$c^{\text{1way}}_t(Q_t) = f_{\text{fee}}(\text{exec\_type}) + \frac{s_t}{2 P_t} + Y \cdot \sigma^{\text{bar}}_t \cdot \sqrt{\frac{|Q^{\text{BTC}}_t|}{\max(\text{SMA}_{60}(V_t),\, 10^{-6})}}$$

| Venue / Mode | Maker Fee $f_{\text{maker}}$ | Taker Fee $f_{\text{taker}}$ | Half-Spread $s_t / (2 P_t)$ | Impact Coeff $Y$ | Round-Turn Stress Multiplier |
|---|---:|---:|---:|---:|---|
| **Binance UM Futures (Default Backtest)** | `2.0 bps` (`0.0002`) | `4.5 bps` (`0.00045`) | `0.5 bps` (base) / live quote | `0.15` | `1.0x` (Base Verified), `2.0x` (Stress Gate) |
| **Exness MT5 `BTCUSD` / Legacy `XAUUSDr`** | N/A (Market) | Verified `cost_schedule.csv` | Live `(ask - bid)/(2*mid)` | `0.20` | `0 -> 1 -> 2` ticks (`CostEngine`) |

- **Maker/Taker Asymmetry Rule:** Entry on limit-absorption / mean-reversion signals (`ALPHA_01`, `ALPHA_04`) may assume Maker only if the next bar crosses the limit price by `>= 1 tick`; **by default, all Phase 2 backtests assume 100% Taker entry & 100% Taker SL/TP exit** (`9.0 bps` fee floor + spread + impact) so no strategy passes on optimistic fill assumptions.
- **TCA CSV Extension:** Append `est_impact_bps`, `meta_prob_pt`, `regime_state`, and `kelly_conviction` columns to `data/live_state/tca_execution_log.csv` (backward-compatible append for existing rows).

### 5.4 Exact Model Artifact Contract (`btc_alpha_factory/results/leaderboard.json`)

This JSON file is the **sole interface** between Process A (`btc_alpha_factory`) and Process B (`src/live/engine_daemon.py`) + Process C (`src/gui/control_center.py`). Process A writes to `leaderboard.json.tmp`, flushes with `os.fsync`, validates JSON schema + SHA-256 of every referenced weight file, and atomically publishes via `os.replace`.

```json
{
  "schema_version": "2.0.0",
  "generated_at_utc": "2026-12-11T00:00:00Z",
  "factory_commit_or_snapshot": "CP_007_20261211T000000Z_MILESTONE_04_COMPLETE",
  "data_window": {
    "symbol": "BTCUSDT",
    "start_utc": "2025-12-01T00:00:00Z",
    "end_utc": "2026-12-09T23:59:00Z",
    "contiguous_1m_bars": 538533,
    "feature_columns_sha256": "<sha256_of_18_FEATURE_COLUMNS_tuple>"
  },
  "promoted_sleeves": [
    {
      "sa_id": "SA_06",
      "magic": 2001,
      "status": "SHADOW_ELIGIBLE",
      "alpha_family": "ALPHA_01_ABSORPTION_REVERSAL",
      "timeframe": "15m",
      "symbol": "BTCUSDT",
      "mt5_proxy_symbol": "BTCUSDm",
      "params": {
        "L_a": 60,
        "theta_a": 1.25,
        "tau_1": 0.40,
        "barrier_alpha_tp": 2.0,
        "barrier_beta_sl": 1.0,
        "barrier_horizon_H": 24,
        "meta_p_min": 0.3633,
        "kelly_fraction": 0.20,
        "vol_floor_pct": 0.0025
      },
      "artifacts": {
        "hmm_weights_path": "artifacts/SA_06_v1/online_hmm.pt",
        "hmm_weights_sha256": "<hex64>",
        "meta_model_type": "LIGHTGBM",
        "meta_weights_path": "artifacts/SA_06_v1/meta_model.txt",
        "meta_weights_sha256": "<hex64>",
        "calibrator_path": "artifacts/SA_06_v1/platt_calibrator.json",
        "psi_baseline_path": "artifacts/SA_06_v1/psi_feature_bins.json",
        "psi_baseline_sha256": "<hex64>",
        "selected_meta_features": ["ofi_ratio", "absorption_score", "vpin_proxy_60", "..."]
      },
      "oos_audit_proof": {
        "wfa_folds": 5,
        "purge_bars": 24,
        "embargo_bars": 360,
        "oos_trades": 248,
        "oos_sharpe": 2.41,
        "oos_pf_base_cost": 1.54,
        "oos_pf_2x_stress": 1.32,
        "oos_max_dd_pct": 6.85,
        "dsr_prob": 0.9712,
        "pbo_cscv": 0.1429,
        "wrc_pvalue": 0.0180,
        "newey_west_pvalue": 0.0064,
        "bh_fdr_qvalue": 0.0290,
        "n_trials_effective": 64
      },
      "drift_prior": {
        "expected_mean_pct": 0.19,
        "expected_std_pct": 0.92,
        "max_consecutive_losses_warn": 5,
        "max_consecutive_losses_quarantine": 8,
        "psi_warn_threshold": 0.20,
        "psi_quarantine_threshold": 0.35
      },
      "portfolio_weight_prior": 0.25
    }
  ]
}
```

- **Parquet Companion (`btc_alpha_factory/results/artifacts/<sleeve_ver>/oos_equity_and_trades.parquet`):** Stores the verified OOS bar returns & trade ledger so `GPURegimeAndMonteCarloScanner` and `src/validation/multiple_testing.py` can re-verify cross-asset correlation (`XAUUSDr`/`US500r`/`USTECr`/`BTCUSDT`) on demand.

---

## SECTION 6: Hard Engineering Invariants & Anti-Overfitting Gates (NON-NEGOTIABLE)

Antigravity MUST enforce all 6 invariants via automated `pytest` suites before any checkpoint or milestone transition:

### Invariant 1 — Zero Lookahead Bias (Bitwise Future-Perturbation Invariance)
- Every feature at bar $t$, regime posterior $\boldsymbol{\xi}_{t|t}$, alpha score $s_t$, and meta-probability $p_t$ depends strictly on bars $\le t$.
- Signal decided at `close[t]` enters **strictly at `open[t+1]`** (`entry_bar_idx == signal_bar_idx + 1`).
- **Unit Test Contract (`test_causality_gate.py`):** Mirror `src/validation/leakage_tests.py::check_future_perturbation_invariance` at `probe_fractions = (0.35, 0.55, 0.75)`: replace bars `[t+1 : N]` with random `10x` price/volume/delta shocks and verify `max(|out_orig[:t+1] - out_shocked[:t+1]|) <= 1e-6` (GPU `float32`) / `<= 1e-11` (CPU `float64`).
- **IS-Only Calibration Gate:** HMM parameters $\Theta$, LightGBM/TCN weights, Platt calibrator, MDA pruning mask, and PSI reference bins MUST be fit exclusively on `[train_start : train_end]` and raise `LeakageViolationError` if mutating `[test_start : test_end]` changes any fitted parameter.

### Invariant 2 — Worst-Case Intrabar Resolution & Gap Safety
- Inside `gpu_triple_barrier.py`, if both `SL` and `TP` fall inside `[low[u], high[u]]` on bar $u$, **Stop-Loss ALWAYS triggers first** (`h_sl <= h_tp -> SL`).
- No trade may span across `gap_reset_mask[u] == True` (e.g., `2026-10-27` maintenance halt); open trades force-close at bar `u-1` close with full taker friction.
- Synthetic unit test with engineered engulfing bar touching both `TP` and `SL` MUST assert `exit_code == EXIT_SL` and `net_ret < 0`.

### Invariant 3 — Purged & Embargoed Walk-Forward Cross-Validation
For our contiguous 374-day `BTCUSDT` dataset (`2025-12-01`..`2026-12-09`, `start="2025-12-01"`), exact chronological fold geometry extending `src/engine/walk_forward.py::PurgedWalkForwardSplitter` (`anchored=False`, `min_train_fraction=0.40`, `n_folds=5`):

| Timeframe | Contiguous Bars $N$ | Initial Train (`40%`) | Fold Step | Purge Gap (`= H_max`) | Embargo Gap (`max(24, ceil(0.01*N))`) | Total Purge+Embargo |
|---|---:|---:|---:|---:|---:|---:|
| `1m` | `538,533` | `215,413` (~150d) | `64,624` (~45d) | `240` (4h) | `5,386` (~3.7d) | `5,626` |
| `5m` | `107,707` | `43,082` (~150d) | `12,925` (~45d) | `72` (6h) | `1,078` (~3.7d) | `1,150` |
| `15m` *(Primary)* | `35,903` | `14,361` (~150d) | `4,308` (~45d) | `48` (12h) | `360` (~3.75d) | `408` |
| `30m` | `17,952` | `7,180` (~150d) | `2,154` (~45d) | `36` (18h) | `180` (~3.75d) | `216` |
| `1h` | `8,976` | `3,590` (~150d) | `1,077` (~45d) | `24` (24h) | `90` (~3.75d) | `114` |

- Hard Assertion: `0 <= train_start < train_end < test_start < test_end <= N` and `test_start - train_end == purge_bars + embargo_bars` on every fold, AND every training label whose barrier exit bar `exit_idx >= train_end` is explicitly purged (`weight = 0`).

### Invariant 4 — Statistical Rejection Gates (Strictly OOS Only)
Every candidate sleeve MUST pass **ALL** 8 gates computed strictly on concatenated non-overlapping OOS folds using `src/validation/multiple_testing.py` before entry into `leaderboard.json`:

| Gate Metric | Hard Promotion Threshold | Source Function |
|---|---|---|
| **Minimum OOS Trades** | `>= 100` (`5m`/`15m`) or `>= 50` (`30m`/`1h`) | `MIN_OOS_TRADES_BY_TF` |
| **OOS Profit Factor (Base 1x Taker + Impact)** | `>= 1.25` | `gpu_triple_barrier.py` |
| **OOS Profit Factor (2x Cost/Slippage Stress)** | `>= 1.15` | `cost_model.py` (`stress_mult=2.0`) |
| **OOS Max Drawdown** | `<= 12.0%` | `metrics_engine.py` |
| **Deflated Sharpe Ratio (DSR)** | `>= 0.95` (at $N_{\text{trials}}$ effective configs tested) | `src/validation/multiple_testing.py` |
| **Probability of Backtest Overfitting (PBO, CSCV $S=8$)** | `<= 0.30` | `compute_cscv_pbo(...)` |
| **White's Reality Check & Newey-West HAC** | `WRC p <= 0.05` AND `NW p <= 0.05` | `whites_reality_check_bootstrap(...)`, `newey_west_one_sided_pvalue(...)` |
| **Benjamini-Hochberg FDR** | `q <= 0.10` across all tested candidates | `benjamini_hochberg_fdr(...)` |

- Any failure sets sleeve verdict to `REJECTED` (never promoted to `leaderboard.json`).

### Invariant 5 — Live Alpha Decay, Feature PSI & Automated Kill-Switch
Extend `src/live/drift_monitor.py::OnlineDriftMonitor` with dual return-drift + covariate-drift monitoring:
1. **Return Expectancy Drift (Existing Page-Hinkley + Rolling Z-Score):**
   - `PH_stat >= 3.5` or `z <= -1.96` or `consec_losses >= 5` $\implies$ `DRIFT_WARNING` (`allocation *= 0.50`).
   - `PH_stat >= 6.5` or `z <= -2.80` or `consec_losses >= 8` $\implies$ `AUTO_QUARANTINE` (`allocation = 0.00`).
2. **Online Feature Population Stability Index (PSI) across Top-5 Meta Features:**
   Over rolling last `W_psi = 200` live closed bars against IS decile bins $\{q_b^{\text{IS}}\}_{b=1}^{10}$ stored in `psi_feature_bins.json`:
   $$\text{PSI}_f(t) = \sum_{b=1}^{10} \left(p^{\text{live}}_{f,b} - q^{\text{IS}}_{f,b}\right)\ln\!\left(\frac{\max(p^{\text{live}}_{f,b}, 10^{-4})}{\max(q^{\text{IS}}_{f,b}, 10^{-4})}\right), \qquad \text{PSI}_{\max}(t) = \max_{f \in \text{Top5}} \text{PSI}_f(t)$$
   - `PSI_max >= 0.20` $\implies$ `DRIFT_WARNING` (`allocation *= 0.50`).
   - `PSI_max >= 0.35` $\implies$ `AUTO_QUARANTINE` (`allocation = 0.00`, persisted to SQLite `sub_accounts.health_status` + Uzbek audit log alert).
3. **Portfolio-Level Hard Kill-Switches (Preserved in `ExecutionTCAEngine`):** Daily loss `<= -2.0%` halts new entries; total portfolio DD `>= 5.0%` engages `EMERGENCY_KILL_SWITCH` and flattens all open positions.

### Invariant 6 — Platform, Determinism & Safety Engineering
- **Windows Multiprocessing Safety:** Every CLI/script entry point MUST guard execution under `if __name__ == "__main__":`; PyTorch DataLoaders default to `num_workers=0` on `os.name == "nt"`.
- **Path Hygiene:** Exclusively `pathlib.Path`; zero hardcoded OS separators or relative CWD assumptions.
- **CUDA `float32` Contiguous + CPU Parity:** Every tensor module enforces `.contiguous().to(dtype=torch.float32)` and MUST pass `torch.allclose(out_cpu, out_cuda.cpu(), atol=1e-5, rtol=1e-4)` when CUDA is available, degrading cleanly to `cpu` when unavailable.
- **MT5 Demo-Lock Preservation:** `MT5Gateway.verify_demo_lock_or_raise()` MUST remain unmodified; `AutonomousEngineDaemon` defaults to `ExecutionMode.SHADOW`.
- **Source Protection Protocol:** Because `git_available = false` on the host, Antigravity MUST call `ProjectStateManager.preserve_before_edit(path)` before editing any pre-existing file and `create_checkpoint(...)` after every verified milestone.

---

## SECTION 7: Antigravity Autonomous Execution Checklist

Integrates directly with `btc_alpha_factory/project_state/` (resuming strictly from verified `MILESTONE_00` checkpoint `CP_003_20261210T131232Z_MILESTONE_00_COMPLETE`). **Antigravity MUST NOT advance to milestone $N+1$ until all CLI commands, pytest suites, numerical assertions, and SHA-256 checkpoints for milestone $N$ succeed.**

### Mandatory Pre-Flight Resume Command (Run Before Every Session)
```powershell
.\venv\Scripts\python.exe btc_alpha_factory\main.py resume-audit
.\venv\Scripts\pytest.exe btc_alpha_factory\tests tests -q
```
*Pass Criterion:* `Repository Consistent = True` and all `58` baseline tests pass.

---

### `MILESTONE_01`: Data Gap Guard, Layer 1 Alpha Families (`ALPHA_01..05`) & Layer 2 Online Regime HMM

- **Files to Modify (call `preserve_before_edit` first):**
  - `btc_alpha_factory/config.py` (add `contiguous_start_utc: str = "2025-12-01"`, `gap_reset_multiplier: int = 5`, `vram_memory_fraction: float = 0.55`)
  - `btc_alpha_factory/src/dataloader.py` (enforce default `start="2025-12-01"` option, emit `gap_reset_mask` `(T,)` `bool` tensor, and expose `load_contiguous_gpu_bundle(timeframe, device)`)
- **Files to Create:**
  - `btc_alpha_factory/src/alphas/__init__.py`
  - `btc_alpha_factory/src/alphas/ops.py` (causal `rolling_mean`, `rolling_std`, `causal_robust_zscore`, `causal_gap_ema`)
  - `btc_alpha_factory/src/alphas/base.py` (`AlphaOutput` dataclass, `BaseOrderFlowAlpha` abstract interface)
  - `btc_alpha_factory/src/alphas/alpha_01.py` .. `alpha_05.py` (exact Layer 1 equations from Section 2.3)
  - `btc_alpha_factory/src/alphas/registry.py` (`ALPHA_REGISTRY`, `compute_all_alphas(...)`)
  - `btc_alpha_factory/src/regime/__init__.py`
  - `btc_alpha_factory/src/regime/online_hmm.py` (`OnlineMicrostructureHMM` 4-state causal Hamilton forward filter + deterministic label alignment + `G_mat` regime gating)
  - `btc_alpha_factory/tests/test_layer1_alphas.py`
  - `btc_alpha_factory/tests/test_layer2_regime_hmm.py`
- **Verification CLI Commands:**
  ```powershell
  .\venv\Scripts\pytest.exe btc_alpha_factory\tests\test_layer1_alphas.py btc_alpha_factory\tests\test_layer2_regime_hmm.py -v
  .\venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'btc_alpha_factory'); from src.dataloader import load_orderflow_df; df = load_orderflow_df('1m', start='2025-12-01'); assert df.height == 538533, df.height; print('CONTIGUOUS_1M_OK:', df.height)"
  ```
- **Required Pytest & Numerical Sanity Checks:**
  1. `test_gap_reset_mask_detects_oct27_halt`: verifies exact detection of the `2026-10-27 00:02->00:30 UTC` gap without synthetic bar insertion.
  2. `test_all_five_alphas_zero_lookahead`: future perturbation at `(0.35, 0.55, 0.75)` yields `max_abs_diff <= 1e-6` on `cuda:0` and `0.0` on `cpu`.
  3. `test_all_five_alphas_cpu_gpu_parity`: `torch.allclose(cpu_out, gpu_out.cpu(), atol=1e-5, rtol=1e-4)` and zero `NaN`/`Inf` across `35,903` real `15m` bars.
  4. `test_no_raw_cvd_index4_dependency`: mutating `X[..., 4]` (`cvd`) leaves all 5 alpha outputs bit-identical (`max_abs_diff == 0.0`).
  5. `test_hmm_forward_only_and_simplex_invariant`: verifies `abs(regime_probs.sum(dim=-1) - 1.0).max() < 1e-5`, zero lookahead under future shock, deterministic state ordering across random seeds, and `tox_scale == 0.0` when $P(S_t=3) \ge 0.75$.
- **Checkpoint Action:** Update `MASTER_STATE.json`, `TASK_QUEUE.json`, `MODEL_STATUS.json`, and invoke `ProjectStateManager.create_checkpoint(checkpoint_tag="MILESTONE_01_LAYER1_LAYER2_VERIFIED", ...)`.

---

### `MILESTONE_02`: Layer 3 GPU Vectorized Triple-Barrier Engine, Purged WFA & Meta-Labeling Brain

- **Files to Create:**
  - `btc_alpha_factory/src/backtest/__init__.py`
  - `btc_alpha_factory/src/backtest/cost_model.py` (Binance UM maker/taker + spread + $\Delta P = Y\sigma\sqrt{Q/V}$ impact + `2x` stress)
  - `btc_alpha_factory/src/backtest/purged_wfa.py` (timeframe-aware Purged & Embargoed WFA splitter + barrier-overlap label purger + concurrency uniqueness weights $\bar{u}_i$)
  - `btc_alpha_factory/src/backtest/gpu_triple_barrier.py` (chunked `cuda:0` 1,024-config vectorized triple-barrier evaluator with worst-case SL-first intrabar tie-break & gap exit)
  - `btc_alpha_factory/src/meta/__init__.py`
  - `btc_alpha_factory/src/meta/features.py` (exact 33-feature causal `X_meta` assembler excluding `cvd` index `4`)
  - `btc_alpha_factory/src/meta/meta_labeler.py` (`LightGBMMetaLabeler` with Platt calibration + MDA pruning, plus `TCNAttentionMetaLabeler` challenger on `cuda:0`)
  - `btc_alpha_factory/tests/test_gpu_triple_barrier.py`
  - `btc_alpha_factory/tests/test_meta_labeler.py`
- **Verification CLI Commands:**
  ```powershell
  .\venv\Scripts\pytest.exe btc_alpha_factory\tests\test_gpu_triple_barrier.py btc_alpha_factory\tests\test_meta_labeler.py -v
  .\venv\Scripts\python.exe -c "import torch; print('VRAM_PEAK_MB:', round(torch.cuda.max_memory_allocated()/1e6, 1) if torch.cuda.is_available() else 0.0)"
  ```
- **Required Pytest & Numerical Sanity Checks:**
  1. `test_worst_case_intrabar_sl_beats_tp`: engineered bar touching both `TP` and `SL` returns `exit_code == EXIT_SL` on both CPU and `cuda:0`.
  2. `test_execution_shift_open_t_plus_1`: signal at bar `t` executes strictly at `open[t+1]`; mutating `open[t]` has zero effect on trade PnL.
  3. `test_gpu_batch_1024_configs_vram_and_parity`: 1,024 configs on `15m` (`35,903` bars) complete in `< 5.0s`, peak CUDA memory `< 1,800 MB`, and match CPU reference within `1e-5`.
  4. `test_purged_wfa_zero_label_overlap`: asserts `max(train_exit_idx) < train_end` and `test_start - train_end == purge_bars + embargo_bars` across all 5 folds.
  5. `test_meta_labeler_is_only_calibration_and_causality`: mutating OOS labels/features leaves fitted LightGBM/TCN weights and Platt parameters bit-identical; predicted $p_t \in [0, 1]$ with zero NaNs; TCN attention mask verified strictly causal (`max_abs_diff <= 1e-6`).
- **Checkpoint Action:** Invoke `ProjectStateManager.create_checkpoint(checkpoint_tag="MILESTONE_02_BACKTEST_META_VERIFIED", ...)`.

---

### `MILESTONE_03`: Statistical Overfitting Gate, Atomic Artifact Contract & Research Factory CLI

- **Files to Modify (`preserve_before_edit` first):**
  - `btc_alpha_factory/main.py` (add `research-run --timeframe 15m --device auto --export-artifacts` and `validate-contract` Typer commands)
- **Files to Create:**
  - `btc_alpha_factory/src/validation/__init__.py`
  - `btc_alpha_factory/src/validation/gates.py` (bridges directly to `src/validation/multiple_testing.py` for DSR, CSCV PBO, WRC, Newey-West HAC, BH-FDR, `2x` cost stress, and computes IS decile bins for Feature PSI)
  - `btc_alpha_factory/src/validation/artifact_exporter.py` (atomic `.tmp -> fsync -> SHA-256 -> os.replace` publisher for `results/leaderboard.json` + `results/artifacts/<ver>/`)
  - `btc_alpha_factory/tests/test_statistical_gates_and_contract.py`
- **Verification CLI Commands:**
  ```powershell
  .\venv\Scripts\pytest.exe btc_alpha_factory\tests\test_statistical_gates_and_contract.py -v
  .\venv\Scripts\python.exe btc_alpha_factory\main.py research-run --timeframe 15m --device auto --export-artifacts
  .\venv\Scripts\python.exe btc_alpha_factory\main.py validate-contract
  ```
- **Required Pytest & Numerical Sanity Checks:**
  1. `test_random_noise_alpha_rejected_by_dsr_pbo`: synthetic white-noise strategy MUST be rejected (`DSR < 0.95` or `PBO > 0.30`) and NEVER written to `promoted_sleeves`.
  2. `test_2x_cost_stress_disqualifies_thin_edge`: candidate with `PF_base = 1.28` and `PF_2x = 1.08` is strictly rejected.
  3. `test_atomic_artifact_contract_sha256_integrity`: verifies JSON schema `2.0.0`, SHA-256 match for HMM/Meta/PSI files, and catches single-byte weight tampering.
  4. Real `15m` full research run completes end-to-end without OOM and writes valid `results/leaderboard.json` + `docs/MILESTONE_03_RESEARCH_AUDIT.md`.
- **Checkpoint Action:** Invoke `ProjectStateManager.create_checkpoint(checkpoint_tag="MILESTONE_03_STATISTICAL_CONTRACT_VERIFIED", ...)`.

---

### `MILESTONE_04`: Unified Shadow/Live Integration (`src/live/` + `src/gui/`) & Full Regression Verification

- **Files to Create:**
  - `src/live/crypto_market_feed.py` (closed-bar Binance UM `aggTrades` / REST backfill -> exact 18 `FEATURE_COLUMNS` via `btc_alpha_factory/src/features.py` with `stale_quote` guard)
  - `src/live/artifact_loader.py` (read-only SHA-256 verified hot-loader for `btc_alpha_factory/results/leaderboard.json`, safe fallback to last known good artifact on corrupt/missing file)
  - `tests/test_stage5_unified_orderflow_live.py`
- **Files to Modify (`preserve_before_edit` first):**
  - `src/engine/risk_engine.py` (add optional `vol_floor_pct: float = 0.0025` to `RiskConfig` preserving default backward compatibility)
  - `src/live/portfolio_allocator.py` (add Fractional Kelly conviction mapping from meta $p_t$, `cvar_throttle_mult`, dynamic `SA_06..SA_09` registration, preserving `SA_01..SA_05` behavior)
  - `src/live/gpu_risk_scanner.py` (add optional 4th asset `BTCUSDT` + `cvar_throttle_mult` output field)
  - `src/live/drift_monitor.py` (add `evaluate_feature_psi(...)` with `0.20` warning / `0.35` auto-quarantine merged into `HealthStatus`)
  - `src/live/execution_tca_engine.py` (add square-root impact estimate + `meta_prob_pt`, `regime_state`, `kelly_conviction` to `tca_execution_log.csv`)
  - `src/live/sub_account_ledger.py` (support dynamic `SA_06..SA_09` upsert from `leaderboard.json` while keeping `SA_01..SA_05` schema intact)
  - `src/live/engine_daemon.py` (poll `artifact_loader.py` every 60s, evaluate promoted BTC Order Flow sleeves on closed bar boundaries in `SHADOW` mode, push regime/meta/PSI telemetry to SQLite `daemon_state`)
  - `src/gui/control_center.py` (render `BTCUSDT` Order Flow sleeves, live Regime $P(S_t)$, Meta $p_t$, CVaR throttle %, and Feature PSI badge in existing dark `#0B0F19` dashboard)
- **Verification CLI Commands:**
  ```powershell
  .\venv\Scripts\pytest.exe tests\test_stage5_unified_orderflow_live.py -v
  .\venv\Scripts\pytest.exe tests btc_alpha_factory\tests -v
  .\venv\Scripts\python.exe -m src.live.engine_daemon --mode SHADOW --portfolio PORTFOLIO_B --once
  .\venv\Scripts\python.exe btc_alpha_factory\main.py resume-audit
  ```
- **Required Pytest & Numerical Sanity Checks:**
  1. `test_legacy_58_tests_zero_regression`: ALL `58` pre-existing `pytest` cases across `tests/` and `btc_alpha_factory/tests/` pass with zero skipped/broken assertions.
  2. `test_fractional_kelly_respects_2pct_sl_and_cvar_throttle`: verifies `approved_lots == 0` when $p_t < p_{\min}$, `approved_lots * sl_loss_per_lot <= 0.02 * sub_equity`, and `cvar_99_pct >= 4.5%` forces `approved_lots == 0`.
  3. `test_psi_drift_auto_quarantines_sleeve_to_zero`: shifted feature distribution with `PSI = 0.42 > 0.35` transitions `health_status -> AUTO_QUARANTINE` and forces allocation `0.0`.
  4. `test_corrupt_leaderboard_sha256_blocked_without_crashing_daemon`: tampered weight file is rejected by `artifact_loader.py` with Uzbek audit alert while existing live sleeves continue uninterrupted.
  5. `test_mt5_demo_lock_still_blocks_real_account`: `SecurityViolationError` still fires immediately on any non-DEMO MT5 account.
  6. Smoke cycle `engine_daemon --mode SHADOW --once` exits `0` with valid SQLite `telemetry["gpu"]` and `telemetry["orderflow_sleeves"]` JSON persisted.
- **Final Checkpoint Action:** Update `MASTER_STATE.json` (`status = "PRODUCTION_SHADOW_READY"`), write `btc_alpha_factory/docs/MILESTONE_04_UNIFICATION_AUDIT.md`, and invoke `ProjectStateManager.create_checkpoint(checkpoint_tag="MILESTONE_04_UNIFIED_SYSTEM_COMPLETE", ...)`.