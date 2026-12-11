"""Real CUDA Purged Walk-Forward Alpha Discovery Pipeline — Phase 2.5 (`src/validation/research_runner.py`).

Evaluates all 7 orthogonal alpha families (`ALPHA_01..ALPHA_07`, including OI Crowding Squeeze
and Perp-Spot Basis Absorption) using:
  - Strictly causal rolling quantile triggers (`5% / 10% / 15%`) fixing signal starvation.
  - Hard Toxic Liquidation Circuit-Breaker ONLY when `P(S_t = 3) >= 0.85`.
  - Strict `MAKER_LIMIT` execution (strict cross fill, 2 bps Maker entry/TP, full Taker SL/Time/Gap)
    for mean-reversion alphas (`ALPHA_01`, `ALPHA_04`, `ALPHA_07`), and `TAKER` for momentum/squeeze alphas.
  - ALL 8 NON-NEGOTIABLE OOS statistical gates (`DSR >= 0.95`, `PBO <= 0.30`, `WRC p <= 0.05`,
    `NW p <= 0.05`, `BH-FDR q <= 0.10`, `PF_1x >= 1.25`, `PF_2x >= 1.15`, `Max DD <= 12.0%`,
    `Min OOS Trades`).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from config import DEFAULT_CONFIG
from src.alphas.registry import (
    EXTENDED_ALPHA_ORDER,
    MEAN_REVERSION_ALPHAS,
    causal_quantile_trigger,
    compute_extended_alphas,
)
from src.backtest.cost_model import (
    BinanceCostConfig,
    compute_maker_exit_costs,
    compute_round_turn_cost_tensor,
)
from src.backtest.gpu_triple_barrier import (
    EXIT_NONE,
    compute_causal_bar_sigma,
    evaluate_triple_barrier_batch,
    simulate_non_overlapping_portfolio_numba,
)
from src.backtest.purged_wfa import (
    PurgedWFASplitter,
    compute_uniqueness_and_return_weights,
    purge_overlapping_train_events,
)
from src.dataloader import load_contiguous_gpu_bundle
from src.meta.features import META_FEATURE_NAMES, assemble_meta_features
from src.meta.meta_labeler import LightGBMMetaLabeler
from src.regime.online_hmm import OnlineMicrostructureHMM, build_regime_observations
from src.validation.artifact_exporter import (
    DEFAULT_RESULTS_DIR,
    export_leaderboard_atomic,
    sha256_file,
)
from src.validation.gates import (
    GateEvaluationResult,
    compute_psi_reference_bins,
    evaluate_batch_with_fdr,
)


def _simulate_oos_bar_returns(
    signals_1d: np.ndarray,
    net_rets_1d: np.ndarray,
    exit_idx_1d: np.ndarray,
    exit_codes_1d: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, float, float]:
    """Non-overlapping position-lock simulator returning `(bar_returns, trades, pf, max_dd_pct)`."""
    n = len(signals_1d)
    bar_rets = np.zeros(n, dtype=np.float64)
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    gross_pos = 0.0
    gross_neg = 0.0
    trades = 0
    next_free = 0

    for t in range(n - 1):
        if t < next_free:
            continue
        if signals_1d[t] != 0:
            if exit_codes_1d is not None and int(exit_codes_1d[t]) == EXIT_NONE:
                continue  # Unfilled Maker limit order -> skipped
            r = float(net_rets_1d[t])
            ex = int(exit_idx_1d[t])
            ex_clamped = min(max(ex, t + 1), n - 1)
            bar_rets[ex_clamped] += r
            trades += 1
            if r > 0.0:
                gross_pos += r
            elif r < 0.0:
                gross_neg += -r
            equity *= math.exp(r)
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak
            if dd > max_dd:
                max_dd = dd
            next_free = ex + 1 if ex > t else t + 1

    pf = (gross_pos / gross_neg) if gross_neg > 1e-12 else (99.0 if gross_pos > 0.0 else 0.0)
    return bar_rets, trades, pf, max_dd * 100.0


def _build_barrier_grid(timeframe: str) -> List[Tuple[float, float, int, float]]:
    """Deterministic barrier & causal quantile grid `(alpha_tp, beta_sl, horizon_H, q_pct)`."""
    if timeframe in ("5m", "15m"):
        horizons = (12, 24)
    elif timeframe == "1h":
        horizons = (8, 16)
    else:  # 4h swing
        horizons = (6, 12)

    grid: List[Tuple[float, float, int, float]] = []
    for a_tp in (1.5, 2.0, 2.5):
        for b_sl in (1.0, 1.5):
            for h_val in horizons:
                for q_pct in (0.05, 0.10, 0.15):
                    grid.append((a_tp, b_sl, h_val, q_pct))
    return grid


def _quantile_window_for_tf(timeframe: str) -> int:
    return {"5m": 480, "15m": 240, "30m": 180, "1h": 168, "4h": 90}.get(timeframe, 180)


def _save_sleeve_artifacts(
    sa_id: str,
    alpha_id: str,
    timeframe: str,
    hmm: OnlineMicrostructureHMM,
    meta: Optional[LightGBMMetaLabeler],
    X_meta_is: np.ndarray,
    results_dir: Path,
) -> Dict[str, str]:
    """Persist HMM weights, Meta weights, and PSI reference bins and return relative paths + SHA-256."""
    art_dir = results_dir / "artifacts" / f"{sa_id}_{alpha_id}_{timeframe}"
    art_dir.mkdir(parents=True, exist_ok=True)

    hmm_path = art_dir / "hmm_weights.pt"
    torch.save(
        {
            "pi": hmm.pi.detach().cpu(),
            "A": hmm.A.detach().cpu(),
            "mu": hmm.mu.detach().cpu(),
            "var": hmm.var.detach().cpu(),
            "G_mat": hmm.G_mat.detach().cpu(),
        },
        hmm_path,
    )

    meta_path = art_dir / "meta_model.json"
    if meta is not None and meta.model is not None and hasattr(meta.model, "save_model"):
        meta.model.save_model(str(meta_path))
    else:
        meta_path.write_text(
            json.dumps(
                {
                    "backend": "CONSTANT_OR_DISABLED",
                    "calibrator": meta.calibrator.to_dict() if meta is not None else {"enabled": False},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    top_indices = list(range(min(10, X_meta_is.shape[1])))
    psi_payload = compute_psi_reference_bins(X_meta_is, META_FEATURE_NAMES, top_indices=top_indices, n_bins=10)
    psi_path = art_dir / "psi_baseline.json"
    psi_path.write_text(json.dumps(psi_payload, indent=2), encoding="utf-8")

    return {
        "hmm_weights_path": str(hmm_path.relative_to(results_dir)).replace("\\", "/"),
        "hmm_weights_sha256": sha256_file(hmm_path),
        "meta_weights_path": str(meta_path.relative_to(results_dir)).replace("\\", "/"),
        "meta_weights_sha256": sha256_file(meta_path),
        "psi_baseline_path": str(psi_path.relative_to(results_dir)).replace("\\", "/"),
        "psi_baseline_sha256": sha256_file(psi_path),
    }


def run_purged_wfa_research(
    timeframe: str = "15m",
    device: str = "auto",
    export_artifacts: bool = True,
    merge_leaderboard: bool = False,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Dict[str, Any]:
    """Run real GPU Purged WFA over all 7 alpha families (`ALPHA_01..ALPHA_07`) on contiguous `BTCUSDT`."""
    t0 = time.perf_counter()
    use_dev = "cuda:0" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    dev_t = torch.device(use_dev)

    bundle = load_contiguous_gpu_bundle(
        timeframe=timeframe,
        cfg=DEFAULT_CONFIG,
        device=use_dev,
        start="2025-12-01",
        include_derivatives=True,
    )
    if dev_t.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    X = bundle["X"]                  # (1, T, 18) float32
    P = bundle["P"]                  # (1, T, 6)  float32
    gmask = bundle["gap_reset_mask"] # (1, T)     bool
    D = bundle["D"]                  # (1, T, 11) float32 derivatives
    T = int(X.shape[1])

    # Layer 1: All 7 strictly causal alpha families (NEVER reads raw cvd index 4)
    raw_scores_7, _, _ = compute_extended_alphas(X, P, gmask, D=D)  # (1, T, 7)
    alpha_ids = list(EXTENDED_ALPHA_ORDER)
    obs_all = build_regime_observations(X, window=min(240, max(60, T // 10)))  # (1, T, 4)

    sigma_bar = compute_causal_bar_sigma(X)
    vol_1d = P[0, :, 4].clamp(min=1e-6)
    rt_cost_1x = compute_round_turn_cost_tensor(vol_1d, sigma_bar, BinanceCostConfig(stress_mult=1.0))
    rt_cost_2x = compute_round_turn_cost_tensor(vol_1d, sigma_bar, BinanceCostConfig(stress_mult=2.0))
    mk_tp_1x, mk_sl_1x = compute_maker_exit_costs(vol_1d, sigma_bar, BinanceCostConfig(stress_mult=1.0))
    mk_tp_2x, mk_sl_2x = compute_maker_exit_costs(vol_1d, sigma_bar, BinanceCostConfig(stress_mult=2.0))

    splitter = PurgedWFASplitter(timeframe=timeframe, n_folds=5, min_train_fraction=0.40, anchored=False)
    folds = splitter.split(T)

    grid = _build_barrier_grid(timeframe)
    horizons = sorted({g[2] for g in grid})
    q_win = _quantile_window_for_tf(timeframe)
    n_trials_effective = len(alpha_ids) * len(grid) * 2

    cand_keys: List[Tuple[int, str, str, str]] = []
    for a_idx, aid in enumerate(alpha_ids):
        exec_m = "MAKER_LIMIT" if aid in MEAN_REVERSION_ALPHAS else "TAKER"
        cand_keys.append((a_idx, aid, "QUANTILE", exec_m))
        cand_keys.append((a_idx, aid, "META", exec_m))

    oos_len = folds[-1].test_end - folds[0].test_start
    oos_offset = folds[0].test_start

    def _cid(aid: str, mode: str) -> str:
        return f"{aid}_{mode}_{timeframe}"

    oos_rets_1x: Dict[str, np.ndarray] = {_cid(aid, m): np.zeros(oos_len, dtype=np.float64) for _, aid, m, _ in cand_keys}
    oos_rets_2x: Dict[str, np.ndarray] = {_cid(aid, m): np.zeros(oos_len, dtype=np.float64) for _, aid, m, _ in cand_keys}
    oos_trades_1x: Dict[str, int] = {_cid(aid, m): 0 for _, aid, m, _ in cand_keys}
    oos_pos_1x: Dict[str, float] = {_cid(aid, m): 0.0 for _, aid, m, _ in cand_keys}
    oos_neg_1x: Dict[str, float] = {_cid(aid, m): 0.0 for _, aid, m, _ in cand_keys}
    oos_pos_2x: Dict[str, float] = {_cid(aid, m): 0.0 for _, aid, m, _ in cand_keys}
    oos_neg_2x: Dict[str, float] = {_cid(aid, m): 0.0 for _, aid, m, _ in cand_keys}
    last_fold_state: Dict[str, Dict[str, Any]] = {}

    for fold in folds:
        # 1) Layer 2 HMM fit STRICTLY on IS [train_start : train_end]
        hmm = OnlineMicrostructureHMM(tox_soft_start=0.80, tox_hard_cutoff=0.85, device="cpu")
        hmm.fit_in_sample(obs_all[:, fold.train_start : fold.train_end, :], n_iter=12)

        p_regime_prefix = hmm.forward_filter(
            obs_all[:, : fold.test_end, :].detach().cpu(),
            gmask[:, : fold.test_end].detach().cpu(),
        ).to(dev_t)
        hmm.to(dev_t)
        p_toxic_1d = p_regime_prefix[0, :, 3]  # Hard circuit-breaker ONLY when P(S_t=3) >= 0.85
        gated_5_prefix, _, _ = hmm.gate_alphas(raw_scores_7[:, : fold.test_end, :5], p_regime_prefix)

        P_sub = P[:, : fold.test_end, :]
        g_sub = gmask[:, : fold.test_end]
        sig_sub = sigma_bar[: fold.test_end]
        c1_sub = rt_cost_1x[: fold.test_end]
        c2_sub = rt_cost_2x[: fold.test_end]
        mtp1_sub, msl1_sub = mk_tp_1x[: fold.test_end], mk_sl_1x[: fold.test_end]
        mtp2_sub, msl2_sub = mk_tp_2x[: fold.test_end], mk_sl_2x[: fold.test_end]

        for a_idx, aid in enumerate(alpha_ids):
            exec_mode = "MAKER_LIMIT" if aid in MEAN_REVERSION_ALPHAS else "TAKER"
            score_1d = raw_scores_7[0, : fold.test_end, a_idx]

            # Precompute causal quantile trigger vectors for q_pct in (0.05, 0.10, 0.15)
            q_signals: Dict[float, torch.Tensor] = {}
            for qp in (0.05, 0.10, 0.15):
                q_signals[qp] = causal_quantile_trigger(
                    score_1d, window=q_win, q_pct=qp, p_toxic=p_toxic_1d, tox_cutoff=0.85
                )

            best_is_score = -1e9
            best_cfg: Tuple[float, float, int, float] = grid[0]
            best_tb1_sig: Optional[np.ndarray] = None
            best_tb1_net: Optional[np.ndarray] = None
            best_tb1_ex: Optional[np.ndarray] = None
            best_tb1_code: Optional[np.ndarray] = None
            best_tb1_lbl: Optional[np.ndarray] = None
            best_tb2_net: Optional[np.ndarray] = None

            for h_val in horizons:
                h_cfgs = [g for g in grid if g[2] == h_val]
                C_h = len(h_cfgs)
                sig_mat = torch.stack([q_signals[g[3]] for g in h_cfgs], dim=0)
                a_tp_t = torch.tensor([g[0] for g in h_cfgs], dtype=torch.float32, device=dev_t)
                b_sl_t = torch.tensor([g[1] for g in h_cfgs], dtype=torch.float32, device=dev_t)

                tb1 = evaluate_triple_barrier_batch(
                    P_sub,
                    sig_mat,
                    sig_sub,
                    g_sub,
                    a_tp_t,
                    b_sl_t,
                    horizon_H=h_val,
                    round_turn_cost=c1_sub,
                    chunk_size=128,
                    execution_mode=exec_mode,
                    maker_tp_cost=mtp1_sub if exec_mode == "MAKER_LIMIT" else None,
                    maker_sl_cost=msl1_sub if exec_mode == "MAKER_LIMIT" else None,
                )
                tb2 = evaluate_triple_barrier_batch(
                    P_sub,
                    sig_mat,
                    sig_sub,
                    g_sub,
                    a_tp_t,
                    b_sl_t,
                    horizon_H=h_val,
                    round_turn_cost=c2_sub,
                    chunk_size=128,
                    execution_mode=exec_mode,
                    maker_tp_cost=mtp2_sub if exec_mode == "MAKER_LIMIT" else None,
                    maker_sl_cost=msl2_sub if exec_mode == "MAKER_LIMIT" else None,
                )

                sig_np = sig_mat.cpu().numpy()
                net1_np = tb1.net_returns.cpu().numpy()
                ex1_np = tb1.exit_indices.cpu().numpy()
                code1_np = tb1.exit_codes.cpu().numpy()
                lbl1_np = tb1.meta_labels.cpu().numpy()
                net2_np = tb2.net_returns.cpu().numpy()

                for ci, cfg in enumerate(h_cfgs):
                    # Mask unfilled Maker signals before IS portfolio evaluation
                    eff_s_is = np.where(
                        code1_np[ci, fold.train_start : fold.train_end] != EXIT_NONE,
                        sig_np[ci, fold.train_start : fold.train_end],
                        0,
                    ).astype(np.int8)
                    r_is = net1_np[ci, fold.train_start : fold.train_end]
                    e_is = ex1_np[ci, fold.train_start : fold.train_end] - fold.train_start
                    tr_is, pf_is, dd_is, tot_is = simulate_non_overlapping_portfolio_numba(eff_s_is, r_is, e_is)
                    min_is_tr = 15 if timeframe == "4h" else 30
                    if tr_is < min_is_tr:
                        score_obj = -100.0 + tr_is * 0.1
                    else:
                        score_obj = min(pf_is, 4.0) - 0.03 * dd_is + 0.01 * tot_is
                    if score_obj > best_is_score:
                        best_is_score = score_obj
                        best_cfg = cfg
                        best_tb1_sig = sig_np[ci]
                        best_tb1_net = net1_np[ci]
                        best_tb1_ex = ex1_np[ci]
                        best_tb1_code = code1_np[ci]
                        best_tb1_lbl = lbl1_np[ci]
                        best_tb2_net = net2_np[ci]

            assert best_tb1_sig is not None and best_tb1_net is not None and best_tb1_ex is not None
            assert best_tb1_code is not None and best_tb1_lbl is not None and best_tb2_net is not None

            # 3A) Evaluate QUANTILE primary signal on OOS [test_start : test_end]
            q_cid = _cid(aid, "QUANTILE")
            s_oos = best_tb1_sig[fold.test_start : fold.test_end]
            c_oos = best_tb1_code[fold.test_start : fold.test_end]
            r1_oos = best_tb1_net[fold.test_start : fold.test_end]
            r2_oos = best_tb2_net[fold.test_start : fold.test_end]
            e_oos = best_tb1_ex[fold.test_start : fold.test_end] - fold.test_start

            br1, tr1, _, _ = _simulate_oos_bar_returns(s_oos, r1_oos, e_oos, exit_codes_1d=c_oos)
            br2, _, _, _ = _simulate_oos_bar_returns(s_oos, r2_oos, e_oos, exit_codes_1d=c_oos)

            sl0 = fold.test_start - oos_offset
            sl1 = fold.test_end - oos_offset
            oos_rets_1x[q_cid][sl0:sl1] += br1
            oos_rets_2x[q_cid][sl0:sl1] += br2
            oos_trades_1x[q_cid] += tr1
            oos_pos_1x[q_cid] += float(br1[br1 > 0].sum())
            oos_neg_1x[q_cid] += float((-br1[br1 < 0]).sum())
            oos_pos_2x[q_cid] += float(br2[br2 > 0].sum())
            oos_neg_2x[q_cid] += float((-br2[br2 < 0]).sum())

            # 3B) Layer 3B Meta-Labeler fit STRICTLY on purged filled IS events
            m_cid = _cid(aid, "META")
            primary_dir_t = torch.from_numpy(best_tb1_sig).to(device=dev_t).unsqueeze(0)
            X_meta_all = assemble_meta_features(
                X[:, : fold.test_end, :],
                gated_5_prefix,
                p_regime_prefix,
                primary_dir_t,
                primary_alpha_idx=min(a_idx, 4),
            )[0].cpu().numpy()

            ev_idx = np.where((best_tb1_sig[: fold.train_end] != 0) & (best_tb1_code[: fold.train_end] != EXIT_NONE))[0]
            keep_mask = purge_overlapping_train_events(
                entry_idx=ev_idx + 1,
                exit_idx=best_tb1_ex[ev_idx],
                train_start=fold.train_start,
                train_end=fold.train_end,
            )
            ev_tr = ev_idx[keep_mask]
            meta_model = LightGBMMetaLabeler(use_cuda=(dev_t.type == "cuda"), random_state=42 + fold.fold_id)
            if len(ev_tr) >= 35:
                w_tr = compute_uniqueness_and_return_weights(
                    entry_idx=ev_tr + 1,
                    exit_idx=best_tb1_ex[ev_tr],
                    net_returns=best_tb1_net[ev_tr],
                    n_bars=fold.train_end,
                )
                meta_model.fit_in_sample(
                    X_meta_all[ev_tr],
                    best_tb1_lbl[ev_tr],
                    sample_weight=w_tr,
                    purge_gap_events=10,
                )
                p_oos = meta_model.predict_proba(X_meta_all[fold.test_start : fold.test_end])
                s_oos_meta = np.where(p_oos >= 0.50, s_oos, 0).astype(np.int8)
            else:
                meta_model.fit_in_sample(X_meta_all[:5], np.zeros(5, dtype=np.int32))
                s_oos_meta = np.zeros_like(s_oos)

            mbr1, mtr1, _, _ = _simulate_oos_bar_returns(s_oos_meta, r1_oos, e_oos, exit_codes_1d=c_oos)
            mbr2, _, _, _ = _simulate_oos_bar_returns(s_oos_meta, r2_oos, e_oos, exit_codes_1d=c_oos)
            oos_rets_1x[m_cid][sl0:sl1] += mbr1
            oos_rets_2x[m_cid][sl0:sl1] += mbr2
            oos_trades_1x[m_cid] += mtr1
            oos_pos_1x[m_cid] += float(mbr1[mbr1 > 0].sum())
            oos_neg_1x[m_cid] += float((-mbr1[mbr1 < 0]).sum())
            oos_pos_2x[m_cid] += float(mbr2[mbr2 > 0].sum())
            oos_neg_2x[m_cid] += float((-mbr2[mbr2 < 0]).sum())

            if fold.fold_id == folds[-1].fold_id:
                last_fold_state[q_cid] = {
                    "hmm": hmm,
                    "meta": None,
                    "X_meta_is": X_meta_all[fold.train_start : fold.train_end],
                    "best_cfg": best_cfg,
                    "exec_mode": exec_mode,
                }
                last_fold_state[m_cid] = {
                    "hmm": hmm,
                    "meta": meta_model,
                    "X_meta_is": X_meta_all[fold.train_start : fold.train_end],
                    "best_cfg": best_cfg,
                    "exec_mode": exec_mode,
                }

    # 4) Layer 3C Hard Statistical Gates (ZERO CHEATING)
    batch_inputs: List[Dict[str, Any]] = []
    for _, aid, mode_name, _ in cand_keys:
        cid = _cid(aid, mode_name)
        r1 = oos_rets_1x[cid]
        eq = np.exp(np.cumsum(r1))
        pk = np.maximum.accumulate(eq)
        max_dd_pct = float(np.max((pk - eq) / np.maximum(pk, 1e-12)) * 100.0) if len(eq) > 0 else 0.0

        pf1 = (oos_pos_1x[cid] / oos_neg_1x[cid]) if oos_neg_1x[cid] > 1e-12 else (99.0 if oos_pos_1x[cid] > 0 else 0.0)
        pf2 = (oos_pos_2x[cid] / oos_neg_2x[cid]) if oos_neg_2x[cid] > 1e-12 else (99.0 if oos_pos_2x[cid] > 0 else 0.0)

        batch_inputs.append(
            {
                "candidate_id": cid,
                "alpha_family": aid,
                "oos_bar_returns": r1,
                "oos_trades": oos_trades_1x[cid],
                "oos_pf_base": pf1,
                "oos_pf_2x": pf2,
                "oos_max_dd_pct": max_dd_pct,
            }
        )

    gate_results: List[GateEvaluationResult] = evaluate_batch_with_fdr(
        batch_inputs,
        timeframe=timeframe,
        n_trials_effective=n_trials_effective,
    )

    # 5) Export ONLY strictly PROMOTED sleeves (never relax gates!)
    promoted_new: List[Dict[str, Any]] = []
    next_sa_idx = 6
    for gr in gate_results:
        if gr.verdict != "PROMOTED":
            continue
        if next_sa_idx > 9:
            break
        sa_id = f"SA_0{next_sa_idx}"
        magic = 1015 + next_sa_idx
        st = last_fold_state[gr.candidate_id]
        a_tp, b_sl, h_val, q_pct = st["best_cfg"]
        arts = _save_sleeve_artifacts(
            sa_id=sa_id,
            alpha_id=gr.alpha_family,
            timeframe=timeframe,
            hmm=st["hmm"],
            meta=st["meta"],
            X_meta_is=st["X_meta_is"],
            results_dir=results_dir,
        )
        promoted_new.append(
            {
                "sa_id": sa_id,
                "magic": magic,
                "alpha_id": gr.alpha_family,
                "timeframe": timeframe,
                "symbol": "BTCUSDT",
                "execution_mode": st["exec_mode"],
                "status": "PROMOTED",
                "params": {
                    "alpha_tp": a_tp,
                    "beta_sl": b_sl,
                    "horizon_H": h_val,
                    "quantile_pct": q_pct,
                    "meta_prob_threshold": 0.50 if "_META_" in gr.candidate_id else 0.0,
                },
                "oos_metrics": {
                    "trades": gr.oos_trades,
                    "sharpe": gr.oos_sharpe,
                    "pf_base_cost": gr.oos_pf_base_cost,
                    "pf_2x_stress": gr.oos_pf_2x_stress,
                    "max_dd_pct": gr.oos_max_dd_pct,
                    "dsr_prob": gr.dsr_prob,
                    "pbo_cscv": gr.pbo_cscv,
                    "wrc_pvalue": gr.wrc_pvalue,
                    "newey_west_pvalue": gr.newey_west_pvalue,
                    "bh_fdr_qvalue": gr.bh_fdr_qvalue,
                },
                "artifacts": arts,
            }
        )
        next_sa_idx += 1

    final_sleeves = promoted_new
    lb_path = results_dir / "leaderboard.json"
    if merge_leaderboard and lb_path.exists():
        try:
            existing = json.loads(lb_path.read_text(encoding="utf-8")).get("promoted_sleeves", [])
            seen = {(s["alpha_id"], s["timeframe"]) for s in existing}
            merged = list(existing)
            for s in promoted_new:
                if (s["alpha_id"], s["timeframe"]) not in seen and len(merged) < 4:
                    sa_n = 6 + len(merged)
                    s["sa_id"] = f"SA_0{sa_n}"
                    s["magic"] = 1015 + sa_n
                    merged.append(s)
                    seen.add((s["alpha_id"], s["timeframe"]))
            final_sleeves = merged
        except Exception:
            final_sleeves = promoted_new

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev_t) / (1024 * 1024)) if dev_t.type == "cuda" else 0.0
    )
    elapsed_sec = time.perf_counter() - t0

    if export_artifacts:
        export_leaderboard_atomic(
            promoted_sleeves=final_sleeves,
            data_window={
                "symbol": "BTCUSDT",
                "start_utc": "2025-12-01T00:00:00Z",
                "end_utc": "2026-12-09T23:59:00Z",
                "contiguous_1m_bars": 538_533,
            },
            factory_snapshot_id=f"PHASE_25_GPU_RESEARCH_{timeframe.upper()}",
            leaderboard_path=lb_path,
        )

    audit_payload = {
        "timeframe": timeframe,
        "device": use_dev,
        "n_bars": T,
        "n_folds": len(folds),
        "n_trials_effective": n_trials_effective,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "promoted_count_this_tf": len(promoted_new),
        "total_promoted_in_leaderboard": len(final_sleeves),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidates": [g.to_dict() for g in gate_results],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    audit_path = results_dir / f"research_audit_{timeframe}.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    return audit_payload
