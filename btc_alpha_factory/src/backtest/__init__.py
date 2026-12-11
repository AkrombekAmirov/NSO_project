"""Layer 3A: Realistic Cost/Impact Model, Purged WFA & GPU Vectorized Triple-Barrier Backtester."""

from .cost_model import BinanceCostConfig, compute_round_turn_cost_tensor
from .gpu_triple_barrier import (
    EXIT_GAP,
    EXIT_NONE,
    EXIT_SL,
    EXIT_TIME,
    EXIT_TP,
    TripleBarrierBatchResult,
    compute_causal_bar_sigma,
    evaluate_triple_barrier_batch,
    simulate_non_overlapping_portfolio_numba,
)
from .purged_wfa import (
    PurgedWFASplitter,
    WFAFold,
    compute_uniqueness_and_return_weights,
    purge_overlapping_train_events,
)

__all__ = [
    "BinanceCostConfig",
    "compute_round_turn_cost_tensor",
    "EXIT_NONE",
    "EXIT_TP",
    "EXIT_SL",
    "EXIT_TIME",
    "EXIT_GAP",
    "TripleBarrierBatchResult",
    "compute_causal_bar_sigma",
    "evaluate_triple_barrier_batch",
    "simulate_non_overlapping_portfolio_numba",
    "PurgedWFASplitter",
    "WFAFold",
    "compute_uniqueness_and_return_weights",
    "purge_overlapping_train_events",
]
