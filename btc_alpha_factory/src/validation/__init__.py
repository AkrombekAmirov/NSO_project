"""Layer 3C: Hard OOS Statistical Overfitting Gates & Atomic Artifact Contract."""

from .artifact_exporter import (
    DEFAULT_LEADERBOARD_PATH,
    DEFAULT_RESULTS_DIR,
    export_leaderboard_atomic,
    validate_artifact_contract,
)
from .gates import (
    BARS_PER_YEAR_BY_TF,
    MIN_OOS_TRADES_BY_TF,
    GateEvaluationResult,
    compute_psi_reference_bins,
    evaluate_candidate_gates,
    evaluate_batch_with_fdr,
)

__all__ = [
    "DEFAULT_LEADERBOARD_PATH",
    "DEFAULT_RESULTS_DIR",
    "export_leaderboard_atomic",
    "validate_artifact_contract",
    "BARS_PER_YEAR_BY_TF",
    "MIN_OOS_TRADES_BY_TF",
    "GateEvaluationResult",
    "compute_psi_reference_bins",
    "evaluate_candidate_gates",
    "evaluate_batch_with_fdr",
]
