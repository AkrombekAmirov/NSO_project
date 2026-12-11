"""Layer 2: Strictly Causal 4-State Online Microstructure Regime HMM."""

from .online_hmm import (
    CANONICAL_G_MATRIX,
    STATE_NAMES,
    OnlineMicrostructureHMM,
    build_regime_observations,
)

__all__ = [
    "CANONICAL_G_MATRIX",
    "STATE_NAMES",
    "OnlineMicrostructureHMM",
    "build_regime_observations",
]
