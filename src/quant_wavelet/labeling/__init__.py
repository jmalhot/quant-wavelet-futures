"""Financial ML data labeling: Triple Barrier Method, Meta-Labeling, and sample uniqueness."""

from quant_wavelet.labeling.triple_barrier import (
    apply_meta_labeling,
    apply_triple_barrier,
    compute_sample_uniqueness,
    estimate_daily_volatility,
)

__all__ = [
    "apply_meta_labeling",
    "apply_triple_barrier",
    "compute_sample_uniqueness",
    "estimate_daily_volatility",
]
