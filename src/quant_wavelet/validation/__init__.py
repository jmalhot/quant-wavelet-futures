"""Leak-free financial cross-validation, look-ahead audits, and market regime diagnostics."""

from quant_wavelet.validation.cv import (
    FoldSplit,
    PurgedKFold,
    WalkForwardSplitter,
)
from quant_wavelet.validation.leakage_audit import (
    CausalAuditResult,
    LeakyAblationResult,
    PurgeAuditResult,
    run_causal_perturbation_audit,
    run_causal_vs_leaky_wavelet_ablation,
    run_purge_overlap_audit,
)
from quant_wavelet.validation.regimes import (
    RegimeMetricRow,
    evaluate_regime_robustness,
)

__all__ = [
    "CausalAuditResult",
    "FoldSplit",
    "LeakyAblationResult",
    "PurgeAuditResult",
    "PurgedKFold",
    "RegimeMetricRow",
    "WalkForwardSplitter",
    "evaluate_regime_robustness",
    "run_causal_perturbation_audit",
    "run_causal_vs_leaky_wavelet_ablation",
    "run_purge_overlap_audit",
]
