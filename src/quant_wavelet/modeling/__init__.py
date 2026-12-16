"""Model training, feature ablations, confluence weighting, and futures OOS backtesting."""

from quant_wavelet.modeling.confluence import (
    BacktestSummary,
    compute_confluence_signals,
    run_futures_backtest,
)
from quant_wavelet.modeling.trainer import (
    ModelComparisonRow,
    WalkForwardArtifacts,
    fit_production_model,
    run_feature_ablation,
    run_meta_labeling_validation,
    run_model_comparison,
    run_purged_cv_evaluation,
    run_walk_forward_lgbm,
)

__all__ = [
    "BacktestSummary",
    "ModelComparisonRow",
    "WalkForwardArtifacts",
    "compute_confluence_signals",
    "fit_production_model",
    "run_feature_ablation",
    "run_futures_backtest",
    "run_meta_labeling_validation",
    "run_model_comparison",
    "run_purged_cv_evaluation",
    "run_walk_forward_lgbm",
]
