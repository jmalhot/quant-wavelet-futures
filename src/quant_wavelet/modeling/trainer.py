"""Walk-forward & Purged-CV training, feature ablations, and meta-labeling for futures ML."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from quant_wavelet.config import ValidationConfig
from quant_wavelet.features.builder import get_ordered_feature_names
from quant_wavelet.labeling.triple_barrier import apply_meta_labeling, compute_sample_uniqueness
from quant_wavelet.validation.cv import FoldSplit, PurgedKFold, WalkForwardSplitter


@dataclass(frozen=True)
class ModelComparisonRow:
    """Out-of-sample benchmark row comparing model families or feature subsets."""

    name: str
    eval_protocol: str
    n_oos_samples: int
    roc_auc: float
    accuracy: float
    f1_macro: float
    brier_score: float
    log_loss_val: float
    information_coeff: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class WalkForwardArtifacts:
    """Complete walk-forward out-of-sample predictions, fold metrics, and feature importances."""

    oos_predictions: pd.DataFrame
    fold_metrics: list[dict[str, object]]
    feature_importance: pd.DataFrame
    splits: list[FoldSplit]
    summary: ModelComparisonRow


def make_regularized_lgbm(random_seed: int = 42) -> lgb.LGBMClassifier:
    """Conservative, shallow-tree LightGBM configured for calibrated probabilities on financial time series."""
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=80,
        learning_rate=0.03,
        num_leaves=6,
        max_depth=3,
        min_child_samples=50,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=2.0,
        reg_lambda=15.0,
        random_state=random_seed,
        n_jobs=1,
        verbosity=-1,
    )


def _compute_metrics(
    name: str,
    protocol: str,
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    realized_ret: np.ndarray,
) -> ModelComparisonRow:
    p_clip = np.clip(prob_pos, 1e-6, 1.0 - 1e-6)
    y_pred = (p_clip >= 0.5).astype(int)
    auc = float(roc_auc_score(y_true, p_clip)) if np.unique(y_true).size == 2 else 0.5
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    brier = float(brier_score_loss(y_true, p_clip))
    ll = float(log_loss(y_true, p_clip, labels=[0, 1]))

    # Rank Information Coefficient (Spearman correlation between predicted edge and realized return)
    s_pred = pd.Series(p_clip)
    s_ret = pd.Series(realized_ret)
    ic = float(s_pred.corr(s_ret, method="spearman")) if len(p_clip) > 5 else 0.0
    if not np.isfinite(ic):
        ic = 0.0

    return ModelComparisonRow(
        name=name,
        eval_protocol=protocol,
        n_oos_samples=int(len(y_true)),
        roc_auc=auc,
        accuracy=acc,
        f1_macro=f1,
        brier_score=brier,
        log_loss_val=ll,
        information_coeff=ic,
    )


def prepare_modeling_dataset(
    features: pd.DataFrame,
    barriers: pd.DataFrame,
    full_index: pd.DatetimeIndex,
    feature_cols: list[str] | None = None,
    use_meta_labeling: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Align clean finite features, Triple Barrier / Meta-Label targets, ``t1``, and uniqueness weights.

    When ``use_meta_labeling=True`` (default, per López de Prado Ch. 3), decouples directional
    side from bet sizing/filtering:
    - Primary side: ``-sign(wav_residual_z)`` (mean-reversion toward causal SWT fair value)
    - Meta-label: ``1`` if ``primary_side * barrier_return > 0``, else ``0``.
    """
    cols = feature_cols or list(features.columns)
    X_clean = features[cols].dropna()

    if use_meta_labeling:
        primary_side = (-np.sign(features["wav_residual_z"])).fillna(0.0)
        meta_df = apply_meta_labeling(barriers, primary_side)
        common_idx = X_clean.index.intersection(meta_df.index)
        X = X_clean.loc[common_idx].astype(np.float32)
        y_bin = meta_df.loc[common_idx, "meta_label"].astype(int)
        t1 = meta_df.loc[common_idx, "t1"]
        realized_ret = meta_df.loc[common_idx, "side_realized_ret"].astype(np.float64)
    else:
        valid_barriers = barriers[barriers["label"] != 0].copy()
        common_idx = X_clean.index.intersection(valid_barriers.index)
        X = X_clean.loc[common_idx].astype(np.float32)
        y_bin = (valid_barriers.loc[common_idx, "label"] > 0).astype(int)
        t1 = valid_barriers.loc[common_idx, "t1"]
        realized_ret = valid_barriers.loc[common_idx, "realized_ret"].astype(np.float64)

    sample_weights = compute_sample_uniqueness(full_index, t1)
    return X, y_bin, t1, realized_ret, sample_weights


def run_walk_forward_lgbm(
    X: pd.DataFrame,
    y_bin: pd.Series,
    t1: pd.Series,
    realized_ret: pd.Series,
    sample_weights: pd.Series,
    val_cfg: ValidationConfig,
    random_seed: int = 42,
    model_name: str = "LightGBM (Full: Wavelet + Tech + S/R + Regime)",
) -> WalkForwardArtifacts:
    """Execute strict chronological Expanding Walk-Forward training & OOS evaluation."""
    splitter = WalkForwardSplitter(
        initial_train_bars=val_cfg.wf_initial_train_bars,
        test_bars=val_cfg.wf_test_bars,
        step_bars=val_cfg.wf_step_bars,
        purge_bars=val_cfg.wf_purge_bars,
    )
    splits = splitter.split(X.index, t1)
    if not splits:
        raise ValueError(
            f"Not enough samples ({len(X)}) for walk-forward config "
            f"(initial_train={val_cfg.wf_initial_train_bars}, test={val_cfg.wf_test_bars})."
        )

    oos_chunks: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, object]] = []
    gain_importances = np.zeros(X.shape[1], dtype=np.float64)

    X_arr = X.to_numpy(dtype=np.float32)
    y_arr = y_bin.to_numpy(dtype=int)
    w_arr = sample_weights.to_numpy(dtype=np.float64)
    r_arr = realized_ret.to_numpy(dtype=np.float64)

    for sp in splits:
        model = make_regularized_lgbm(random_seed=random_seed + sp.fold_id)
        model.fit(
            X_arr[sp.train_indices],
            y_arr[sp.train_indices],
            sample_weight=w_arr[sp.train_indices],
        )
        probs = model.predict_proba(X_arr[sp.test_indices])[:, 1]
        gain = model.booster_.feature_importance(importance_type="gain")
        gain_importances += gain / max(float(np.sum(gain)), 1e-12)

        row_m = _compute_metrics(
            name=f"Fold {sp.fold_id}",
            protocol="Walk-Forward",
            y_true=y_arr[sp.test_indices],
            prob_pos=probs,
            realized_ret=r_arr[sp.test_indices],
        )
        fold_metrics.append(
            {
                "fold_id": sp.fold_id,
                "train_n": int(sp.train_indices.size),
                "test_n": int(sp.test_indices.size),
                "n_purged": sp.n_purged,
                "test_start": sp.test_start,
                "test_end": sp.test_end,
                "roc_auc": row_m.roc_auc,
                "accuracy": row_m.accuracy,
                "brier_score": row_m.brier_score,
                "ic": row_m.information_coeff,
            }
        )

        oos_chunks.append(
            pd.DataFrame(
                {
                    "fold_id": sp.fold_id,
                    "y_bin": y_arr[sp.test_indices],
                    "prob_long": probs,
                    "realized_ret": r_arr[sp.test_indices],
                },
                index=X.index[sp.test_indices],
            )
        )

    oos_df = pd.concat(oos_chunks).sort_index()
    summary = _compute_metrics(
        name=model_name,
        protocol="Expanding Walk-Forward OOS",
        y_true=oos_df["y_bin"].to_numpy(dtype=int),
        prob_pos=oos_df["prob_long"].to_numpy(dtype=np.float64),
        realized_ret=oos_df["realized_ret"].to_numpy(dtype=np.float64),
    )

    imp_df = (
        pd.DataFrame(
            {
                "feature": list(X.columns),
                "mean_normalized_gain": gain_importances / len(splits),
            }
        )
        .sort_values("mean_normalized_gain", ascending=False)
        .reset_index(drop=True)
    )

    return WalkForwardArtifacts(
        oos_predictions=oos_df,
        fold_metrics=fold_metrics,
        feature_importance=imp_df,
        splits=splits,
        summary=summary,
    )


def run_purged_cv_evaluation(
    X: pd.DataFrame,
    y_bin: pd.Series,
    t1: pd.Series,
    realized_ret: pd.Series,
    sample_weights: pd.Series,
    val_cfg: ValidationConfig,
    random_seed: int = 42,
) -> tuple[ModelComparisonRow, list[FoldSplit]]:
    """Evaluate LightGBM under López de Prado Purged K-Fold CV with post-test Embargo."""
    pkf = PurgedKFold(n_splits=val_cfg.n_purged_splits, embargo_pct=val_cfg.embargo_pct)
    splits = pkf.split(X.index, t1)

    X_arr = X.to_numpy(dtype=np.float32)
    y_arr = y_bin.to_numpy(dtype=int)
    w_arr = sample_weights.to_numpy(dtype=np.float64)
    r_arr = realized_ret.to_numpy(dtype=np.float64)

    oof_y: list[np.ndarray] = []
    oof_p: list[np.ndarray] = []
    oof_r: list[np.ndarray] = []

    for sp in splits:
        model = make_regularized_lgbm(random_seed=random_seed + sp.fold_id)
        model.fit(
            X_arr[sp.train_indices],
            y_arr[sp.train_indices],
            sample_weight=w_arr[sp.train_indices],
        )
        probs = model.predict_proba(X_arr[sp.test_indices])[:, 1]
        oof_y.append(y_arr[sp.test_indices])
        oof_p.append(probs)
        oof_r.append(r_arr[sp.test_indices])

    summary = _compute_metrics(
        name="LightGBM (Purged 5-Fold + 2% Embargo)",
        protocol="Purged K-Fold CV",
        y_true=np.concatenate(oof_y),
        prob_pos=np.concatenate(oof_p),
        realized_ret=np.concatenate(oof_r),
    )
    return summary, splits


def run_model_comparison(
    X: pd.DataFrame,
    y_bin: pd.Series,
    t1: pd.Series,
    realized_ret: pd.Series,
    sample_weights: pd.Series,
    val_cfg: ValidationConfig,
    random_seed: int = 42,
) -> list[ModelComparisonRow]:
    """Compare LightGBM, XGBoost, and Regularized Logistic Regression on identical WF splits."""
    splitter = WalkForwardSplitter(
        initial_train_bars=val_cfg.wf_initial_train_bars,
        test_bars=val_cfg.wf_test_bars,
        step_bars=val_cfg.wf_step_bars,
        purge_bars=val_cfg.wf_purge_bars,
    )
    splits = splitter.split(X.index, t1)

    X_arr = X.to_numpy(dtype=np.float32)
    y_arr = y_bin.to_numpy(dtype=int)
    w_arr = sample_weights.to_numpy(dtype=np.float64)
    r_arr = realized_ret.to_numpy(dtype=np.float64)

    builders = {
        "LightGBM (Primary Meta-Model)": lambda seed: make_regularized_lgbm(seed),
        "XGBoost (Benchmark)": lambda seed: xgb.XGBClassifier(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=35,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_alpha=2.0,
            reg_lambda=15.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ),
        "LogisticRegression (L2 Baseline)": lambda seed: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        ),
    }

    rows: list[ModelComparisonRow] = []
    for label, builder in builders.items():
        all_y, all_p, all_r = [], [], []
        for sp in splits:
            model = builder(random_seed + sp.fold_id)
            if isinstance(model, Pipeline):
                model.fit(
                    X_arr[sp.train_indices],
                    y_arr[sp.train_indices],
                    clf__sample_weight=w_arr[sp.train_indices],
                )
            else:
                model.fit(
                    X_arr[sp.train_indices],
                    y_arr[sp.train_indices],
                    sample_weight=w_arr[sp.train_indices],
                )
            probs = model.predict_proba(X_arr[sp.test_indices])[:, 1]
            all_y.append(y_arr[sp.test_indices])
            all_p.append(probs)
            all_r.append(r_arr[sp.test_indices])

        rows.append(
            _compute_metrics(
                name=label,
                protocol="Expanding Walk-Forward OOS",
                y_true=np.concatenate(all_y),
                prob_pos=np.concatenate(all_p),
                realized_ret=np.concatenate(all_r),
            )
        )
    return rows


def run_feature_ablation(
    features: pd.DataFrame,
    barriers: pd.DataFrame,
    full_index: pd.DatetimeIndex,
    val_cfg: ValidationConfig,
    random_seed: int = 42,
) -> list[ModelComparisonRow]:
    """Ablate Wavelet-only vs Technical+S/R-only vs Full Combined features on Walk-Forward OOS."""
    subsets: list[tuple[str, tuple[str, ...]]] = [
        ("Wavelet-Only Features (12)", ("wavelet",)),
        ("Technical + S/R + Regime Only (10)", ("technical", "sr", "regime")),
        ("Full Combined: Wavelet + Tech + S/R + Regime (22)", ("wavelet", "technical", "sr", "regime")),
    ]
    rows: list[ModelComparisonRow] = []
    for label, grps in subsets:
        cols = get_ordered_feature_names(grps)
        X, y_bin, t1, r_ret, sw = prepare_modeling_dataset(
            features, barriers, full_index, feature_cols=cols
        )
        wf = run_walk_forward_lgbm(
            X, y_bin, t1, r_ret, sw, val_cfg=val_cfg, random_seed=random_seed, model_name=label
        )
        rows.append(wf.summary)
    return rows


def run_meta_labeling_validation(
    features: pd.DataFrame,
    barriers: pd.DataFrame,
    full_index: pd.DatetimeIndex,
    val_cfg: ValidationConfig,
    random_seed: int = 42,
) -> ModelComparisonRow:
    """Validate a López de Prado Meta-Labeling classifier over the causal SWT pullback primary signal."""
    cols = get_ordered_feature_names()
    X, y_meta, t1, side_ret, sw = prepare_modeling_dataset(
        features, barriers, full_index, feature_cols=cols, use_meta_labeling=True
    )
    wf = run_walk_forward_lgbm(
        X,
        y_meta,
        t1,
        side_ret,
        sw,
        val_cfg=val_cfg,
        random_seed=random_seed,
        model_name="Meta-Labeling Filter (Wavelet Pullback Side)",
    )
    return wf.summary


def fit_production_model(
    X: pd.DataFrame,
    y_bin: pd.Series,
    sample_weights: pd.Series,
    random_seed: int = 42,
) -> lgb.LGBMClassifier:
    """Fit final regularized LightGBM artifact on clean float32 inputs for ONNX export."""
    model = make_regularized_lgbm(random_seed=random_seed)
    model.fit(
        X.to_numpy(dtype=np.float32),
        y_bin.to_numpy(dtype=int),
        sample_weight=sample_weights.to_numpy(dtype=np.float64),
    )
    return model
