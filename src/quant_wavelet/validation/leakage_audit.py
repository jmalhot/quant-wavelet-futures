"""Automated look-ahead bias and data-leakage verification suite."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from quant_wavelet.config import WaveletConfig
from quant_wavelet.features.builder import build_feature_matrix
from quant_wavelet.validation.cv import FoldSplit
from quant_wavelet.wavelets.denoising import non_causal_wavelet_denoise


@dataclass(frozen=True)
class CausalAuditResult:
    """Result of future-perturbation invariance test on the full feature pipeline."""

    cutoff_index: int
    cutoff_timestamp: str
    n_features_checked: int
    max_abs_delta_before_cutoff: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PurgeAuditResult:
    """Verification that zero train/test label intervals overlap across all CV folds."""

    splitter_name: str
    n_folds: int
    overlapping_pairs_found: int
    total_purged_samples: int
    total_embargoed_samples: int
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LeakyAblationResult:
    """Empirical demonstration of how non-causal full-series wavelets inflate OOS metrics."""

    causal_wavelet_auc: float
    non_causal_leaky_wavelet_auc: float
    artificial_auc_inflation: float
    leakage_detected: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_causal_perturbation_audit(
    df: pd.DataFrame,
    wavelet_cfg: WaveletConfig | None = None,
    cutoff_pos: int | None = None,
) -> CausalAuditResult:
    """Prove bit-exact causality by severely corrupting all bars strictly after ``cutoff_pos``.

    If ANY feature at ``t <= cutoff_pos`` uses future information (centered rolling windows,
    full-series wavelet transforms, global scalers), its value will change when bars
    ``t > cutoff_pos`` are perturbed. Passing requires ``max_abs_delta == 0.0``.
    """
    n = len(df)
    if n < 120:
        raise ValueError("Need at least 120 bars for causal perturbation audit.")
    cut = cutoff_pos if cutoff_pos is not None else int(n * 0.7)

    baseline = build_feature_matrix(df, wavelet_cfg=wavelet_cfg).features

    perturbed_df = df.copy()
    rng = np.random.default_rng(999)
    shock = rng.uniform(1.8, 3.5, size=n - cut - 1)
    for col in ("open", "high", "low", "close"):
        perturbed_df.iloc[cut + 1 :, perturbed_df.columns.get_loc(col)] = (
            perturbed_df[col].iloc[cut + 1 :].to_numpy(dtype=np.float64) * shock
        )
    perturbed_df.iloc[cut + 1 :, perturbed_df.columns.get_loc("volume")] *= 10.0

    perturbed = build_feature_matrix(perturbed_df, wavelet_cfg=wavelet_cfg).features

    lhs = baseline.iloc[: cut + 1]
    rhs = perturbed.iloc[: cut + 1]

    # Verify NaN masks match identically and finite values have 0.0 difference
    nan_mismatch = bool((lhs.isna() != rhs.isna()).any().any())
    diff = (lhs.fillna(0.0) - rhs.fillna(0.0)).abs().to_numpy(dtype=np.float64)
    max_delta = float(np.max(diff)) if not nan_mismatch else float("inf")

    return CausalAuditResult(
        cutoff_index=cut,
        cutoff_timestamp=str(df.index[cut]),
        n_features_checked=baseline.shape[1],
        max_abs_delta_before_cutoff=max_delta,
        passed=bool(max_delta == 0.0 and not nan_mismatch),
    )


def run_purge_overlap_audit(
    index: pd.DatetimeIndex,
    t1: pd.Series,
    splits: list[FoldSplit],
    splitter_name: str,
) -> PurgeAuditResult:
    """Verify mathematically that no training ``[t0, t1]`` interval intersects any test span."""
    t0_arr = index.to_numpy()
    t1_arr = pd.DatetimeIndex(t1.reindex(index)).to_numpy()

    overlaps = 0
    for sp in splits:
        test_start = t0_arr[sp.test_indices[0]]
        test_max_t1 = np.max(t1_arr[sp.test_indices])
        tr_t0 = t0_arr[sp.train_indices]
        tr_t1 = t1_arr[sp.train_indices]
        overlaps += int(np.sum((tr_t1 >= test_start) & (tr_t0 <= test_max_t1)))

    return PurgeAuditResult(
        splitter_name=splitter_name,
        n_folds=len(splits),
        overlapping_pairs_found=overlaps,
        total_purged_samples=int(sum(s.n_purged for s in splits)),
        total_embargoed_samples=int(sum(s.n_embargoed for s in splits)),
        passed=bool(overlaps == 0),
    )


def run_causal_vs_leaky_wavelet_ablation(
    df: pd.DataFrame,
    causal_features: pd.DataFrame,
    labels: pd.Series,
    t1: pd.Series,
    wavelet_cfg: WaveletConfig | None = None,
) -> LeakyAblationResult:
    """Quantitatively demonstrate why full-series wavelet denoising causes catastrophic leakage.

    Trains an identical LightGBM classifier on a chronological 70/30 split using:
    1) Strictly causal rolling-window wavelet features (our production pipeline), vs.
    2) Non-causal full-series wavelet denoised slope & residual (common rookie mistake).
    """
    cfg = wavelet_cfg or WaveletConfig()
    close = df["close"].astype(np.float64)
    log_px = np.log(close)
    ewm_vol = log_px.diff().ewm(span=20, min_periods=10, adjust=False).std().clip(lower=1e-6)

    # Intentionally leaky full-series wavelet features
    leaky_den = pd.Series(
        non_causal_wavelet_denoise(
            log_px.to_numpy(),
            wavelet=cfg.wavelet,
            level=cfg.level,
            mode=cfg.mode,
            threshold_rule=cfg.threshold_rule,
        ),
        index=df.index,
    )
    leaky_df = pd.DataFrame(
        {
            "leaky_wav_slope_1": leaky_den.diff(1) / ewm_vol,
            "leaky_wav_slope_3": leaky_den.diff(3) / (ewm_vol * np.sqrt(3.0)),
            "leaky_wav_curvature": (leaky_den - 2.0 * leaky_den.shift(1) + leaky_den.shift(2))
            / ewm_vol,
            "leaky_wav_residual_z": (log_px - leaky_den) / ewm_vol,
        },
        index=df.index,
    )

    causal_cols = [
        "wav_denoised_slope_1",
        "wav_denoised_slope_3",
        "wav_denoised_curvature",
        "wav_residual_z",
    ]
    valid_idx = (
        causal_features[causal_cols]
        .dropna()
        .index.intersection(leaky_df.dropna().index)
        .intersection(labels[labels != 0].index)
    )
    y_bin = (labels.loc[valid_idx] > 0).astype(int)
    t1_aligned = t1.loc[valid_idx]

    split_pos = int(len(valid_idx) * 0.70)
    test_start_ts = valid_idx[split_pos]
    train_idx = valid_idx[:split_pos]
    train_idx = train_idx[t1_aligned.loc[train_idx] < test_start_ts]
    test_idx = valid_idx[split_pos:]

    params = dict(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.05,
        num_leaves=7,
        random_state=42,
        verbosity=-1,
    )

    m_causal = lgb.LGBMClassifier(**params)
    m_causal.fit(causal_features.loc[train_idx, causal_cols], y_bin.loc[train_idx])
    auc_causal = float(
        roc_auc_score(
            y_bin.loc[test_idx],
            m_causal.predict_proba(causal_features.loc[test_idx, causal_cols])[:, 1],
        )
    )

    m_leaky = lgb.LGBMClassifier(**params)
    m_leaky.fit(leaky_df.loc[train_idx], y_bin.loc[train_idx])
    auc_leaky = float(
        roc_auc_score(
            y_bin.loc[test_idx],
            m_leaky.predict_proba(leaky_df.loc[test_idx])[:, 1],
        )
    )

    inflation = auc_leaky - auc_causal
    return LeakyAblationResult(
        causal_wavelet_auc=auc_causal,
        non_causal_leaky_wavelet_auc=auc_leaky,
        artificial_auc_inflation=inflation,
        leakage_detected=bool(inflation > 0.03),
    )
