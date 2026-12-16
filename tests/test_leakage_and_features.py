"""Tests proving zero look-ahead bias across all 36 features & futures preprocessing."""

from __future__ import annotations

import numpy as np

from quant_wavelet.config import WaveletConfig
from quant_wavelet.data import (
    build_volume_bars,
    generate_synthetic_futures,
    preprocess_futures_ohlcv,
)
from quant_wavelet.features import build_feature_matrix, get_ordered_feature_names
from quant_wavelet.validation import run_causal_perturbation_audit


def test_zero_lookahead_perturbation_invariance() -> None:
    raw = generate_synthetic_futures(n_bars=260, freq="1D", seed=11, inject_rolls=False)
    df, _ = preprocess_futures_ohlcv(raw, adjust_rolls=False)
    audit = run_causal_perturbation_audit(df, wavelet_cfg=WaveletConfig(), cutoff_pos=180)
    assert audit.passed, f"Feature pipeline leaked future data! {audit}"
    assert audit.max_abs_delta_before_cutoff == 0.0
    assert audit.n_features_checked == len(get_ordered_feature_names())


def test_feature_schema_and_bounds() -> None:
    raw = generate_synthetic_futures(n_bars=280, freq="1D", seed=19, inject_rolls=False)
    df, _ = preprocess_futures_ohlcv(raw, adjust_rolls=False)
    out = build_feature_matrix(df, wavelet_cfg=WaveletConfig())

    expected_cols = get_ordered_feature_names()
    assert list(out.features.columns) == expected_cols
    clean = out.features.dropna()
    assert len(clean) > 100
    assert np.all(np.isfinite(clean.to_numpy(dtype=np.float32)))
    assert float(clean.to_numpy().max()) <= 15.0
    assert float(clean.to_numpy().min()) >= -15.0


def test_futures_session_tagging_and_volume_bars() -> None:
    intraday = generate_synthetic_futures(n_bars=300, freq="15min", seed=5, inject_rolls=False)
    df, _ = preprocess_futures_ohlcv(intraday, adjust_rolls=False)
    assert "is_rth" in df.columns
    assert set(df["is_rth"].unique()).issubset({0, 1})

    vol_thresh = float(df["volume"].median() * 4.0)
    vbars = build_volume_bars(df, volume_threshold=vol_thresh)
    assert len(vbars) > 10
    assert (vbars["high"] >= vbars["low"]).all()
    assert (vbars["volume"] >= vol_thresh).all()
