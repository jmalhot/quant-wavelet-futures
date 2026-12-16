"""Tests for ONNX export, flat zipmap=False output tensors, and Python<->ORT numerical parity."""

from __future__ import annotations

import json
from pathlib import Path

from quant_wavelet.config import TripleBarrierConfig, WaveletConfig
from quant_wavelet.data import generate_synthetic_futures, preprocess_futures_ohlcv
from quant_wavelet.export import export_lgbm_to_onnx
from quant_wavelet.features import build_feature_matrix
from quant_wavelet.labeling import apply_triple_barrier
from quant_wavelet.modeling import fit_production_model
from quant_wavelet.modeling.trainer import prepare_modeling_dataset


def test_onnx_export_and_numerical_parity(tmp_path: Path) -> None:
    raw = generate_synthetic_futures(n_bars=380, freq="1D", seed=55, inject_rolls=False)
    df, _ = preprocess_futures_ohlcv(raw, adjust_rolls=False)
    feat_out = build_feature_matrix(df, wavelet_cfg=WaveletConfig())
    barriers = apply_triple_barrier(
        df["close"], df["high"], df["low"], cfg=TripleBarrierConfig(max_holding_bars=6)
    )
    X, y, _, _, sw = prepare_modeling_dataset(feat_out.features, barriers, df.index)

    model = fit_production_model(X, y, sw, random_seed=42)
    report = export_lgbm_to_onnx(
        model=model,
        X_verify=X.tail(60),
        output_dir=tmp_path,
        parity_tolerance=1e-5,
    )

    assert report.passed, f"ONNX parity failed: {report}"
    assert report.max_abs_prob_diff < 1e-5
    assert report.label_agreement_pct == 100.0
    assert (tmp_path / "futures_wavelet_lgbm.onnx").exists()

    contract = json.loads((tmp_path / "model_contract.json").read_text(encoding="utf-8"))
    assert contract["output_tensors"]["zipmap_disabled"] is True
    assert contract["feature_order"] == list(X.columns)

    golden = json.loads((tmp_path / "golden_vectors.json").read_text(encoding="utf-8"))
    assert len(golden["vectors"]) == 10
