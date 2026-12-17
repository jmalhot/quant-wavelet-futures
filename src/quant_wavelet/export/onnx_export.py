"""Production ONNX export with zipmap=False flat probability tensors for C#/.NET Quantower."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnx
import onnxmltools
import onnxruntime as ort
import pandas as pd
from onnxmltools.convert.common.data_types import FloatTensorType

from quant_wavelet.config import ConfluenceConfig, WaveletConfig


@dataclass(frozen=True)
class OnnxVerificationReport:
    """Numerical parity and single-bar latency benchmark for the exported ONNX graph."""

    onnx_path: str
    opset_version: int
    n_features: int
    n_samples_verified: int
    max_abs_prob_diff: float
    mean_abs_prob_diff: float
    label_agreement_pct: float
    latency_median_us: float
    latency_p95_us: float
    latency_p99_us: float
    parity_tolerance: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def export_lgbm_to_onnx(
    model: lgb.LGBMClassifier,
    X_verify: pd.DataFrame,
    output_dir: str | Path = "artifacts",
    model_filename: str = "futures_wavelet_lgbm.onnx",
    wavelet_cfg: WaveletConfig | None = None,
    confluence_cfg: ConfluenceConfig | None = None,
    parity_tolerance: float = 1e-5,
    n_golden_vectors: int = 10,
) -> OnnxVerificationReport:
    """Export LightGBM to ONNX (``zipmap=False``), verify exact ORT parity, and emit C# contracts.

    Setting ``zipmap=False`` is critical for C#/.NET ``Microsoft.ML.OnnxRuntime`` consumption:
    instead of emitting a ``Sequence<Map<Int64, Float>>`` (awkward to unpack in C#), the graph
    outputs a contiguous ``float32[batch, 2]`` probability tensor directly readable as a ``Span<float>``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / model_filename

    feature_names = list(X_verify.columns)
    n_features = len(feature_names)
    X_f32 = np.ascontiguousarray(X_verify.to_numpy(dtype=np.float32))

    # Convert LightGBM -> ONNX with flat probability tensor output (zipmap=False)
    initial_types = [("features", FloatTensorType([None, n_features]))]
    onnx_model = onnxmltools.convert_lightgbm(
        model,
        initial_types=initial_types,
        target_opset=15,
        zipmap=False,
    )
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(onnx_path))

    # Run Python LightGBM vs ONNX Runtime numerical parity check
    py_probs = model.predict_proba(X_f32).astype(np.float64)
    py_labels = np.argmax(py_probs, axis=1)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    ort_out = session.run(output_names, {input_name: X_f32})
    ort_labels = np.asarray(ort_out[0]).ravel()
    ort_probs = np.asarray(ort_out[1], dtype=np.float64)

    abs_diff = np.abs(py_probs - ort_probs)
    max_diff = float(np.max(abs_diff))
    mean_diff = float(np.mean(abs_diff))
    label_agree = float(np.mean(py_labels == ort_labels) * 100.0)

    # Micro-benchmark single-bar live inference latency (simulating Quantower OnBarClose)
    single_bar = X_f32[:1]
    for _ in range(50):  # warm-up
        session.run(output_names, {input_name: single_bar})

    latencies_us: list[float] = []
    for i in range(500):
        row = X_f32[i % len(X_f32) : (i % len(X_f32)) + 1]
        t0 = time.perf_counter_ns()
        session.run(output_names, {input_name: row})
        t1 = time.perf_counter_ns()
        latencies_us.append((t1 - t0) / 1000.0)

    lat_arr = np.asarray(latencies_us, dtype=np.float64)
    try:
        display_onnx_path = str(onnx_path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        display_onnx_path = onnx_path.name
    report = OnnxVerificationReport(
        onnx_path=display_onnx_path,
        opset_version=15,
        n_features=n_features,
        n_samples_verified=int(len(X_f32)),
        max_abs_prob_diff=max_diff,
        mean_abs_prob_diff=mean_diff,
        label_agreement_pct=label_agree,
        latency_median_us=float(np.median(lat_arr)),
        latency_p95_us=float(np.percentile(lat_arr, 95)),
        latency_p99_us=float(np.percentile(lat_arr, 99)),
        parity_tolerance=parity_tolerance,
        passed=bool(max_diff <= parity_tolerance and label_agree >= 99.9),
    )

    # Emit C#/.NET Quantower Model Contract
    w_cfg = wavelet_cfg or WaveletConfig()
    c_cfg = confluence_cfg or ConfluenceConfig()
    contract = {
        "model_file": model_filename,
        "onnx_opset": 15,
        "input_tensor": {
            "name": input_name,
            "dtype": "float32",
            "shape": ["batch_size", n_features],
        },
        "output_tensors": {
            "label_tensor_name": output_names[0],
            "probabilities_tensor_name": output_names[1],
            "probabilities_shape": ["batch_size", 2],
            "class_index_mapping": {
                "0": "filter_out / skip primary signal (0)",
                "1": "approve primary wavelet signal (1)",
            },
            "zipmap_disabled": True,
        },
        "feature_order": feature_names,
        "feature_clipping": {"min": -15.0, "max": 15.0},
        "wavelet_preprocessing": {
            "wavelet": w_cfg.wavelet,
            "level": w_cfg.level,
            "window_size": w_cfg.window_size,
            "mode": w_cfg.mode,
            "threshold_rule": w_cfg.threshold_rule,
            "threshold_mode": w_cfg.threshold_mode,
            "cwt_wavelet": w_cfg.cwt_wavelet,
            "cwt_scales": list(w_cfg.cwt_scales),
            "precision_guidance": "Compute DWT/IDWT in IEEE-754 double (float64); cast final normalized feature vector to float32 before ONNX inference.",
        },
        "confluence_weights": asdict(c_cfg),
        "verification": report.to_dict(),
    }
    (out_dir / "model_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")

    # Emit Golden Test Vectors for C#/.NET unit parity testing
    n_vec = min(n_golden_vectors, len(X_f32))
    sample_idx = np.linspace(0, len(X_f32) - 1, num=n_vec, dtype=int)
    golden = {
        "tolerance_max_abs_diff": parity_tolerance,
        "feature_order": feature_names,
        "vectors": [
            {
                "timestamp": str(X_verify.index[i]),
                "features_float32": [float(v) for v in X_f32[i]],
                "expected_prob_short": float(ort_probs[i, 0]),
                "expected_prob_long": float(ort_probs[i, 1]),
                "expected_label": int(ort_labels[i]),
            }
            for i in sample_idx
        ],
    }
    (out_dir / "golden_vectors.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")

    return report
