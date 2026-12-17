# Technical Architecture & Live Code Walkthrough Guide

This reference maps every mathematical and engineering design choice in `quant-wavelet-futures` to exact modules, tests, and talking points for a deep technical code review.

---

## 1. End-to-End Pipeline Architecture

```text
CME Futures Feed (ES=F, NQ=F — Daily & 15m Intraday)
        │
        ▼
[1. Data Hygiene]  src/quant_wavelet/data/
   • OHLCV invariants, UTC/DST normalization, CME RTH/ETH session tagging
   • Panama additive contract-roll back-adjustment (preserves $50/pt ES PnL)
   • Information-driven Volume Bar aggregator (López de Prado Ch. 2)
        │
        ▼
[2. Wavelet Engine]  src/quant_wavelet/wavelets/
   • DWT/IDWT (pywt.wavedec/waverec), MRA additive bands (A4 + D4..D1 == x)
   • Shift-invariant SWT/ISWT (MODWT, norm=True) eliminating dyadic phase jitter
   • Complex Morlet CWT (cmor1.5-1.0) time-frequency scalogram
   • OLS-detrended causal windowing (W=128 -> dwt_max_level=4 with zero boundary aliasing)
   • 57-case IDWT/ISWT numerical integrity & Parseval conservation suite
        │
        ▼
[3. Causal Features & Labeling]  features/builder.py  &  labeling/triple_barrier.py
   • 22 strictly stationary, scale-invariant features (12 wavelet/CWT + 10 tech/S&R/regime)
   • Future-perturbation proof: corrupting bars t > t0 yields 0.0 max delta at t <= t0
   • Dynamic volatility-scaled Triple Barrier labels (±1.5σ, H=10) + exact exit timestamp t1
   • López de Prado Meta-Labeling (primary wavelet pullback side) + sample uniqueness weights
        │
        ▼
[4. Leak-Free Validation & Confluence]  validation/  &  modeling/
   • Purged 5-Fold CV (+2% embargo, 0.548 AUC) & Walk-Forward (8 folds, 0.541 AUC, +0.069 IC)
   • Causal vs. Leaky Wavelet ablation (+0.237 fake AUC inflation exposed)
   • LightGBM vs. XGBoost vs. L2 Logistic + Feature Ablation + ES→NQ zero-shot transfer (0.515 AUC)
   • 4-Pillar Meta-Labeled Confluence + Wavelet Entropy Gate + Cost-Adjusted Futures Backtester
        │
        ▼
[5. Production Handoff]  export/onnx_export.py  &  csharp/QuantowerOnnxInference.cs
   • ONNX Opset 15 with zipmap=False (flat float32[batch, 2] probability tensor)
   • Python ↔ ONNX Runtime parity verified (< 1e-7 abs diff, 100% label agreement)
   • 5.6 µs median single-bar latency + model_contract.json + golden_vectors.json
```

---

## 2. Deep-Dive Engineering Decisions (Common Reviewer Questions)

### Q1: Why use Shift-Invariant SWT (MODWT) instead of decimated DWT for rolling ML features?
- **Problem with decimated DWT:** Standard `pywt.wavedec` downsamples by 2 at each level. When sliding a 128-bar causal window forward by 1 bar (`t → t+1`), even/odd decimation alignment flips across every subband, introducing artificial phase-jitter noise in `wav_denoised_slope` and `wav_residual_z`.
- **Our solution (`wavelets/denoising.py::swt_denoise_window`):** Undecimated Stationary Wavelet Transform (`pywt.swt(..., norm=True)`) is **translation-invariant** and conserves exact Parseval energy across orthogonal bases. We verify both `DWT/IDWT` and `SWT/ISWT` to `< 1e-9` float64 precision.

### Q2: Why OLS linear detrending inside each window instead of endpoint-to-endpoint secant detrending?
- **Subtle bug avoided:** Subtracting the straight line connecting `x[0]` and `x[-1]` forces `detrended[-1] == 0.0` at every single bar, pinning the reconstructed right-edge value to the raw noisy close and suppressing the denoising residual!
- **Our solution (`_ols_detrend`):** Fit an ordinary least-squares linear trend across the 128-bar window before decomposing, then add the OLS baseline back after soft-thresholding. This minimizes boundary jump artifacts while letting the wavelet filter genuinely denoise the current bar `x[-1]`.

### Q3: Why `window_size = 128` for `sym4` at `level = 4`?
- `sym4` has filter length `dec_len = 8`. By PyWavelets' boundary-safety criterion `pywt.dwt_max_level(N, 8)`:
  - `N = 64` supports max level **3** (level 4 causes full-coefficient boundary aliasing).
  - `N = 128` supports exact level **4** (`dwt_max_level(128, 8) == 4`) and is divisible by $2^4 = 16$, so SWT requires zero padding!

### Q4: How do you mathematically guarantee zero look-ahead bias?
Two automated gates run in both `pytest` (`tests/test_leakage_and_features.py`, `tests/test_labeling_and_cv.py`) and `scripts/run_pipeline.py`:
1. **Future-Perturbation Invariance (`run_causal_perturbation_audit`):** Randomly multiplies all OHLCV rows strictly after cutoff $t_0$ by `1.8x–3.5x` and volume by `10x`, rebuilds all 22 features, and asserts `max(|F_base[:t0+1] - F_perturbed[:t0+1]|) == 0.0`.
2. **Temporal Purge & Embargo Proof (`run_purge_overlap_audit`):** Using exact Triple Barrier exit timestamps `t1`, verifies `overlapping_pairs_found == 0` between every training interval `[t0, t1]` and test interval `[t0, t1]` across both `PurgedKFold` and `WalkForwardSplitter`.

### Q5: Why `zipmap=False` during LightGBM → ONNX conversion, and how do you prevent Python/C# drift?
- By default, `onnxmltools` wraps tree-classifier probabilities in an ONNX `ZipMap` operator (`Sequence<Map<Int64, Float>>`), which is slow and awkward to unpack in C# `Microsoft.ML.OnnxRuntime`.
- Passing `zipmap=False` emits a contiguous `float32[batch, 2]` tensor readable in C# via `AsTensor<float>()` in **~7 µs/bar**.
- **Parity Contract:** `export_lgbm_to_onnx()` writes `model_contract.json` (ordered feature list, clipping bounds `[-15, 15]`, wavelet params, confluence weights) and `golden_vectors.json`. On Quantower startup (`Strategy.OnRun()`), `QuantowerWaveletModel.VerifyGoldenVectorsOrThrow()` asserts C# ONNX Runtime matches Python outputs within `1e-5` before allowing live order routing.
- **Float64 vs Float32 Rule:** Always compute DWT/SWT/IDWT in IEEE-754 `double` (`float64`) inside C#, casting *only* the final normalized 36-element feature vector to `float32` right before ONNX inference.

### Q6: Why Panama additive back-adjustment for ES/NQ futures rolls?
- Ratio back-adjustment distorts historical point spreads and tick sizes (`$12.50/tick`, `$50/pt` on ES). Additive Panama back-adjustment preserves exact dollar PnL per point while removing synthetic roll-date price gaps from returns and wavelet decompositions.
