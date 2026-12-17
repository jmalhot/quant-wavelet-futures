# Quant ML & Wavelet Signal Processing Engine for Futures Trading Systems

[![CI](https://github.com/jmalhot/quant-wavelet-futures/actions/workflows/ci.yml/badge.svg)](https://github.com/jmalhot/quant-wavelet-futures/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Opset%2015%20%7C%20C%23%2F.NET-005CED?logo=onnx&logoColor=white)](artifacts/model_contract.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-3FB950.svg)](LICENSE)

An institutional-grade **Quantitative Machine Learning & Multi-Resolution Wavelet Signal Processing** pipeline built on real CME Equity Index Futures (`ES=F` daily 2018–2026, `ES=F` 15-minute intraday, and `NQ=F` cross-instrument validation), engineered for seamless production handoff into a **C#/.NET Quantower** automated trading system via **ONNX Runtime**.

---

## Executive Highlights & Verified Metrics

| Engineering Dimension | Implementation | Verified Result |
| :--- | :--- | :--- |
| **Wavelet Round-Trip Integrity** | 57-case DWT/IDWT & SWT/ISWT matrix (`haar`, `db4`, `sym4`, `coif2`, `bior3.3`; lengths `{64, 127, 256, 509}`) | **57 / 57 PASS** — worst float64 $L_\infty = \mathbf{8.59 \times 10^{-10}}$ (Parseval verified) |
| **Zero Look-Ahead Proof** | Automated future-perturbation invariance test (corrupting all OHLCV bars $t > t_0$) | **PASS** — **`0.0`** max delta across all **22** stationary causal features for $t \le t_0$ |
| **Non-Causal Wavelet Trap Audit** | Causal rolling-window SWT/DWT vs. naive full-series wavelet denoising | Exposes **`+0.2374` fake AUC inflation** (`0.729` leaky vs. `0.492` raw causal) |
| **Financial ML Labeling** | López de Prado **Triple Barrier Method** ($\pm 1.5\sigma$, $H=10$) + **Meta-Labeling** + sample uniqueness weights | **2,244** labeled events with exact exit timestamp `t1` tracking |
| **Leak-Free Out-of-Sample CV** | **Purged 5-Fold CV (+2% embargo)** & **8-Fold Expanding Walk-Forward** | **Purged AUC `0.5484`**, **Walk-Forward AUC `0.5413`**, **Acc `54.47%`**, **IC `+0.0693`** (**0** label overlaps) |
| **Feature Ablation & Cross-Asset** | Wavelet-Only vs. Tech/S&R-Only vs. Combined + Zero-Shot `ES=F → NQ=F` transfer | Monotonic gain (**`0.5306` → `0.5397` → `0.5413`**); **7 of top 12** features are Wavelet/CWT; **`NQ=F` OOS AUC `0.5151`** |
| **Confluence Futures Backtest** | Meta-Labeled 4-pillar score (ML + Wavelet + Tech + S/R) + Shannon Entropy Gate + 1-bar lag + slippage/commissions | **+19.64% OOS return**, **Sharpe `0.41`**, **-11.11% MaxDD**, **PF `1.19`** (**20.1%** market exposure) |
| **C#/.NET ONNX Handoff** | `onnxmltools` Opset 15 (`zipmap=False` flat `float32[batch, 2]`) + `QuantowerOnnxInference.cs` | **PASS** — `8.77e-08` max abs diff, **100.0%** label parity, **5.6 µs** median latency |
| **Automated Verification** | `pytest` unit + property + numerical parity test suite + GitHub Actions CI | **64 / 64 tests PASS** |

---

## Visual Showcase

### 1. Causal Shift-Invariant Wavelet Denoising, MRA Decomposition & Complex Morlet CWT Scalogram
Decomposes `ES=F` into additive time-domain frequency bands ($A_4$ macro trend, $D_4/D_3$ swing cycles, $D_2/D_1$ microstructure noise) alongside a Complex Morlet (`cmor1.5-1.0`) time-frequency power scalogram. All ML features are computed strictly causally over trailing 128-bar windows using OLS-detrended shift-invariant **SWT (MODWT)**.

![Wavelet MRA Denoising and CWT Scalogram](docs/images/wavelet_mra_denoising.png)

### 2. IDWT & ISWT Round-Trip Numerical Integrity & Wavelet Family Selection
Verifies exact signal reconstruction across orthogonal & biorthogonal families, boundary modes (`symmetric`, `periodization`), and even/odd/prime lengths—plus benchmarks SNR, roughness reduction, and causal edge lag correlation to justify selecting `sym4` at $L=4, W=128$. See full audit matrix in [`docs/IDWT_VERIFICATION_REPORT.md`](docs/IDWT_VERIFICATION_REPORT.md).

![IDWT Round-Trip Integrity and Family Benchmark](docs/images/idwt_roundtrip_integrity.png)

### 3. Dynamic Volatility-Scaled Triple Barrier Method Labeling
Constructs path-dependent profit-take ($+1.5\sigma$), stop-loss ($-1.5\sigma$), and vertical timeout ($H=10$) barriers with intrabar High/Low touch checks, exact `t1` resolution timestamps (enabling mathematical purging), and concurrent sample uniqueness weights.

![Triple Barrier Method Labeling on ES=F](docs/images/triple_barrier_labels.png)

### 4. Out-of-Sample Walk-Forward Equity, Leakage Trap Audit, Feature Importance & Regime Robustness
Demonstrates: (1) cost- and slippage-adjusted strictly OOS Meta-Labeled confluence equity across 2021–2026 (`+19.64%`, `-11.1%` MaxDD, `1.19` PF); (2) honest Purged CV (`0.548`) & Walk-Forward (`0.541`) vs. the naive non-causal wavelet leakage trap (`0.729`); (3) **7 of the Top 12 features** driven by causal SWT/CWT signals (`wav_residual_z` #1, `cwt_low_to_high_power` #2, `wav_noise_to_vol_ratio`, `wav_shannon_entropy`, `wav_denoised_slope_3`, `wav_low_to_high_energy`, `wav_energy_d4`); and (4) **above-50% OOS ROC-AUC and accuracy across all 6 Volatility & Trend market regimes**.

![Walk-Forward OOS Validation, Leakage Audit, and Regime Robustness](docs/images/oos_validation_and_regimes.png)

---

## Requirement-to-Code Traceability Matrix

| Competency Area | Exact Implementation Files |
| :--- | :--- |
| **Futures Data Hygiene** (Panama roll back-adjustment, CME RTH/ETH sessions, Volume Bars) | [`src/quant_wavelet/data/loader.py`](src/quant_wavelet/data/loader.py), [`src/quant_wavelet/data/preprocessing.py`](src/quant_wavelet/data/preprocessing.py) |
| **DWT, SWT/MODWT, CWT & MRA Decomposition** | [`src/quant_wavelet/wavelets/transforms.py`](src/quant_wavelet/wavelets/transforms.py) |
| **Strictly Causal Denoising & Wavelet Family/Level Selection** (VisuShrink, BayesShrink, SureShrink) | [`src/quant_wavelet/wavelets/denoising.py`](src/quant_wavelet/wavelets/denoising.py) |
| **IDWT / ISWT Round-Trip Integrity & Error Tolerance Docs** | [`src/quant_wavelet/wavelets/verification.py`](src/quant_wavelet/wavelets/verification.py), [`docs/IDWT_VERIFICATION_REPORT.md`](docs/IDWT_VERIFICATION_REPORT.md) |
| **Scale-Invariant Causal Feature Engineering** (22 stationary features across 4 groups) | [`src/quant_wavelet/features/builder.py`](src/quant_wavelet/features/builder.py) |
| **Triple Barrier Method, Meta-Labeling & Sample Uniqueness** | [`src/quant_wavelet/labeling/triple_barrier.py`](src/quant_wavelet/labeling/triple_barrier.py) |
| **Purged K-Fold (+Embargo), Walk-Forward CV, Leakage & Regime Audits** | [`src/quant_wavelet/validation/cv.py`](src/quant_wavelet/validation/cv.py), [`src/quant_wavelet/validation/leakage_audit.py`](src/quant_wavelet/validation/leakage_audit.py), [`src/quant_wavelet/validation/regimes.py`](src/quant_wavelet/validation/regimes.py) |
| **Model Training, Ablations & 4-Pillar Confluence Strategy** | [`src/quant_wavelet/modeling/trainer.py`](src/quant_wavelet/modeling/trainer.py), [`src/quant_wavelet/modeling/confluence.py`](src/quant_wavelet/modeling/confluence.py) |
| **ONNX Export (`zipmap=False`), Parity Check & C#/.NET Quantower Wrapper** | [`src/quant_wavelet/export/onnx_export.py`](src/quant_wavelet/export/onnx_export.py), [`csharp/QuantowerOnnxInference.cs`](csharp/QuantowerOnnxInference.cs), [`artifacts/model_contract.json`](artifacts/model_contract.json), [`artifacts/golden_vectors.json`](artifacts/golden_vectors.json) |
| **Non-Technical Founder Summary & Live Walkthrough Guide** | [`docs/EXECUTIVE_SUMMARY.md`](docs/EXECUTIVE_SUMMARY.md), [`docs/WALKTHROUGH_GUIDE.md`](docs/WALKTHROUGH_GUIDE.md) |
| **Interactive Executed Showcase Notebook** | [`notebooks/01_quant_wavelet_showcase.ipynb`](notebooks/01_quant_wavelet_showcase.ipynb) |

---

## C#/.NET Quantower Integration Snapshot

The Python pipeline exports a flat-tensor ONNX model (`zipmap=False`) alongside [`artifacts/model_contract.json`](artifacts/model_contract.json) and [`artifacts/golden_vectors.json`](artifacts/golden_vectors.json). The C# developer consumes it via [`csharp/QuantowerOnnxInference.cs`](csharp/QuantowerOnnxInference.cs):

```csharp
// Startup self-test inside Quantower Strategy.OnRun()
var model = new QuantowerWaveletModel(
    onnxModelPath: "artifacts/futures_wavelet_lgbm.onnx",
    contractJsonPath: "artifacts/model_contract.json"
);
model.VerifyGoldenVectorsOrThrow("artifacts/golden_vectors.json"); // enforces <= 1e-5 parity

// Per-bar execution (~7 microseconds on CPU)
var decision = model.EvaluateBar(
    featureVector: orderedFloat32Features,
    wavResidualZ: wavResZ,
    wavLowToHighEnergy: wavLowHigh,
    wavShannonEntropy: wavEntropy,
    rsi14Centered: rsiCentered,
    ret3VolNorm: ret3Norm,
    donchianPos20: donch20,
    distToVwap20Atr: vwapDist
);
// decision.TargetPosition in {-1, 0, +1}; decision.EntropyGateBlocked == true during noise regimes
```

---

## Reproducible Quickstart

```bash
# 1. Clone and install (Python 3.11+ / 3.12 recommended)
git clone https://github.com/jmalhot/quant-wavelet-futures.git
cd quant-wavelet-futures
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the 64-test verification suite (IDWT/ISWT precision, zero-leakage proof, ONNX parity)
pytest

# 3. Reproduce the full ES=F & NQ=F pipeline, ONNX export, and reports
python scripts/run_pipeline.py

# 4. Regenerate all 4 publication-grade figures
python scripts/generate_plots.py
```

---

## Repository Structure

```text
quant-wavelet-futures/
├── src/quant_wavelet/
│   ├── config.py                     # Typed pipeline, wavelet, barrier, CV, and confluence configs
│   ├── data/                         # Real CME futures ingestion, roll back-adjustment, sessions, volume bars
│   ├── wavelets/                     # DWT/IDWT, shift-invariant SWT/ISWT, CWT, causal denoising, round-trip audit
│   ├── features/                     # 36 strictly causal, scale-invariant wavelet + technical + S/R + regime features
│   ├── labeling/                     # Triple Barrier Method, Meta-Labeling, concurrent sample uniqueness
│   ├── validation/                   # PurgedKFold (+Embargo), WalkForwardSplitter, leakage & regime audits
│   ├── modeling/                     # LightGBM/XGBoost/LogReg benchmarks, ablations, Confluence & backtester
│   └── export/                       # ONNX Opset 15 export (zipmap=False), ORT parity check, golden vectors
├── csharp/
│   └── QuantowerOnnxInference.cs     # Idiomatic C#/.NET OnnxRuntime + Quantower strategy wrapper
├── artifacts/
│   ├── futures_wavelet_lgbm.onnx     # Production ONNX model binary
│   ├── model_contract.json           # Tensor specs, ordered features, wavelet & confluence contract
│   ├── golden_vectors.json           # Python vs ONNX reference vectors for C# unit parity testing
│   └── pipeline_results.json         # Complete reproducible metrics snapshot
├── notebooks/
│   └── 01_quant_wavelet_showcase.ipynb
├── docs/
│   ├── EXECUTIVE_SUMMARY.md          # Plain-language methodology & results for non-technical founders
│   ├── IDWT_VERIFICATION_REPORT.md   # Formal 57-case IDWT/ISWT round-trip & tolerance report
│   ├── WALKTHROUGH_GUIDE.md          # Deep technical architecture & live interview walkthrough guide
│   └── images/                       # Publication-grade dark-slate charts
├── scripts/
│   ├── run_pipeline.py               # End-to-end reproducible CLI pipeline
│   └── generate_plots.py             # Automated chart generator
└── tests/                            # 64 automated tests covering wavelets, causality, CV, and ONNX parity
```
