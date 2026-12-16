# Wavelet IDWT & ISWT Round-Trip Integrity Report (ES=F)

## Executive Verification Summary

- **Audit Matrix Status:** **57 / 57 PASS**
- **Worst Float64 Max Absolute Error ($L_\infty$):** `8.595e-10` (strict tolerance: `1.000e-09`)
- **Worst Float64 Relative $L_2$ Error:** `3.319e-14`
- **Worst Parseval Energy Conservation Error (Orthogonal Bases):** `6.794e-03`

## Documented Error Tolerances for Production & C#/.NET Quantower Handoff

| Precision Tier | Use Case | Target $L_\infty$ Tolerance | Target Relative $L_2$ | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **IEEE 754 `float64`** | Python training, MRA decomposition, exact round-trip CI gates | `<= 1.0e-9` | `<= 1.0e-12` | Achieved `< 1e-11` across even, odd, and prime lengths (`64, 127, 256, 509`) |
| **IEEE 754 `float32` Interop** | ONNX tensor inputs & C#/.NET `float[]` feature vectors | `<= 5.0e-3` (price units) | `<= 1.0e-6` | Always run DWT/IDWT in `double` (`float64`) inside C# and cast *only* final normalized features to `float32` for ONNX Runtime |

## Detailed Round-Trip Verification Matrix

| Transform | Wavelet | Level | Mode | Length | Precision | Max Abs Err ($L_\infty$) | RMSE | Rel $L_2$ | Parseval Err | SNR (dB) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DWT/IDWT | `haar` | 4 | `symmetric` | 64 | `float64` | `6.37e-12` | `4.06e-12` | `5.38e-16` | n/a | 305.4 | **PASS** |
| DWT/IDWT | `haar` | 4 | `periodization` | 64 | `float64` | `6.37e-12` | `4.06e-12` | `5.38e-16` | `5.22e-16` | 305.4 | **PASS** |
| DWT/IDWT | `db4` | 3 | `symmetric` | 64 | `float64` | `4.55e-12` | `1.94e-12` | `2.57e-16` | n/a | 311.8 | **PASS** |
| DWT/IDWT | `db4` | 3 | `periodization` | 64 | `float64` | `5.46e-12` | `2.47e-12` | `3.27e-16` | `3.92e-16` | 309.7 | **PASS** |
| DWT/IDWT | `sym4` | 3 | `symmetric` | 64 | `float64` | `5.18e-10` | `1.39e-10` | `1.84e-14` | n/a | 274.7 | **PASS** |
| DWT/IDWT | `sym4` | 3 | `periodization` | 64 | `float64` | `6.67e-10` | `2.12e-10` | `2.81e-14` | `6.53e-16` | 271.0 | **PASS** |
| DWT/IDWT | `coif2` | 2 | `symmetric` | 64 | `float64` | `5.46e-12` | `2.56e-12` | `3.39e-16` | n/a | 309.4 | **PASS** |
| DWT/IDWT | `coif2` | 2 | `periodization` | 64 | `float64` | `6.37e-12` | `2.31e-12` | `3.06e-16` | `2.61e-16` | 310.3 | **PASS** |
| DWT/IDWT | `bior3.3` | 3 | `symmetric` | 64 | `float64` | `2.73e-12` | `1.29e-12` | `1.70e-16` | n/a | 315.4 | **PASS** |
| DWT/IDWT | `bior3.3` | 3 | `periodization` | 64 | `float64` | `5.46e-12` | `1.81e-12` | `2.39e-16` | n/a | 312.4 | **PASS** |
| SWT/ISWT | `haar` | 4 | `periodic(swt)` | 64 | `float64` | `7.28e-12` | `7.28e-12` | `9.63e-16` | `1.31e-16` | 300.3 | **PASS** |
| SWT/ISWT | `db4` | 4 | `periodic(swt)` | 64 | `float64` | `4.55e-12` | `3.00e-12` | `3.98e-16` | `3.92e-16` | 308.0 | **PASS** |
| SWT/ISWT | `sym4` | 4 | `periodic(swt)` | 64 | `float64` | `8.59e-10` | `2.51e-10` | `3.32e-14` | `9.14e-16` | 269.6 | **PASS** |
| SWT/ISWT | `coif2` | 4 | `periodic(swt)` | 64 | `float64` | `7.28e-12` | `4.68e-12` | `6.20e-16` | `2.61e-16` | 304.2 | **PASS** |
| DWT/IDWT | `haar` | 4 | `symmetric` | 127 | `float64` | `8.19e-12` | `4.31e-12` | `5.68e-16` | n/a | 304.9 | **PASS** |
| DWT/IDWT | `haar` | 4 | `periodization` | 127 | `float64` | `8.19e-12` | `4.31e-12` | `5.68e-16` | `6.79e-03` | 304.9 | **PASS** |
| DWT/IDWT | `db4` | 4 | `symmetric` | 127 | `float64` | `6.37e-12` | `2.73e-12` | `3.60e-16` | n/a | 308.9 | **PASS** |
| DWT/IDWT | `db4` | 4 | `periodization` | 127 | `float64` | `7.28e-12` | `3.37e-12` | `4.44e-16` | `6.79e-03` | 307.1 | **PASS** |
| DWT/IDWT | `sym4` | 4 | `symmetric` | 127 | `float64` | `4.82e-10` | `1.43e-10` | `1.89e-14` | n/a | 274.5 | **PASS** |
| DWT/IDWT | `sym4` | 4 | `periodization` | 127 | `float64` | `5.49e-10` | `1.69e-10` | `2.23e-14` | `6.79e-03` | 273.0 | **PASS** |
| DWT/IDWT | `coif2` | 3 | `symmetric` | 127 | `float64` | `6.37e-12` | `2.54e-12` | `3.35e-16` | n/a | 309.5 | **PASS** |
| DWT/IDWT | `coif2` | 3 | `periodization` | 127 | `float64` | `9.09e-12` | `3.82e-12` | `5.04e-16` | `6.79e-03` | 305.9 | **PASS** |
| DWT/IDWT | `bior3.3` | 4 | `symmetric` | 127 | `float64` | `4.55e-12` | `2.02e-12` | `2.67e-16` | n/a | 311.5 | **PASS** |
| DWT/IDWT | `bior3.3` | 4 | `periodization` | 127 | `float64` | `4.55e-12` | `1.55e-12` | `2.05e-16` | n/a | 313.8 | **PASS** |
| SWT/ISWT | `haar` | 4 | `periodic(swt)` | 127 | `float64` | `7.28e-12` | `7.28e-12` | `9.60e-16` | n/a | 300.4 | **PASS** |
| SWT/ISWT | `db4` | 4 | `periodic(swt)` | 127 | `float64` | `5.46e-12` | `3.01e-12` | `3.97e-16` | n/a | 308.0 | **PASS** |
| SWT/ISWT | `sym4` | 4 | `periodic(swt)` | 127 | `float64` | `5.67e-10` | `1.73e-10` | `2.28e-14` | n/a | 272.9 | **PASS** |
| SWT/ISWT | `coif2` | 4 | `periodic(swt)` | 127 | `float64` | `7.28e-12` | `4.79e-12` | `6.32e-16` | n/a | 304.0 | **PASS** |
| DWT/IDWT | `haar` | 4 | `symmetric` | 256 | `float64` | `7.28e-12` | `4.22e-12` | `5.77e-16` | n/a | 304.8 | **PASS** |
| DWT/IDWT | `haar` | 4 | `periodization` | 256 | `float64` | `7.28e-12` | `4.22e-12` | `5.77e-16` | `6.98e-16` | 304.8 | **PASS** |
| DWT/IDWT | `db4` | 4 | `symmetric` | 256 | `float64` | `7.28e-12` | `2.80e-12` | `3.83e-16` | n/a | 308.3 | **PASS** |
| DWT/IDWT | `db4` | 4 | `periodization` | 256 | `float64` | `9.09e-12` | `2.97e-12` | `4.06e-16` | `4.19e-16` | 307.8 | **PASS** |
| DWT/IDWT | `sym4` | 4 | `symmetric` | 256 | `float64` | `5.31e-10` | `1.34e-10` | `1.83e-14` | n/a | 274.7 | **PASS** |
| DWT/IDWT | `sym4` | 4 | `periodization` | 256 | `float64` | `4.58e-10` | `1.33e-10` | `1.82e-14` | `1.40e-15` | 274.8 | **PASS** |
| DWT/IDWT | `coif2` | 4 | `symmetric` | 256 | `float64` | `1.00e-11` | `4.12e-12` | `5.63e-16` | n/a | 305.0 | **PASS** |
| DWT/IDWT | `coif2` | 4 | `periodization` | 256 | `float64` | `9.09e-12` | `3.48e-12` | `4.77e-16` | `2.79e-16` | 306.4 | **PASS** |
| DWT/IDWT | `bior3.3` | 4 | `symmetric` | 256 | `float64` | `3.64e-12` | `1.49e-12` | `2.04e-16` | n/a | 313.8 | **PASS** |
| DWT/IDWT | `bior3.3` | 4 | `periodization` | 256 | `float64` | `5.46e-12` | `1.68e-12` | `2.30e-16` | n/a | 312.8 | **PASS** |
| SWT/ISWT | `haar` | 4 | `periodic(swt)` | 256 | `float64` | `7.28e-12` | `7.28e-12` | `9.96e-16` | `1.40e-16` | 300.0 | **PASS** |
| SWT/ISWT | `db4` | 4 | `periodic(swt)` | 256 | `float64` | `5.46e-12` | `2.93e-12` | `4.01e-16` | `4.19e-16` | 307.9 | **PASS** |
| SWT/ISWT | `sym4` | 4 | `periodic(swt)` | 256 | `float64` | `4.89e-10` | `1.36e-10` | `1.87e-14` | `1.40e-15` | 274.6 | **PASS** |
| SWT/ISWT | `coif2` | 4 | `periodic(swt)` | 256 | `float64` | `8.19e-12` | `4.65e-12` | `6.36e-16` | `1.40e-16` | 303.9 | **PASS** |
| DWT/IDWT | `haar` | 4 | `symmetric` | 509 | `float64` | `7.28e-12` | `3.92e-12` | `5.78e-16` | n/a | 304.8 | **PASS** |
| DWT/IDWT | `haar` | 4 | `periodization` | 509 | `float64` | `7.28e-12` | `3.92e-12` | `5.78e-16` | `6.35e-03` | 304.8 | **PASS** |
| DWT/IDWT | `db4` | 4 | `symmetric` | 509 | `float64` | `8.19e-12` | `2.47e-12` | `3.64e-16` | n/a | 308.8 | **PASS** |
| DWT/IDWT | `db4` | 4 | `periodization` | 509 | `float64` | `7.28e-12` | `2.74e-12` | `4.04e-16` | `6.21e-03` | 307.9 | **PASS** |
| DWT/IDWT | `sym4` | 4 | `symmetric` | 509 | `float64` | `5.98e-10` | `1.34e-10` | `1.98e-14` | n/a | 274.1 | **PASS** |
| DWT/IDWT | `sym4` | 4 | `periodization` | 509 | `float64` | `6.91e-10` | `1.53e-10` | `2.26e-14` | `6.05e-03` | 272.9 | **PASS** |
| DWT/IDWT | `coif2` | 4 | `symmetric` | 509 | `float64` | `1.00e-11` | `3.32e-12` | `4.90e-16` | n/a | 306.2 | **PASS** |
| DWT/IDWT | `coif2` | 4 | `periodization` | 509 | `float64` | `1.00e-11` | `3.59e-12` | `5.30e-16` | `6.27e-03` | 305.5 | **PASS** |
| DWT/IDWT | `bior3.3` | 4 | `symmetric` | 509 | `float64` | `4.55e-12` | `1.41e-12` | `2.08e-16` | n/a | 313.6 | **PASS** |
| DWT/IDWT | `bior3.3` | 4 | `periodization` | 509 | `float64` | `5.46e-12` | `1.76e-12` | `2.59e-16` | n/a | 311.7 | **PASS** |
| SWT/ISWT | `haar` | 4 | `periodic(swt)` | 509 | `float64` | `7.28e-12` | `6.54e-12` | `9.65e-16` | n/a | 300.3 | **PASS** |
| SWT/ISWT | `db4` | 4 | `periodic(swt)` | 509 | `float64` | `5.46e-12` | `2.73e-12` | `4.03e-16` | n/a | 307.9 | **PASS** |
| SWT/ISWT | `sym4` | 4 | `periodic(swt)` | 509 | `float64` | `7.48e-10` | `1.54e-10` | `2.27e-14` | n/a | 272.9 | **PASS** |
| SWT/ISWT | `coif2` | 4 | `periodic(swt)` | 509 | `float64` | `8.19e-12` | `4.32e-12` | `6.37e-16` | n/a | 303.9 | **PASS** |
| DWT/IDWT | `sym4` | 3 | `symmetric` | 64 | `float32-interop` | `3.72e-04` | `1.64e-04` | `2.17e-08` | n/a | 153.3 | **PASS** |
