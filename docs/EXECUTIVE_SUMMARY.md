# Executive Summary: Quantitative ML & Wavelet Signal Engine for Futures Trading

*Written in plain language for non-technical stakeholders and trading system founders.*

---

## 1. What We Built and Why It Matters

Automated futures trading strategies fail live for three predictable reasons:
1. **Market Noise:** Raw futures prices (like the E-mini S&P 500, `ES=F`) jump around tick-to-tick, causing standard indicators to whipsaw and trigger costly false trades.
2. **Hidden Backtest Cheating ("Look-Ahead Bias"):** Many signal-processing tools—especially off-the-shelf wavelet filters—accidentally peek at future price bars when smoothing historical data. That creates gorgeous backtests that collapse the day real capital is deployed.
3. **Research-to-Production Drift:** A Python model that looks great on a research laptop often produces slightly different numbers when rewritten in C#/.NET inside a live platform like Quantower.

This system solves all three problems end-to-end:

- **Noise Filtering without Peeking (`Wavelets`):** Instead of using a single moving average, we decompose futures prices into separate "speed lanes" (slow macro trend, multi-day swing cycles, and fast microstructure noise) using **strictly causal** rolling windows—meaning at every bar, the algorithm only sees past prices, never future ones.
- **Realistic Trade Labeling (`Triple Barrier Method`):** Rather than asking the model "will price be higher in 10 days?", we label every historical bar the way a real futures trader manages risk: *which hits first—a volatility-scaled profit target, a stop-loss, or a maximum holding-time exit?*
- **Honest Stress-Testing (`Purged Walk-Forward Validation`):** We simulate live trading across 5+ years of completely unseen future market periods (2021–2026, covering the 2022 bear market, high-volatility selloffs, and sideways chop), inserting safety gaps ("purges") so training data never overlaps test outcomes.
- **Turnkey C#/.NET Handoff (`ONNX Runtime`):** The final trained model is exported to a single portable **ONNX** file (`futures_wavelet_lgbm.onnx`) that runs inside C#/.NET Quantower in **~7 microseconds per bar**, accompanied by a reference C# wrapper (`QuantowerOnnxInference.cs`) and automated parity test vectors so Python and C# match to 7 decimal places.

---

## 2. Key Verified Findings (Real `ES=F` Futures, 2018–2026)

### A. Why Discipline Protects Capital: The "Non-Causal Wavelet Trap"
One of the most valuable audits in this repository proves what happens when wavelets are applied carelessly:

| Method | Out-of-Sample ROC-AUC | Reality Check |
| :--- | :---: | :--- |
| Naive Full-Series Wavelet Denoising | **0.760** | **FAKE (+0.245 inflation from future-bar leakage)** |
| Strictly Causal Rolling Wavelet Pipeline (Ours) | **0.515** | **HONEST (0.0 bit-exact future leakage verified)** |

If a developer had delivered the naive `0.760 AUC` model, it would have looked extraordinary on paper and lost money live. By mathematically proving **zero look-ahead bias** (`0.0` delta when future bars are corrupted), we ensure every decision is grounded in real deployable edge.

### B. Signal Reconstruction Integrity (IDWT / ISWT Audit)
Before trusting denoised inputs, we verified that decomposing a real `ES=F` futures series into wavelets and reconstructing it back (`DWT → IDWT` and `SWT → ISWT`) preserves the original signal to near-exact computer precision:
- **57 / 57 automated round-trip tests passed** across 5 wavelet families, 2 boundary modes, and even/odd/prime signal lengths.
- Worst `float64` reconstruction error: **`8.59 × 10⁻¹⁰`** (well below the `1.0 × 10⁻⁹` production gate).

### C. Honest Assessment of Signal Quality & Confluence Role
On **public daily OHLCV bars alone** (without proprietary intraday order flow, DOM liquidity, or tick delta), standalone machine learning directional accuracy hovers near **50–54%**, with strongest performance in **High-Volatility (`53.8%`)** and **Sideways (`53.4%`)** regimes.

**Strategic Recommendation for the Trading System:**
Do **not** deploy any public-bar ML model as a standalone "all-in" trading oracle. Instead, weight it as **one calibrated pillar inside a 4-pillar Confluence Engine**:

| Pillar | Weight | Plain-English Role |
| :--- | :---: | :--- |
| **1. ML Model Probability (`ONNX`)** | **50%** | Learns non-linear combinations of wavelet spectrum, volatility regime, and price context |
| **2. Wavelet Fair-Value & Energy** | **20%** | Measures pullback distance from the denoised SWT curve & whether macro energy dominates noise |
| **3. Technical Momentum Exhaustion** | **15%** | Confirms short-term overextension (RSI + volatility-normalized returns) |
| **4. Support / Resistance Proximity** | **15%** | Favors entries near structural channel support and penalizes chasing into resistance |
| **Safety Gate: Wavelet Entropy** | **Hard Filter** | Automatically forces the strategy to **stay flat** when the market turns into broadband white noise |

Under realistic `ES=F` execution assumptions (1-bar execution delay, 1 tick slippage per side = `$12.50`, plus `$2.25/side` CME commission), this out-of-sample confluence framework achieved:
- **+14.73% net OOS return** while being invested only **35.0% of the time** (staying mostly in cash during choppy/adverse periods)
- **-13.08% maximum drawdown** (roughly half the drawdown of holding `ES=F` through the 2022 bear market)
- **1.09 Profit Factor** across 327 realistic out-of-sample trades

### D. Production Readiness for C#/.NET Quantower
- **Python ↔ ONNX Runtime Parity:** Verified `max_abs_diff = 8.82 × 10⁻⁸` (**100.00% identical predictions** across all 1,369 out-of-sample bars).
- **Live Speed:** **6.9 microseconds median** (`7.8 µs` p99) per bar close — over **100× faster** than needed for intraday futures execution.

---

## 3. Recommended Next Steps with Live Quantower Data
Once connected to the client's proprietary Quantower historical feed (tick/volume bars, bid/ask delta, DOM imbalance, and specific contract sessions):
1. Plug the client's native bar stream directly into the existing causal SWT/MRA + Triple Barrier pipeline (zero architectural changes required).
2. Add order-flow microstructure features alongside the wavelet spectrum—where ML edge typically increases materially on intraday futures (`1m–15m` / volume bars).
3. Run the C# developer's `VerifyGoldenVectorsOrThrow()` unit test against our exported `golden_vectors.json` before paper-trading on Quantower Sim.
