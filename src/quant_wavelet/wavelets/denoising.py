"""Causal rolling-window wavelet denoising and wavelet family/level selection benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt

from quant_wavelet.wavelets.transforms import (
    dwt_decompose,
    idwt_reconstruct,
    resolve_safe_level,
)


@dataclass(frozen=True)
class FamilyBenchmarkRow:
    """Quantitative comparison of a (wavelet, level) pair on a reference signal."""

    wavelet: str
    level: int
    snr_db: float
    rmse_vs_raw: float
    smoothness_reduction: float
    causal_edge_lag_corr: float
    idwt_max_abs_err: float


def estimate_noise_sigma(detail_level_1: np.ndarray) -> float:
    """Donoho & Johnstone robust MAD noise standard deviation estimator on finest detail D1."""
    mad = float(np.median(np.abs(detail_level_1 - np.median(detail_level_1))))
    return mad / 0.6744897501960817


def _sure_threshold(detail: np.ndarray, sigma: float) -> float:
    """Stein's Unbiased Risk Estimate (Rigrsure / SureShrink) threshold."""
    if sigma <= 1e-15 or detail.size == 0:
        return 0.0
    x = np.sort(np.abs(detail) / sigma) ** 2
    n = x.size
    cumsum = np.cumsum(x)
    # Risk vector R(k) = (n - 2*(k+1) + sum_{i<=k} x_i + (n - k - 1)*x_k) / n
    idx = np.arange(1, n + 1, dtype=np.float64)
    risks = (n - 2.0 * idx + cumsum + (n - idx) * x) / n
    best_idx = int(np.argmin(risks))
    return float(sigma * np.sqrt(x[best_idx]))


def compute_threshold(
    detail: np.ndarray,
    sigma: float,
    n_samples: int,
    rule: str = "bayes",
) -> float:
    """Compute wavelet shrinkage threshold via VisuShrink, BayesShrink, or SureShrink."""
    if sigma <= 1e-15:
        return 0.0

    rule_l = rule.lower()
    if rule_l in ("universal", "visushrink"):
        return float(sigma * np.sqrt(2.0 * np.log(max(n_samples, 2))))
    if rule_l in ("bayes", "bayesshrink"):
        # Level-adaptive threshold: T_j = sigma^2 / sigma_X_j
        var_y = float(np.mean(detail**2))
        sigma_x = np.sqrt(max(var_y - sigma**2, 0.0))
        if sigma_x <= 1e-12:
            # Pure noise subband: apply universal ceiling
            return float(sigma * np.sqrt(2.0 * np.log(max(n_samples, 2))))
        return float((sigma**2) / sigma_x)
    if rule_l in ("sure", "sureshrink"):
        return _sure_threshold(detail, sigma)
    raise ValueError(f"Unsupported threshold rule '{rule}'. Use 'universal', 'bayes', or 'sure'.")


def _ols_detrend(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove an OLS linear trend across the window without pinning the right endpoint to 0.

    Unlike an endpoint-to-endpoint secant line (which forces ``detrended[-1] == 0`` and
    suppresses the right-edge denoising residual), OLS detrending reduces boundary jumps
    while allowing the wavelet filter to genuinely denoise the most recent bar ``t_end``.
    """
    n = arr.size
    t_grid = np.linspace(0.0, 1.0, n)
    t_centered = t_grid - 0.5
    mean_y = float(np.mean(arr))
    slope = float(np.dot(t_centered, arr - mean_y) / np.dot(t_centered, t_centered))
    linear_baseline = mean_y + slope * t_centered
    return arr - linear_baseline, linear_baseline


def denoise_window(
    window: np.ndarray,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "symmetric",
    threshold_rule: str = "bayes",
    threshold_mode: str = "soft",
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Denoise a single finite window using OLS-detrended DWT shrinkage + IDWT reconstruction.

    Returns both the reconstructed denoised window and the raw (unthresholded) DWT
    coefficients so callers can extract energy/entropy features in the same pass.
    """
    arr = np.asarray(window, dtype=np.float64)
    n = arr.size
    detrended, linear_baseline = _ols_detrend(arr)

    dwt = dwt_decompose(detrended, wavelet=wavelet, level=level, mode=mode)
    sigma = estimate_noise_sigma(dwt.coeffs[-1])

    denoised_coeffs: list[np.ndarray] = [dwt.coeffs[0].copy()]
    for detail in dwt.coeffs[1:]:
        thresh = compute_threshold(detail, sigma=sigma, n_samples=n, rule=threshold_rule)
        denoised_coeffs.append(pywt.threshold(detail, value=thresh, mode=threshold_mode))

    rec_detrended = idwt_reconstruct(
        denoised_coeffs, wavelet=wavelet, mode=mode, original_length=n
    )
    denoised = rec_detrended + linear_baseline
    return denoised, dwt.coeffs


def swt_denoise_window(
    window: np.ndarray,
    wavelet: str = "sym4",
    level: int = 4,
    threshold_rule: str = "bayes",
    threshold_mode: str = "soft",
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Shift-invariant Stationary Wavelet Transform (MODWT) window denoiser via SWT -> ISWT.

    Translation invariance eliminates the dyadic phase jitter that decimated DWT exhibits
    when sliding a rolling window forward 1 bar at a time in live futures feature pipelines.
    """
    arr = np.asarray(window, dtype=np.float64)
    n = arr.size
    detrended, linear_baseline = _ols_detrend(arr)

    divisor = 2**level
    rem = n % divisor
    padded = np.pad(detrended, (0, divisor - rem), mode="symmetric") if rem != 0 else detrended

    coeffs = pywt.swt(padded, wavelet=wavelet, level=level, norm=True)
    # coeffs is ordered [(cA_J, cD_J), ..., (cA_1, cD_1)]
    sigma = estimate_noise_sigma(coeffs[-1][1])

    denoised_coeffs: list[tuple[np.ndarray, np.ndarray]] = []
    for cA, cD in coeffs:
        thresh = compute_threshold(cD, sigma=sigma, n_samples=padded.size, rule=threshold_rule)
        denoised_coeffs.append((cA, pywt.threshold(cD, value=thresh, mode=threshold_mode)))

    rec_detrended = pywt.iswt(denoised_coeffs, wavelet=wavelet, norm=True)[:n]
    return rec_detrended + linear_baseline, coeffs


def causal_rolling_wavelet_denoise(
    signal: np.ndarray,
    window_size: int = 64,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "symmetric",
    threshold_rule: str = "bayes",
    threshold_mode: str = "soft",
) -> np.ndarray:
    """Strictly causal bar-by-bar wavelet denoiser with ZERO look-ahead bias.

    At every timestamp ``t >= window_size - 1``, decomposes ONLY the trailing window
    ``signal[t - window_size + 1 : t + 1]`` and records the right-edge denoised value
    ``denoised_window[-1]``. Bars before ``window_size - 1`` are ``NaN``.
    """
    arr = np.asarray(signal, dtype=np.float64).ravel()
    out = np.full(arr.size, np.nan, dtype=np.float64)
    if arr.size < window_size:
        return out

    eff_level = resolve_safe_level(window_size, wavelet=wavelet, requested_level=level)
    for end_idx in range(window_size - 1, arr.size):
        win = arr[end_idx - window_size + 1 : end_idx + 1]
        denoised_win, _ = denoise_window(
            win,
            wavelet=wavelet,
            level=eff_level,
            mode=mode,
            threshold_rule=threshold_rule,
            threshold_mode=threshold_mode,
        )
        out[end_idx] = denoised_win[-1]
    return out


def non_causal_wavelet_denoise(
    signal: np.ndarray,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "symmetric",
    threshold_rule: str = "bayes",
    threshold_mode: str = "soft",
) -> np.ndarray:
    """Full-series (NON-CAUSAL) wavelet denoiser.

    WARNING: Never use full-series wavelet denoising as an ML feature for live trading
    or backtesting—filter support extends into future bars ``t + k`` and leaks future
    price movements. Provided solely for offline visualization and leakage-ablation audits.
    """
    denoised, _ = denoise_window(
        np.asarray(signal, dtype=np.float64).ravel(),
        wavelet=wavelet,
        level=level,
        mode=mode,
        threshold_rule=threshold_rule,
        threshold_mode=threshold_mode,
    )
    return denoised


def benchmark_wavelet_families(
    signal: np.ndarray,
    families: tuple[str, ...] = ("haar", "db2", "db4", "db6", "sym4", "sym8", "coif2"),
    levels: tuple[int, ...] = (2, 3, 4),
    window_size: int = 64,
    mode: str = "symmetric",
    threshold_rule: str = "bayes",
) -> list[FamilyBenchmarkRow]:
    """Systematically benchmark wavelet families & levels on real futures returns/prices.

    Evaluates:
    - Denoising SNR (dB) on log-price changes
    - Roughness / high-frequency variance reduction (2nd-difference energy ratio)
    - Causal lag fidelity (correlation between 1-bar denoised diff and raw 1-bar diff)
    - Exact IDWT round-trip max absolute error
    """
    arr = np.asarray(signal, dtype=np.float64).ravel()
    # Evaluate on trailing slice of up to 300 bars for fast deterministic selection
    sample = arr[-min(arr.size, 300) :]
    raw_d2_var = float(np.var(np.diff(sample, n=2))) + 1e-18

    rows: list[FamilyBenchmarkRow] = []
    for fam in families:
        max_allowed = pywt.dwt_max_level(window_size, pywt.Wavelet(fam).dec_len)
        for lvl in levels:
            if lvl > max_allowed:
                continue

            # 1) Exact IDWT round-trip integrity on sample
            dwt = dwt_decompose(sample, wavelet=fam, level=lvl, mode=mode, strict_level=True)
            rec = idwt_reconstruct(
                dwt.coeffs, wavelet=fam, mode=mode, original_length=sample.size
            )
            idwt_err = float(np.max(np.abs(sample - rec)))

            # 2) Causal rolling denoising quality
            causal = causal_rolling_wavelet_denoise(
                sample,
                window_size=window_size,
                wavelet=fam,
                level=lvl,
                mode=mode,
                threshold_rule=threshold_rule,
            )
            valid = np.isfinite(causal)
            s_v = sample[valid]
            c_v = causal[valid]

            residual = s_v - c_v
            sig_power = float(np.mean((s_v - np.mean(s_v)) ** 2)) + 1e-18
            noise_power = float(np.mean(residual**2)) + 1e-18
            snr_db = float(10.0 * np.log10(sig_power / noise_power))
            rmse = float(np.sqrt(np.mean(residual**2)))

            causal_d2_var = float(np.var(np.diff(c_v, n=2)))
            smooth_red = float(1.0 - causal_d2_var / raw_d2_var)

            raw_ret = np.diff(s_v)
            den_ret = np.diff(c_v)
            if np.std(raw_ret) > 1e-12 and np.std(den_ret) > 1e-12:
                lag_corr = float(np.corrcoef(raw_ret, den_ret)[0, 1])
            else:
                lag_corr = 0.0

            rows.append(
                FamilyBenchmarkRow(
                    wavelet=fam,
                    level=lvl,
                    snr_db=snr_db,
                    rmse_vs_raw=rmse,
                    smoothness_reduction=smooth_red,
                    causal_edge_lag_corr=lag_corr,
                    idwt_max_abs_err=idwt_err,
                )
            )
    return rows
