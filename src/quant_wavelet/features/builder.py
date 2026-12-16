"""Strictly causal, scale-invariant wavelet + futures technical feature engineering.

Design principles for live Quantower (C#/.NET) parity:
1. ZERO look-ahead bias: every feature at bar ``t`` depends strictly on ``data[:t+1]``.
2. Scale invariance: ES futures traded from ~2,500 (2018) to ~6,000+ (2026); all model
   inputs are dimensionless (log returns, ATR-normalized spreads, z-scores, energy shares,
   Shannon entropy) so tree splits remain stationary across price levels.
3. Explicit feature grouping (``wavelet``, ``technical``, ``sr``, ``regime``) enables
   ablation studies and direct mapping to the strategy Confluence Framework.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_wavelet.config import WaveletConfig
from quant_wavelet.wavelets.denoising import (
    denoise_window,
    estimate_noise_sigma,
    swt_denoise_window,
)
from quant_wavelet.wavelets.transforms import (
    cwt_scalogram,
    resolve_safe_level,
    shannon_wavelet_entropy,
    wavelet_energy_distribution,
)

FEATURE_GROUPS: dict[str, list[str]] = {
    "wavelet": [
        "wav_denoised_slope_1",
        "wav_denoised_slope_3",
        "wav_denoised_curvature",
        "wav_residual_z",
        "wav_energy_d1",
        "wav_energy_d2",
        "wav_energy_d3",
        "wav_energy_d4",
        "wav_energy_a4",
        "wav_low_to_high_energy",
        "wav_shannon_entropy",
        "wav_noise_to_vol_ratio",
        "cwt_dominant_scale_norm",
        "cwt_low_to_high_power",
    ],
    "technical": [
        "ret_1_volnorm",
        "ret_3_volnorm",
        "ret_5_volnorm",
        "ret_10_volnorm",
        "ret_20_volnorm",
        "rsi_14_centered",
        "macd_hist_z",
        "bb_pct_b",
        "atr_pct_14",
        "parkinson_vol_20",
        "vol_ratio_5_20",
        "rel_volume_z_20",
    ],
    "sr": [
        "donchian_pos_20",
        "donchian_pos_60",
        "dist_to_res_20_atr",
        "dist_to_sup_20_atr",
        "dist_to_vwap_20_atr",
    ],
    "regime": [
        "vol_regime_pct_60",
        "variance_ratio_5_20",
        "trend_strength_adx_proxy",
        "dow_sin",
        "dow_cos",
    ],
}


def get_ordered_feature_names(groups: tuple[str, ...] | None = None) -> list[str]:
    """Return the deterministic ordered feature contract used by Python & C# ONNX."""
    selected = groups if groups is not None else tuple(FEATURE_GROUPS.keys())
    cols: list[str] = []
    for grp in selected:
        cols.extend(FEATURE_GROUPS[grp])
    return cols


@dataclass(frozen=True)
class FeatureBuildOutput:
    """Bundled causal features, diagnostics (denoised price series), and contract metadata."""

    features: pd.DataFrame
    diagnostics: pd.DataFrame
    feature_names: list[str]


def compute_causal_wavelet_features(
    close: pd.Series,
    log_returns: pd.Series,
    rolling_vol: pd.Series,
    cfg: WaveletConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract strictly causal multi-resolution DWT + CWT features bar-by-bar.

    At every index ``t >= window_size - 1``, operates exclusively on:
    - Trailing log-price window ``log(close[t - W + 1 : t + 1])`` for denoised trend,
      curvature, and residual z-score (log prices ensure scale invariance).
    - Trailing log-return window ``log_returns[t - W + 1 : t + 1]`` for DWT multi-scale
      energy spectrum, Shannon wavelet entropy, MAD noise ratio, and Complex Morlet CWT
      dominant periodicity & power ratio.
    """
    n = len(close)
    w = cfg.window_size
    log_px = np.log(close.to_numpy(dtype=np.float64))
    ret_arr = log_returns.fillna(0.0).to_numpy(dtype=np.float64)
    vol_arr = rolling_vol.to_numpy(dtype=np.float64)

    eff_level = resolve_safe_level(w, wavelet=cfg.wavelet, requested_level=cfg.level)
    cwt_scales = np.asarray(cfg.cwt_scales, dtype=np.float64)
    n_cwt_scales = cwt_scales.size
    mid_scale_split = max(1, n_cwt_scales // 2)

    feat_cols = FEATURE_GROUPS["wavelet"]
    feat_buf = np.full((n, len(feat_cols)), np.nan, dtype=np.float64)
    diag_denoised_px = np.full(n, np.nan, dtype=np.float64)
    diag_residual_px = np.full(n, np.nan, dtype=np.float64)

    for end_idx in range(w - 1, n):
        start_idx = end_idx - w + 1
        lp_win = log_px[start_idx : end_idx + 1]
        ret_win = ret_arr[start_idx : end_idx + 1]
        sigma_bar = vol_arr[end_idx]
        if not np.isfinite(sigma_bar) or sigma_bar <= 1e-8:
            sigma_bar = float(np.std(ret_win)) + 1e-6

        # 1) Causal shift-invariant SWT (MODWT) log-price denoising -> trend slope, curvature, residual z-score
        den_lp, _ = swt_denoise_window(
            lp_win,
            wavelet=cfg.wavelet,
            level=eff_level,
            threshold_rule=cfg.threshold_rule,
            threshold_mode=cfg.threshold_mode,
        )
        den_px_t = float(np.exp(den_lp[-1]))
        diag_denoised_px[end_idx] = den_px_t
        diag_residual_px[end_idx] = float(close.iloc[end_idx] - den_px_t)

        slope_1 = (den_lp[-1] - den_lp[-2]) / sigma_bar
        slope_3 = (den_lp[-1] - den_lp[-4]) / (sigma_bar * np.sqrt(3.0))
        curvature = (den_lp[-1] - 2.0 * den_lp[-2] + den_lp[-3]) / sigma_bar
        residual_z = (lp_win[-1] - den_lp[-1]) / sigma_bar

        # 2) Causal return-series DWT multi-resolution spectrum & Shannon wavelet entropy
        _, ret_coeffs = denoise_window(
            ret_win,
            wavelet=cfg.wavelet,
            level=eff_level,
            mode=cfg.mode,
            threshold_rule=cfg.threshold_rule,
            threshold_mode=cfg.threshold_mode,
        )
        energies = wavelet_energy_distribution(ret_coeffs)
        e_d1 = energies.get("D1", 0.0)
        e_d2 = energies.get("D2", 0.0)
        e_d3 = energies.get("D3", 0.0)
        e_d4 = energies.get("D4", 0.0)
        e_a4 = energies.get(f"A{eff_level}", 0.0)
        low_to_high_e = np.log((e_a4 + e_d4 + 1e-6) / (e_d1 + e_d2 + 1e-6))
        entropy = shannon_wavelet_entropy(ret_coeffs, normalize=True)

        noise_sigma_d1 = estimate_noise_sigma(ret_coeffs[-1])
        noise_to_vol = noise_sigma_d1 / (sigma_bar + 1e-8)

        # 3) Causal Complex Morlet CWT right-edge spectral dominance (time-frequency features)
        cwt_res = cwt_scalogram(ret_win, scales=cwt_scales, wavelet=cfg.cwt_wavelet)
        # Average power over last 3 bars of the causal window to stabilize right-edge cone
        edge_power = np.mean(cwt_res.power[:, -3:], axis=1)
        dom_idx = int(np.argmax(edge_power))
        dom_scale_norm = float(cwt_scales[dom_idx] / cwt_scales[-1])
        high_freq_pow = float(np.sum(edge_power[:mid_scale_split])) + 1e-12
        low_freq_pow = float(np.sum(edge_power[mid_scale_split:])) + 1e-12
        cwt_ratio = float(np.log(low_freq_pow / high_freq_pow))

        feat_buf[end_idx] = [
            slope_1,
            slope_3,
            curvature,
            residual_z,
            e_d1,
            e_d2,
            e_d3,
            e_d4,
            e_a4,
            low_to_high_e,
            entropy,
            noise_to_vol,
            dom_scale_norm,
            cwt_ratio,
        ]

    wav_df = pd.DataFrame(feat_buf, index=close.index, columns=feat_cols)
    diag_df = pd.DataFrame(
        {
            "close": close.to_numpy(dtype=np.float64),
            "wavelet_denoised_close": diag_denoised_px,
            "wavelet_residual": diag_residual_px,
        },
        index=close.index,
    )
    return wav_df, diag_df


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi - 50.0) / 50.0  # centered in [-1, 1]


def build_feature_matrix(
    df: pd.DataFrame,
    wavelet_cfg: WaveletConfig | None = None,
) -> FeatureBuildOutput:
    """Build the complete strictly-causal feature matrix for futures ML modeling.

    All outputs align on ``df.index`` and preserve a strict float32-compatible schema.
    Warmup rows containing NaN are preserved here and dropped cleanly during dataset assembly.
    """
    cfg = wavelet_cfg or WaveletConfig()
    close = df["close"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    volume = df["volume"].astype(np.float64)

    log_px = np.log(close)
    log_ret = log_px.diff()
    # Mask roll bar return spikes if unadjusted raw feed flagged roll bars
    if "is_roll_bar" in df.columns:
        log_ret = log_ret.where(~df["is_roll_bar"].astype(bool), 0.0)

    ewm_vol = log_ret.ewm(span=20, min_periods=10, adjust=False).std().clip(lower=1e-6)

    # --- 1) Causal Wavelet Features ---
    wav_df, diag_df = compute_causal_wavelet_features(close, log_ret, ewm_vol, cfg=cfg)

    # --- 2) Technical & Microstructure Features ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr_14 = tr.ewm(span=14, min_periods=10, adjust=False).mean().clip(lower=1e-6)

    tech = pd.DataFrame(index=df.index)
    for horizon in (1, 3, 5, 10, 20):
        tech[f"ret_{horizon}_volnorm"] = log_px.diff(horizon) / (
            ewm_vol * np.sqrt(float(horizon))
        )

    tech["rsi_14_centered"] = _compute_rsi(close, period=14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_sig
    tech["macd_hist_z"] = macd_hist / atr_14

    sma_20 = close.rolling(20, min_periods=10).mean()
    std_20 = close.rolling(20, min_periods=10).std().clip(lower=1e-6)
    tech["bb_pct_b"] = (close - (sma_20 - 2.0 * std_20)) / (4.0 * std_20)
    tech["atr_pct_14"] = atr_14 / close

    # Parkinson range-based volatility estimator (efficient intraday/daily estimator)
    hl_log_sq = (np.log((high / low).clip(lower=1.0))) ** 2
    tech["parkinson_vol_20"] = np.sqrt(
        hl_log_sq.rolling(20, min_periods=10).mean() / (4.0 * np.log(2.0))
    )
    vol_5 = log_ret.rolling(5, min_periods=5).std()
    vol_20 = log_ret.rolling(20, min_periods=10).std().clip(lower=1e-6)
    tech["vol_ratio_5_20"] = vol_5 / vol_20

    log_vol = np.log1p(volume)
    lv_mean = log_vol.rolling(20, min_periods=10).mean()
    lv_std = log_vol.rolling(20, min_periods=10).std().clip(lower=1e-6)
    tech["rel_volume_z_20"] = (log_vol - lv_mean) / lv_std

    # --- 3) Support & Resistance / Channel Proximity Features ---
    sr = pd.DataFrame(index=df.index)
    hi_20 = high.rolling(20, min_periods=10).max()
    lo_20 = low.rolling(20, min_periods=10).min()
    sr["donchian_pos_20"] = (close - lo_20) / (hi_20 - lo_20).clip(lower=1e-6)

    hi_60 = high.rolling(60, min_periods=20).max()
    lo_60 = low.rolling(60, min_periods=20).min()
    sr["donchian_pos_60"] = (close - lo_60) / (hi_60 - lo_60).clip(lower=1e-6)

    sr["dist_to_res_20_atr"] = (hi_20 - close) / atr_14
    sr["dist_to_sup_20_atr"] = (close - lo_20) / atr_14

    typical_px = (high + low + close) / 3.0
    vol_safe = volume.replace(0.0, 1.0)
    rolling_vwap_20 = (typical_px * vol_safe).rolling(20, min_periods=10).sum() / vol_safe.rolling(
        20, min_periods=10
    ).sum()
    sr["dist_to_vwap_20_atr"] = (close - rolling_vwap_20) / atr_14

    # --- 4) Market Regime Features ---
    regime = pd.DataFrame(index=df.index)
    # Causal empirical percentile rank of trailing 20-bar vol inside past 60 bars
    regime["vol_regime_pct_60"] = vol_20.rolling(60, min_periods=20).rank(pct=True)

    # Lo-MacKinlay Variance Ratio proxy (> 1 trending, < 1 mean-reverting)
    var_1 = log_ret.rolling(20, min_periods=10).var().clip(lower=1e-10)
    var_5 = log_px.diff(5).rolling(20, min_periods=10).var()
    regime["variance_ratio_5_20"] = (var_5 / (5.0 * var_1)).clip(0.0, 4.0)

    # Efficiency ratio (Kaufman ER / ADX trend strength proxy in [0, 1])
    net_move_14 = (close - close.shift(14)).abs()
    path_len_14 = close.diff().abs().rolling(14, min_periods=10).sum().clip(lower=1e-6)
    regime["trend_strength_adx_proxy"] = net_move_14 / path_len_14

    if "dow_sin" in df.columns and "dow_cos" in df.columns:
        regime["dow_sin"] = df["dow_sin"].astype(np.float64)
        regime["dow_cos"] = df["dow_cos"].astype(np.float64)
    else:
        dow = df.index.day_of_week.to_numpy(dtype=np.float64)
        regime["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
        regime["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

    ordered_cols = get_ordered_feature_names()
    features = pd.concat([wav_df, tech, sr, regime], axis=1)[ordered_cols]
    # Clip extreme outlier z-scores to prevent tree/ONNX numerical instability
    features = features.clip(lower=-15.0, upper=15.0)

    diag_df["ewm_vol"] = ewm_vol
    diag_df["atr_14"] = atr_14
    diag_df["rolling_vwap_20"] = rolling_vwap_20

    return FeatureBuildOutput(
        features=features,
        diagnostics=diag_df,
        feature_names=ordered_cols,
    )
