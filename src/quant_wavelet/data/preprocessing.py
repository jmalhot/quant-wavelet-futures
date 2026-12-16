"""Futures-specific market data hygiene: contract rolls, session tags, and volume bars."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ContractRollReport:
    """Summary of detected continuous-contract roll discontinuities."""

    n_rolls_detected: int
    roll_timestamps: list[str]
    total_panama_adjustment: float
    max_single_roll_gap: float


def _detect_roll_candidates(
    df: pd.DataFrame,
    gap_z_threshold: float = 4.5,
    quarterly_months: tuple[int, ...] = (3, 6, 9, 12),
) -> pd.Series:
    """Identify probable front-month roll bars on continuous equity-index futures.

    CME E-mini equity futures (ES, NQ) roll on the Thursday before the 3rd Friday
    of March, June, September, and December (typically days 8-18 of the roll month).
    When an unadjusted continuous feed switches contracts, ``open[t] - close[t-1]``
    exhibits an abnormal carry/basis jump relative to trailing ATR.
    """
    prev_close = df["close"].shift(1)
    overnight_gap = df["open"] - prev_close
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    trailing_atr = tr.rolling(20, min_periods=5).median().shift(1)
    gap_z = overnight_gap.abs() / trailing_atr.replace(0.0, np.nan)

    idx = df.index
    in_roll_window = pd.Series(
        (idx.month.isin(quarterly_months)) & (idx.day >= 8) & (idx.day <= 19),
        index=idx,
    )
    # Require abnormal gap during CME roll window (causal: uses trailing ATR up to t-1)
    is_roll = (in_roll_window & (gap_z >= gap_z_threshold)).fillna(False)
    return is_roll


def apply_panama_back_adjustment(
    df: pd.DataFrame,
    roll_mask: pd.Series,
) -> tuple[pd.DataFrame, ContractRollReport]:
    """Create a Panama (additive) back-adjusted price series preserving point differences.

    In futures trading (ES/NQ), additive Panama back-adjustment preserves exact
    dollar-per-point PnL (``$50/pt`` on ES) across historical contract rolls while
    eliminating artificial basis jumps from returns and wavelet decompositions.
    """
    out = df.copy()
    roll_indices = out.index[roll_mask]

    if len(roll_indices) == 0:
        out["is_roll_bar"] = False
        return out, ContractRollReport(0, [], 0.0, 0.0)

    # Calculate each roll gap: open[t] - close[t-1]
    prev_close = out["close"].shift(1)
    roll_gaps = (out.loc[roll_indices, "open"] - prev_close.loc[roll_indices]).fillna(0.0)

    # Accumulate adjustments backwards so the current front-month prices stay untouched
    cum_adj = pd.Series(0.0, index=out.index)
    for ts, gap in roll_gaps.items():
        cum_adj.loc[out.index < ts] += float(gap)

    for col in ("open", "high", "low", "close"):
        out[f"{col}_raw"] = out[col]
        out[col] = out[col] + cum_adj

    out["is_roll_bar"] = roll_mask.astype(bool)

    report = ContractRollReport(
        n_rolls_detected=int(len(roll_indices)),
        roll_timestamps=[str(ts) for ts in roll_indices],
        total_panama_adjustment=float(roll_gaps.sum()),
        max_single_roll_gap=float(roll_gaps.abs().max()),
    )
    return out, report


def tag_cme_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Tag CME Equity Index Futures session boundaries (RTH vs ETH).

    CME Globex ES/NQ sessions:
    - Regular Trading Hours (RTH): 09:30 - 16:00 America/New_York
    - Extended Trading Hours (ETH): 18:00 - 09:30 America/New_York
    For daily bars (timestamp at 00:00:00), marks ``is_rth = 1`` and computes
    day-of-week cyclical encodings without look-ahead.
    """
    out = df.copy()
    idx = out.index

    has_intraday_clock = bool((idx.hour != 0).any() or (idx.minute != 0).any())
    if has_intraday_clock:
        if idx.tz is None:
            local_idx = idx.tz_localize("UTC").tz_convert("America/New_York")
        else:
            local_idx = idx.tz_convert("America/New_York")
        minutes_of_day = local_idx.hour * 60 + local_idx.minute
        out["is_rth"] = ((minutes_of_day >= 9 * 60 + 30) & (minutes_of_day < 16 * 60)).astype(
            np.int8
        )
        out["session_open_flag"] = (minutes_of_day == 9 * 60 + 30).astype(np.int8)
        out["tod_sin"] = np.sin(2.0 * np.pi * minutes_of_day / 1440.0)
        out["tod_cos"] = np.cos(2.0 * np.pi * minutes_of_day / 1440.0)
    else:
        out["is_rth"] = np.int8(1)
        out["session_open_flag"] = np.int8(0)
        out["tod_sin"] = 0.0
        out["tod_cos"] = 1.0

    dow = idx.day_of_week.to_numpy(dtype=np.float64)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    return out


def preprocess_futures_ohlcv(
    df: pd.DataFrame,
    adjust_rolls: bool = True,
    roll_gap_z_threshold: float = 4.5,
) -> tuple[pd.DataFrame, ContractRollReport]:
    """Validate OHLCV integrity, clean anomalies, adjust contract rolls, and tag sessions."""
    clean = df.copy()
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()

    # Enforce strict OHLC invariants and drop corrupt/NaN close bars
    for col in ("open", "high", "low", "close", "volume"):
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.dropna(subset=["open", "high", "low", "close"])
    clean = clean[clean["close"] > 0.0].copy()

    # Repair occasional exchange-feed high/low inversion artifacts
    clean["high"] = clean[["open", "high", "low", "close"]].max(axis=1)
    clean["low"] = clean[["open", "high", "low", "close"]].min(axis=1)
    clean["volume"] = clean["volume"].fillna(0.0).clip(lower=0.0)

    if adjust_rolls:
        roll_mask = _detect_roll_candidates(clean, gap_z_threshold=roll_gap_z_threshold)
        clean, roll_report = apply_panama_back_adjustment(clean, roll_mask)
    else:
        clean["is_roll_bar"] = False
        roll_report = ContractRollReport(0, [], 0.0, 0.0)

    clean = tag_cme_sessions(clean)
    return clean, roll_report


def build_volume_bars(df: pd.DataFrame, volume_threshold: float) -> pd.DataFrame:
    """Aggregate time-indexed OHLCV bars into information-driven Volume Bars.

    Sampling by cumulative traded volume rather than wall-clock time synchronizes
    sampling rate with market arrival intensity (López de Prado Ch. 2), producing
    returns closer to i.i.d. Gaussian than fixed-clock bars.
    """
    if volume_threshold <= 0:
        raise ValueError("volume_threshold must be strictly positive.")

    bars: list[dict[str, object]] = []
    cum_vol = 0.0
    bar_open = np.nan
    bar_high = -np.inf
    bar_low = np.inf
    bar_vwap_num = 0.0

    for ts, row in df.iterrows():
        vol = float(row["volume"])
        if vol <= 0:
            continue
        if np.isnan(bar_open):
            bar_open = float(row["open"])
        bar_high = max(bar_high, float(row["high"]))
        bar_low = min(bar_low, float(row["low"]))
        typical_px = (float(row["high"]) + float(row["low"]) + float(row["close"])) / 3.0
        bar_vwap_num += typical_px * vol
        cum_vol += vol

        if cum_vol >= volume_threshold:
            bars.append(
                {
                    "timestamp": ts,
                    "open": bar_open,
                    "high": bar_high,
                    "low": bar_low,
                    "close": float(row["close"]),
                    "volume": cum_vol,
                    "vwap": bar_vwap_num / cum_vol,
                }
            )
            cum_vol = 0.0
            bar_open = np.nan
            bar_high = -np.inf
            bar_low = np.inf
            bar_vwap_num = 0.0

    if not bars:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "vwap"])
    return pd.DataFrame(bars).set_index("timestamp")
