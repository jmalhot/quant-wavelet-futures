"""Futures OHLCV data ingestion with local CSV caching and deterministic synthetic fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _normalize_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten potential MultiIndex columns returned by yfinance >= 0.2.50."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] for col in out.columns]
    col_map = {c: c.strip().lower().replace(" ", "_") for c in out.columns}
    out = out.rename(columns=col_map)
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Downloaded OHLCV dataframe missing columns: {missing}")
    out = out[required].copy()
    out.index = pd.to_datetime(out.index)
    out.index.name = "timestamp"
    return out.sort_index()


def load_futures_data(
    symbol: str = "ES=F",
    start: str = "2018-01-01",
    interval: str = "1d",
    period: str | None = None,
    cache_dir: str | Path = "data/raw",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load real CME futures OHLCV data (e.g., ES=F, NQ=F) with local CSV caching.

    Parameters
    ----------
    symbol:
        Yahoo Finance continuous futures ticker (e.g., ``"ES=F"`` or ``"NQ=F"``).
    start:
        Start date for daily history (ignored when ``period`` is specified).
    interval:
        Bar interval (``"1d"``, ``"1h"``, ``"15m"``).
    period:
        Optional yfinance lookback window for intraday intervals (e.g., ``"60d"``).
    cache_dir:
        Directory where CSV snapshots are cached for full reproducibility.
    force_refresh:
        If ``True``, bypasses local cache and downloads fresh bars.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    cache_file = cache_path / f"{safe_symbol}_{interval}.csv"

    if cache_file.exists() and not force_refresh:
        df = pd.read_csv(cache_file, index_col="timestamp")
        # Handle mixed DST timezone offsets (e.g., -04:00 / -05:00 on CME intraday feeds)
        idx = pd.to_datetime(df.index, utc=(interval != "1d"))
        df.index = pd.DatetimeIndex(idx, name="timestamp")
        return df.sort_index()

    import yfinance as yf

    kwargs: dict[str, object] = {
        "interval": interval,
        "progress": False,
        "auto_adjust": False,
    }
    if period is not None:
        kwargs["period"] = period
    else:
        kwargs["start"] = start

    raw = yf.download(symbol, **kwargs)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no rows for {symbol} ({interval}).")

    df = _normalize_yfinance_columns(raw)
    df.to_csv(cache_file)
    return df


def generate_synthetic_futures(
    n_bars: int = 1200,
    freq: str = "15min",
    seed: int = 42,
    inject_rolls: bool = True,
) -> pd.DataFrame:
    """Generate a realistic multi-regime synthetic ES-like futures OHLCV series.

    Includes:
    - Regime-switching drift & stochastic volatility (quiet trend, high-vol selloff, chop)
    - Multi-scale cyclical oscillations (ideal for validating wavelet MRA & CWT recovery)
    - Optional quarterly contract roll discontinuities for testing back-adjustment
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03 09:30:00", periods=n_bars, freq=freq, tz="America/New_York")

    t = np.arange(n_bars, dtype=np.float64)
    # Multi-scale latent signal: slow trend + medium swing cycle + fast noise
    regime_drift = np.where(
        t < n_bars * 0.35,
        0.00018,
        np.where(t < n_bars * 0.65, -0.00012, 0.00022),
    )
    regime_vol = np.where(
        (t >= n_bars * 0.35) & (t < n_bars * 0.65),
        0.0042,
        0.0021,
    )
    oscillation = 0.0012 * np.sin(2.0 * np.pi * t / 48.0) + 0.0006 * np.sin(
        2.0 * np.pi * t / 16.0
    )
    shocks = rng.normal(0.0, regime_vol, size=n_bars)
    log_returns = regime_drift + oscillation + shocks

    close = 4500.0 * np.exp(np.cumsum(log_returns))

    # Inject synthetic quarterly contract roll price jumps (~15-25 ES points)
    if inject_rolls and n_bars >= 400:
        for roll_idx in range(300, n_bars - 50, 300):
            close[roll_idx:] += rng.uniform(12.0, 22.0)

    open_px = np.roll(close, 1)
    open_px[0] = close[0] * (1.0 - 0.0005)
    bar_spread = np.abs(rng.normal(0.0, regime_vol * close * 0.65, size=n_bars))
    high = np.maximum(open_px, close) + bar_spread
    low = np.minimum(open_px, close) - bar_spread
    volume = rng.lognormal(mean=9.5, sigma=0.45, size=n_bars).astype(np.int64)

    return pd.DataFrame(
        {"open": open_px, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(idx, name="timestamp"),
    )
