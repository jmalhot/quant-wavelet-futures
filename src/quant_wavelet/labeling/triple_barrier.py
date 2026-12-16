"""López de Prado Triple Barrier Method, Meta-Labeling, and concurrent sample uniqueness.

Reference: Marcos López de Prado, *Advances in Financial Machine Learning* (2018), Ch. 3-4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_wavelet.config import TripleBarrierConfig


def estimate_daily_volatility(close: pd.Series, span: int = 20) -> pd.Series:
    """Causal exponentially weighted volatility of 1-bar log returns."""
    log_ret = np.log(close).diff()
    return log_ret.ewm(span=span, min_periods=max(5, span // 2), adjust=False).std()


def apply_triple_barrier(
    close: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    cfg: TripleBarrierConfig | None = None,
) -> pd.DataFrame:
    """Generate path-dependent Triple Barrier labels with exact barrier-touch timestamps.

    For each entry bar ``t0``:
    - Upper barrier (Profit Take): ``+pt_mult * sigma[t0]``
    - Lower barrier (Stop Loss):   ``-sl_mult * sigma[t0]``
    - Vertical barrier (Timeout):  ``t0 + max_holding_bars``

    When intraday/bar ``high`` and ``low`` are supplied, checks intrabar barrier hits
    for higher realism (falling back to conservative close comparison if both barriers
    are breached inside the same bar).

    Returns a DataFrame indexed by ``t0`` with columns:
    - ``t1``: exact timestamp when the first barrier was touched (needed for Purged CV!)
    - ``label``: ``+1`` (upper hit / positive timeout), ``-1`` (lower hit / negative timeout),
      or ``0`` (timeout within ``[-min_ret, +min_ret]``)
    - ``barrier_type``: ``"pt"`` | ``"sl"`` | ``"vertical"``
    - ``realized_ret``: realized log return from ``t0`` to ``t1``
    - ``target_vol``: entry volatility ``sigma[t0]``
    - ``holding_bars``: number of bars elapsed until barrier touch
    """
    c = cfg or TripleBarrierConfig()
    close_arr = close.to_numpy(dtype=np.float64)
    high_arr = high.to_numpy(dtype=np.float64) if high is not None else close_arr
    low_arr = low.to_numpy(dtype=np.float64) if low is not None else close_arr
    idx = close.index
    n = len(close_arr)

    vol = estimate_daily_volatility(close, span=c.vol_span).to_numpy(dtype=np.float64)

    records: list[dict[str, object]] = []
    for i in range(n - 1):
        sigma = vol[i]
        if not np.isfinite(sigma) or sigma <= 1e-8:
            continue

        entry_px = close_arr[i]
        pt_level = c.pt_mult * sigma
        sl_level = -c.sl_mult * sigma
        max_j = min(i + c.max_holding_bars, n - 1)

        hit_j = max_j
        barrier_type = "vertical"
        label = 0
        realized_ret = float(np.log(close_arr[max_j] / entry_px))

        for j in range(i + 1, max_j + 1):
            up_ret = np.log(high_arr[j] / entry_px)
            dn_ret = np.log(low_arr[j] / entry_px)
            cl_ret = np.log(close_arr[j] / entry_px)

            hit_pt = up_ret >= pt_level
            hit_sl = dn_ret <= sl_level

            if hit_pt and not hit_sl:
                hit_j = j
                barrier_type = "pt"
                label = 1
                realized_ret = float(pt_level)
                break
            if hit_sl and not hit_pt:
                hit_j = j
                barrier_type = "sl"
                label = -1
                realized_ret = float(sl_level)
                break
            if hit_pt and hit_sl:
                # Both barriers breached intrabar: resolve conservatively via bar close direction
                hit_j = j
                if cl_ret >= 0:
                    barrier_type = "pt"
                    label = 1
                    realized_ret = float(cl_ret)
                else:
                    barrier_type = "sl"
                    label = -1
                    realized_ret = float(cl_ret)
                break

        if barrier_type == "vertical":
            if realized_ret > c.min_ret:
                label = 1
            elif realized_ret < -c.min_ret:
                label = -1
            else:
                label = 0

        records.append(
            {
                "timestamp": idx[i],
                "t1": idx[hit_j],
                "label": int(label),
                "barrier_type": barrier_type,
                "realized_ret": realized_ret,
                "target_vol": float(sigma),
                "holding_bars": int(hit_j - i),
            }
        )

    out = pd.DataFrame(records).set_index("timestamp")
    out["t1"] = pd.to_datetime(out["t1"])
    return out


def compute_sample_uniqueness(
    index: pd.DatetimeIndex,
    t1: pd.Series,
) -> pd.Series:
    """Compute López de Prado average sample uniqueness weights for overlapping labels.

    Because Triple Barrier spans ``[t0, t1]`` overlap across consecutive bars, i.i.d.
    training over-weights clustered regimes. Weighting each sample by its average
    uniqueness ``u_i = mean_{t in [t0_i, t1_i]} (1 / concurrency(t))`` restores effective
    sample independence during tree boosting.
    """
    pos_map = {ts: i for i, ts in enumerate(index)}
    n_bars = len(index)
    concurrency = np.zeros(n_bars, dtype=np.float64)

    spans: list[tuple[int, int]] = []
    for t0, end_ts in t1.items():
        i0 = pos_map.get(t0)
        i1 = pos_map.get(end_ts)
        if i0 is None:
            continue
        if i1 is None:
            i1 = int(index.searchsorted(end_ts, side="left"))
            i1 = min(i1, n_bars - 1)
        spans.append((i0, max(i0, i1)))
        concurrency[i0 : max(i0, i1) + 1] += 1.0

    inv_conc = np.divide(
        1.0, concurrency, out=np.zeros_like(concurrency), where=concurrency > 0.0
    )
    weights = np.empty(len(spans), dtype=np.float64)
    for k, (i0, i1) in enumerate(spans):
        weights[k] = float(np.mean(inv_conc[i0 : i1 + 1]))

    # Normalize so mean weight == 1.0 (keeps LightGBM min_child_weight scale intuitive)
    mean_w = float(np.mean(weights)) if weights.size > 0 else 1.0
    if mean_w > 0:
        weights /= mean_w
    return pd.Series(weights, index=t1.index, name="sample_weight")


def apply_meta_labeling(
    barrier_df: pd.DataFrame,
    primary_side: pd.Series,
) -> pd.DataFrame:
    """Construct Meta-Labeling targets ``{0, 1}`` conditioned on a primary directional signal.

    ``meta_label = 1`` if ``primary_side[t] * realized_ret[t] > 0`` (primary signal
    was profitable), else ``0``. Used to filter false breakouts and size positions.
    """
    aligned = barrier_df.join(primary_side.rename("primary_side"), how="inner")
    active = aligned[aligned["primary_side"] != 0].copy()
    side_ret = active["primary_side"] * active["realized_ret"]
    active["meta_label"] = (side_ret > 0.0).astype(np.int8)
    active["side_realized_ret"] = side_ret
    return active
