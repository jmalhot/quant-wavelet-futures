"""Market regime segmentation and out-of-sample robustness evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


@dataclass(frozen=True)
class RegimeMetricRow:
    """Out-of-sample performance metrics sliced by market volatility or trend regime."""

    regime_axis: str  # "Volatility" | "Trend"
    regime_label: str
    n_samples: int
    directional_accuracy: float
    roc_auc: float
    mean_forward_return_bps: float
    signal_hit_rate: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def classify_market_regimes(
    close: pd.Series,
    vol_regime_pct: pd.Series,
) -> pd.DataFrame:
    """Classify each bar causally into Volatility and Trend market regimes."""
    ret_60 = np.log(close / close.shift(60))
    vol_regime = pd.Series("Normal Vol", index=close.index, dtype="object")
    vol_regime.loc[vol_regime_pct <= 0.33] = "Low Vol"
    vol_regime.loc[vol_regime_pct >= 0.67] = "High Vol"

    trend_regime = pd.Series("Sideways", index=close.index, dtype="object")
    trend_regime.loc[ret_60 >= 0.03] = "Bull Trend"
    trend_regime.loc[ret_60 <= -0.03] = "Bear / Selloff"

    return pd.DataFrame(
        {"vol_regime": vol_regime, "trend_regime": trend_regime},
        index=close.index,
    )


def evaluate_regime_robustness(
    oos_df: pd.DataFrame,
    close: pd.Series,
    vol_regime_pct: pd.Series,
) -> list[RegimeMetricRow]:
    """Slice concatenated out-of-sample predictions across Volatility and Trend regimes."""
    regimes = classify_market_regimes(close, vol_regime_pct).reindex(oos_df.index)
    merged = oos_df.join(regimes, how="left")

    rows: list[RegimeMetricRow] = []
    for axis_name, col_name in (("Volatility", "vol_regime"), ("Trend", "trend_regime")):
        for label, grp in merged.groupby(col_name):
            if len(grp) < 15:
                continue
            y_true = grp["y_bin"].to_numpy(dtype=int)
            p_long = grp["prob_long"].to_numpy(dtype=np.float64)
            y_pred = (p_long >= 0.5).astype(int)
            acc = float(accuracy_score(y_true, y_pred))
            auc = float(roc_auc_score(y_true, p_long)) if np.unique(y_true).size == 2 else 0.5

            # Directional signal PnL check on barrier realized returns
            sig = np.where(p_long >= 0.55, 1.0, np.where(p_long <= 0.45, -1.0, 0.0))
            active = sig != 0.0
            if np.any(active):
                strat_ret = sig[active] * grp["realized_ret"].to_numpy(dtype=np.float64)[active]
                mean_bps = float(np.mean(strat_ret) * 1e4)
                hit_rate = float(np.mean(strat_ret > 0.0))
            else:
                mean_bps = 0.0
                hit_rate = 0.5

            rows.append(
                RegimeMetricRow(
                    regime_axis=axis_name,
                    regime_label=str(label),
                    n_samples=int(len(grp)),
                    directional_accuracy=acc,
                    roc_auc=auc,
                    mean_forward_return_bps=mean_bps,
                    signal_hit_rate=hit_rate,
                )
            )
    return rows
