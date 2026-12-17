"""Strategy Confluence Framework & cost-aware out-of-sample futures execution simulator.

Combines four orthogonal signal pillars into a single bounded directional conviction
score in ``[-1, +1]`` with a Shannon Wavelet Entropy regime gate:
1. ML Calibrated Directional Edge (``s_ml``)
2. Wavelet Multi-Resolution Trend & Energy Conviction (``s_wavelet``)
3. Technical Momentum Alignment (``s_technical``)
4. Support / Resistance Proximity Filter (``s_sr``)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quant_wavelet.config import ConfluenceConfig


@dataclass(frozen=True)
class BacktestSummary:
    """Out-of-sample cost-adjusted futures strategy performance metrics."""

    n_oos_bars: int
    n_trades: int
    pct_time_in_market: float
    total_return_pct: float
    annualized_return_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float
    profit_factor: float
    win_rate_active_bars: float
    total_cost_bps: float
    buy_and_hold_return_pct: float
    buy_and_hold_sharpe: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_confluence_signals(
    oos_predictions: pd.DataFrame,
    features: pd.DataFrame,
    cfg: ConfluenceConfig | None = None,
) -> pd.DataFrame:
    """Compute Meta-Labeled Confluence pillar scores, entropy gate, and position target ``{-1, 0, +1}``."""
    c = cfg or ConfluenceConfig()
    feat = features.reindex(oos_predictions.index)

    # Primary wavelet fair-value pullback side: +1 when price dips below causal SWT curve, -1 above
    wav_res = feat["wav_residual_z"].to_numpy(dtype=np.float64)
    primary_side = -np.sign(wav_res)

    # 1) ML Meta-Labeling pillar: scales primary side by excess probability of success above 0.50
    p_meta = oos_predictions["prob_long"].to_numpy(dtype=np.float64)
    s_ml = primary_side * np.clip(2.0 * p_meta - 1.0, 0.0, 1.0)

    # 2) Wavelet pillar: pullback distance reinforced by macro A4/D4 energy dominance
    wav_raw = -0.60 * wav_res + 0.30 * feat["wav_low_to_high_energy"].to_numpy(dtype=np.float64)
    s_wav = np.tanh(wav_raw)

    # 3) Technical pillar: oversold mean-reversion confirmation (centered RSI + 3-bar pullback)
    tech_raw = -0.75 * feat["rsi_14_centered"].to_numpy(dtype=np.float64) - 0.25 * feat[
        "ret_3_volnorm"
    ].to_numpy(dtype=np.float64)
    s_tech = np.tanh(tech_raw)

    # 4) Support / Resistance pillar: favor entries near channel support, penalize chasing resistance
    donchian_20 = feat["donchian_pos_20"].to_numpy(dtype=np.float64)
    vwap_dist = feat["dist_to_vwap_20_atr"].to_numpy(dtype=np.float64)
    s_sr = np.tanh(1.0 * (0.5 - donchian_20) - 0.20 * vwap_dist)

    composite = (
        c.weight_ml * s_ml
        + c.weight_wavelet * s_wav
        + c.weight_technical * s_tech
        + c.weight_sr * s_sr
    )

    # Wavelet Shannon Entropy Gate: abstain when spectral energy is pure broadband noise
    entropy = feat["wav_shannon_entropy"].to_numpy(dtype=np.float64)
    entropy_gate = np.where(entropy <= c.max_entropy_gate, 1.0, 0.0)
    gated_score = composite * entropy_gate

    position = np.where(
        (p_meta >= c.meta_prob_long_gate) & (gated_score >= c.long_entry_threshold),
        1.0,
        np.where(
            (p_meta >= c.meta_prob_short_gate) & (gated_score <= c.short_entry_threshold),
            -1.0,
            0.0,
        ),
    )

    return pd.DataFrame(
        {
            "prob_meta": p_meta,
            "primary_side": primary_side,
            "s_ml": s_ml,
            "s_wavelet": s_wav,
            "s_technical": s_tech,
            "s_sr": s_sr,
            "entropy_gate": entropy_gate,
            "confluence_score": gated_score,
            "target_position": position,
        },
        index=oos_predictions.index,
    )


def run_futures_backtest(
    confluence_df: pd.DataFrame,
    close: pd.Series,
    cfg: ConfluenceConfig | None = None,
    periods_per_year: float = 252.0,
) -> tuple[pd.DataFrame, BacktestSummary]:
    """Simulate cost-adjusted 1-contract futures returns strictly out-of-sample.

    Execution realism:
    - Decision at bar ``t`` close applies to bar ``t+1`` return (1-bar shift: zero same-bar look-ahead).
    - Every position change incurs ``slippage_ticks * tick_size * point_value + commission`` per contract.
    """
    c = cfg or ConfluenceConfig()
    px = close.reindex(confluence_df.index).astype(np.float64)
    mkt_ret = px.pct_change().fillna(0.0).to_numpy(dtype=np.float64)

    # Strict 1-bar execution lag: signal computed at bar t earns return from t -> t+1
    pos_prev = pd.Series(confluence_df["target_position"]).shift(1).fillna(0.0).to_numpy(dtype=np.float64)
    turnover = np.abs(np.diff(np.insert(pos_prev, 0, 0.0)))

    # Transaction cost as fraction of contract notional (price * $50/pt for ES)
    notional = px.to_numpy(dtype=np.float64) * c.point_value_usd
    cost_per_side_usd = c.slippage_ticks * c.tick_size * c.point_value_usd + c.commission_per_side_usd
    cost_ret = turnover * (cost_per_side_usd / np.maximum(notional, 1.0))

    gross_ret = pos_prev * mkt_ret
    net_ret = gross_ret - cost_ret

    equity = np.cumprod(1.0 + net_ret)
    bh_equity = np.cumprod(1.0 + mkt_ret)

    n = len(net_ret)
    ann_factor = periods_per_year / max(n, 1)
    total_ret = float(equity[-1] - 1.0)
    ann_ret = float(equity[-1] ** ann_factor - 1.0) if equity[-1] > 0 else -1.0
    ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0
    sharpe = float((np.mean(net_ret) / max(np.std(net_ret, ddof=1), 1e-12)) * np.sqrt(periods_per_year))

    downside = net_ret[net_ret < 0.0]
    down_std = float(np.std(downside, ddof=1)) if downside.size > 1 else 1e-12
    sortino = float((np.mean(net_ret) / max(down_std, 1e-12)) * np.sqrt(periods_per_year))

    running_max = np.maximum.accumulate(equity)
    drawdown = (equity / running_max) - 1.0
    max_dd = float(np.min(drawdown))
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    gains = float(np.sum(net_ret[net_ret > 0.0]))
    losses = float(np.abs(np.sum(net_ret[net_ret < 0.0])))
    profit_factor = float(gains / max(losses, 1e-12))

    active_mask = pos_prev != 0.0
    win_rate = float(np.mean(net_ret[active_mask] > 0.0)) if np.any(active_mask) else 0.0
    n_trades = int(np.sum(turnover > 0.0))

    bh_ret = float(bh_equity[-1] - 1.0)
    bh_sharpe = float(
        (np.mean(mkt_ret) / max(np.std(mkt_ret, ddof=1), 1e-12)) * np.sqrt(periods_per_year)
    )

    curve_df = pd.DataFrame(
        {
            "close": px.to_numpy(dtype=np.float64),
            "position": pos_prev,
            "mkt_ret": mkt_ret,
            "net_ret": net_ret,
            "cost_ret": cost_ret,
            "strategy_equity": equity,
            "buy_hold_equity": bh_equity,
            "drawdown": drawdown,
        },
        index=confluence_df.index,
    )

    summary = BacktestSummary(
        n_oos_bars=int(n),
        n_trades=n_trades,
        pct_time_in_market=float(np.mean(active_mask) * 100.0),
        total_return_pct=total_ret * 100.0,
        annualized_return_pct=ann_ret * 100.0,
        annualized_vol_pct=ann_vol * 100.0,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown_pct=max_dd * 100.0,
        calmar_ratio=calmar,
        profit_factor=profit_factor,
        win_rate_active_bars=win_rate * 100.0,
        total_cost_bps=float(np.sum(cost_ret) * 1e4),
        buy_and_hold_return_pct=bh_ret * 100.0,
        buy_and_hold_sharpe=bh_sharpe,
    )
    return curve_df, summary
