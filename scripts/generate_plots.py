#!/usr/bin/env python3
"""Generate publication-grade analytical figures for README & technical documentation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_wavelet.config import PipelineConfig
from quant_wavelet.data import load_futures_data, preprocess_futures_ohlcv
from quant_wavelet.wavelets import cwt_scalogram, mra_decompose

# Institutional clean dark-slate aesthetic
BG_DARK = "#0D1117"
PANEL_BG = "#161B22"
GRID_CLR = "#262C36"
TEXT_MAIN = "#E6EDF3"
TEXT_MUTED = "#8B949E"
CYAN = "#58A6FF"
EMERALD = "#3FB950"
AMBER = "#D29922"
CORAL = "#F85149"
PURPLE = "#BC8CFF"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": GRID_CLR,
            "axes.labelcolor": TEXT_MAIN,
            "axes.titlecolor": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_MAIN,
            "grid.color": GRID_CLR,
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "legend.facecolor": PANEL_BG,
            "legend.edgecolor": GRID_CLR,
            "font.size": 10,
        }
    )


def plot_wavelet_mra_and_cwt(
    es_daily: pd.DataFrame, diag: pd.DataFrame, out_path: Path
) -> None:
    """Figure 1: Causal Wavelet Denoising, Multi-Resolution Bands (A4, D4..D1) & CWT Scalogram."""
    window = es_daily.tail(220).copy()
    diag_w = diag.reindex(window.index)
    close = window["close"].to_numpy(dtype=np.float64)
    log_ret = np.diff(np.log(close), prepend=np.log(close[0]))

    mra = mra_decompose(close, wavelet="sym4", level=4, mode="symmetric")
    cwt_res = cwt_scalogram(
        log_ret, scales=np.arange(2, 36, 1), wavelet="cmor1.5-1.0"
    )

    fig = plt.figure(figsize=(14, 10.5), dpi=160)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.8, 1.0, 1.0, 1.3], hspace=0.34)

    # Panel 1: Raw ES=F Close vs Strictly Causal Wavelet Denoised Trend
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(window.index, window["close"], color=TEXT_MUTED, lw=1.1, alpha=0.85, label="Raw ES=F Close")
    ax0.plot(
        diag_w.index,
        diag_w["wavelet_denoised_close"],
        color=CYAN,
        lw=2.0,
        label="Causal Shift-Invariant SWT Denoised (sym4, L=4, W=128, BayesShrink)",
    )
    ax0.plot(
        window.index,
        mra.approx_component,
        color=AMBER,
        lw=1.4,
        ls="--",
        alpha=0.9,
        label="MRA Macro Trend Component (A4)",
    )
    ax0.set_title(
        "E-mini S&P 500 Futures (ES=F) — Causal Wavelet Denoising, Multi-Resolution Decomposition & CWT Scalogram",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax0.set_ylabel("Price (Points)")
    ax0.grid(True)
    ax0.legend(loc="upper left", frameon=True, fontsize=9)

    # Panel 2: Medium-Horizon Swing Cycles (D4 + D3)
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.plot(window.index, mra.detail_components[4], color=EMERALD, lw=1.3, label="Detail D4 (16-32 bar swing cycle)")
    ax1.plot(window.index, mra.detail_components[3], color=PURPLE, lw=1.1, alpha=0.85, label="Detail D3 (8-16 bar cycle)")
    ax1.axhline(0.0, color=TEXT_MUTED, lw=0.7, alpha=0.5)
    ax1.set_ylabel("Swing MRA (pts)")
    ax1.grid(True)
    ax1.legend(loc="upper left", ncol=2, fontsize=9)

    # Panel 3: High-Frequency Microstructure Noise (D2 + D1)
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    ax2.plot(window.index, mra.detail_components[2], color=AMBER, lw=1.0, alpha=0.85, label="Detail D2 (4-8 bar oscillation)")
    ax2.plot(window.index, mra.detail_components[1], color=CORAL, lw=0.9, alpha=0.8, label="Detail D1 (2-4 bar microstructure noise)")
    ax2.axhline(0.0, color=TEXT_MUTED, lw=0.7, alpha=0.5)
    ax2.set_ylabel("Noise MRA (pts)")
    ax2.grid(True)
    ax2.legend(loc="upper left", ncol=2, fontsize=9)

    # Panel 4: Complex Morlet CWT Scalogram
    ax3 = fig.add_subplot(gs[3], sharex=ax0)
    log_power = np.log10(cwt_res.power + 1e-10)
    im = ax3.pcolormesh(
        window.index,
        cwt_res.periods,
        log_power,
        shading="auto",
        cmap="magma",
    )
    ax3.set_ylabel("Cycle Period (bars)")
    ax3.set_xlabel("Date (Recent 220 Trading Days)")
    ax3.set_title("Complex Morlet CWT Time-Frequency Power Scalogram (log10 |W(s, t)|^2)", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax3, pad=0.012, aspect=14)
    cbar.set_label("log10 Power", fontsize=8.5)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.savefig(out_path, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)


def plot_idwt_integrity(results: dict, out_path: Path) -> None:
    """Figure 2: IDWT/ISWT Round-Trip Error Matrix & Wavelet Family Selection Benchmark."""
    rows = results["idwt_audit"]["rows"]
    f64 = [r for r in rows if r["dtype"] == "float64"]

    # Group by (transform, wavelet) taking worst max_abs_error across lengths/modes
    grouped: dict[str, float] = {}
    for r in f64:
        key = f"{r['transform'].split('/')[0]}:{r['wavelet']}"
        grouped[key] = max(grouped.get(key, 0.0), r["max_abs_error"])

    keys = list(grouped.keys())
    errs = [max(grouped[k], 1e-16) for k in keys]

    fam_rows = results["wavelet_family_benchmark"]
    fam_l3 = [r for r in fam_rows if r["level"] == 3]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)

    colors = [CYAN if k.startswith("DWT") else PURPLE for k in keys]
    bars = ax0.barh(keys, errs, color=colors, edgecolor=BG_DARK, height=0.65)
    ax0.set_xscale("log")
    ax0.axvline(1e-9, color=CORAL, ls="--", lw=1.6, label="Strict CI Tolerance (1e-9)")
    ax0.set_xlim(1e-16, 1e-7)
    ax0.set_xlabel("Worst Max Absolute Error L_inf across lengths {64, 127, 256, 509}")
    ax0.set_title("IDWT & ISWT Round-Trip Reconstruction Integrity (float64)", fontweight="bold")
    ax0.grid(True, axis="x")
    ax0.legend(loc="lower right", fontsize=9)
    for bar, val in zip(bars, errs):
        ax0.text(val * 1.4, bar.get_y() + bar.get_height() / 2, f"{val:.1e}", va="center", fontsize=8.5, color=TEXT_MAIN)

    # Right panel: Family Benchmark (SNR vs Causal Smoothness Reduction at Level 3)
    snrs = [r["snr_db"] for r in fam_l3]
    smooths = [r["smoothness_reduction"] * 100.0 for r in fam_l3]
    lag_corrs = [r["causal_edge_lag_corr"] for r in fam_l3]
    names = [r["wavelet"] for r in fam_l3]

    sc = ax1.scatter(
        smooths,
        snrs,
        c=lag_corrs,
        cmap="viridis",
        s=150,
        edgecolors=TEXT_MAIN,
        linewidths=1.0,
        zorder=4,
    )
    for nm, x, y in zip(names, smooths, snrs):
        weight = "bold" if nm == "sym4" else "normal"
        col = CYAN if nm == "sym4" else TEXT_MAIN
        if nm == "sym4":
            xytext = (-108, -14)
        elif nm == "coif2":
            xytext = (-44, 6)
        elif nm == "sym8":
            xytext = (-44, 6)
        else:
            xytext = (8, 4)
        ax1.annotate(
            f"{nm}" + (" (selected)" if nm == "sym4" else ""),
            (x, y),
            xytext=xytext,
            textcoords="offset points",
            fontsize=9,
            fontweight=weight,
            color=col,
        )
    ax1.set_xlim(-3, max(smooths) + 8)
    ax1.set_ylim(min(snrs) - 0.8, max(snrs) + 0.8)
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("Causal Edge Lag Correlation (higher = less lag)", fontsize=8.5)
    ax1.set_xlabel("High-Frequency Roughness Reduction (%)")
    ax1.set_ylabel("Causal Denoising SNR (dB)")
    ax1.set_title("Wavelet Family Trade-Off (Level 3, W=128)", fontweight="bold")
    ax1.grid(True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)


def plot_triple_barrier(
    es_daily: pd.DataFrame, barriers: pd.DataFrame, out_path: Path
) -> None:
    """Figure 3: Triple Barrier Method labeling showcase on ES=F."""
    window = es_daily.tail(150).copy()
    sub_b = barriers.reindex(window.index).dropna()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160, gridspec_kw={"width_ratios": [2.2, 1.0]})

    ax0.plot(window.index, window["close"], color=TEXT_MAIN, lw=1.3, alpha=0.9, label="ES=F Close")
    long_pts = sub_b[sub_b["label"] == 1]
    short_pts = sub_b[sub_b["label"] == -1]
    neutral_pts = sub_b[sub_b["label"] == 0]

    ax0.scatter(
        long_pts.index,
        window.loc[long_pts.index, "close"],
        color=EMERALD,
        marker="^",
        s=34,
        alpha=0.9,
        label=f"Upper / +1 ({len(long_pts)})",
        zorder=4,
    )
    ax0.scatter(
        short_pts.index,
        window.loc[short_pts.index, "close"],
        color=CORAL,
        marker="v",
        s=34,
        alpha=0.9,
        label=f"Lower / -1 ({len(short_pts)})",
        zorder=4,
    )
    if len(neutral_pts) > 0:
        ax0.scatter(
            neutral_pts.index,
            window.loc[neutral_pts.index, "close"],
            color=AMBER,
            marker="o",
            s=22,
            alpha=0.8,
            label=f"Vertical Neutral / 0 ({len(neutral_pts)})",
            zorder=3,
        )

    # Draw 3 concrete Triple Barrier boxes to illustrate dynamic volatility scaling
    sample_positions = [20, 68, 112]
    for pos in sample_positions:
        if pos >= len(sub_b):
            continue
        t0 = sub_b.index[pos]
        row = sub_b.iloc[pos]
        t1 = pd.Timestamp(row["t1"])
        px0 = float(window.loc[t0, "close"])
        sig = float(row["target_vol"])
        up = px0 * np.exp(1.5 * sig)
        dn = px0 * np.exp(-1.5 * sig)
        if t1 in window.index:
            ax0.plot([t0, t1], [up, up], color=EMERALD, ls="--", lw=1.3)
            ax0.plot([t0, t1], [dn, dn], color=CORAL, ls="--", lw=1.3)
            ax0.plot([t1, t1], [dn, up], color=AMBER, ls=":", lw=1.3)

    ax0.set_title("Triple Barrier Labeling on ES=F (Dynamic +/- 1.5 sigma Barriers, H=10 Bars)", fontweight="bold")
    ax0.set_ylabel("ES=F Price (Points)")
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax0.grid(True)
    ax0.legend(loc="upper left", fontsize=9)

    # Right panel: Full-dataset barrier hit breakdown
    bt_counts = barriers["barrier_type"].value_counts()
    order = ["pt", "sl", "vertical"]
    labels = ["Profit Take\n(Upper)", "Stop Loss\n(Lower)", "Vertical\n(Timeout)"]
    vals = [int(bt_counts.get(k, 0)) for k in order]
    bar_cols = [EMERALD, CORAL, AMBER]
    bars = ax1.bar(labels, vals, color=bar_cols, width=0.55, edgecolor=BG_DARK)
    for b, v in zip(bars, vals):
        pct = 100.0 * v / max(sum(vals), 1)
        ax1.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, max(vals) * 1.22)
    ax1.set_ylabel("Number of Labeled Events")
    ax1.set_title("Full-History Barrier Resolution (2018-2026)", fontweight="bold")
    ax1.grid(True, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)


def plot_oos_and_regimes(
    results: dict, curve_df: pd.DataFrame, imp_df: pd.DataFrame, out_path: Path
) -> None:
    """Figure 4: Walk-Forward OOS Equity, Leakage Ablation, Feature Importance & Regime Robustness."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160)
    ax_eq, ax_leak, ax_imp, ax_reg = axes.ravel()

    # 1) Walk-Forward OOS Equity Curve & Drawdown
    bt = results["confluence_backtest"]
    ax_eq.plot(
        curve_df.index,
        curve_df["strategy_equity"],
        color=CYAN,
        lw=2.0,
        label=f"Confluence Strategy OOS (Sharpe {bt['sharpe_ratio']:.2f}, MaxDD {bt['max_drawdown_pct']:.1f}%)",
    )
    ax_eq.plot(
        curve_df.index,
        curve_df["buy_hold_equity"],
        color=TEXT_MUTED,
        lw=1.3,
        ls="--",
        label=f"ES=F Buy & Hold (Sharpe {bt['buy_and_hold_sharpe']:.2f})",
    )
    ax_eq.set_title("Walk-Forward OOS Equity (Cost & Slippage Adjusted)", fontweight="bold", fontsize=11)
    ax_eq.set_ylabel("Growth of $1")
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_eq.grid(True)
    ax_eq.legend(loc="upper left", fontsize=8.8)

    # 2) Causal vs Non-Causal Leaky Wavelet Ablation (Look-Ahead Bias Proof)
    leak = results["leakage_audits"]["causal_vs_leaky_wavelet"]
    wf_auc = results["validation"]["walk_forward_summary"]["roc_auc"]
    pkf_auc = results["validation"]["purged_cv"]["roc_auc"]
    cats = [
        "Purged 5-Fold\n(Causal Full)",
        "Walk-Forward\n(Causal Full)",
        "Causal Wavelet\nOnly (Honest)",
        "Non-Causal Full-Series\nWavelet (LEAKY!)",
    ]
    vals = [pkf_auc, wf_auc, leak["causal_wavelet_auc"], leak["non_causal_leaky_wavelet_auc"]]
    cols = [CYAN, EMERALD, PURPLE, CORAL]
    bars = ax_leak.bar(cats, vals, color=cols, width=0.55, edgecolor=BG_DARK)
    ax_leak.axhline(0.50, color=TEXT_MUTED, ls=":", lw=1.0)
    ax_leak.set_ylim(0.40, max(vals) + 0.12)
    ax_leak.set_ylabel("Out-of-Sample ROC-AUC")
    ax_leak.set_title("Leakage Audit: Causal vs Non-Causal Wavelet Trap", fontweight="bold", fontsize=11)
    ax_leak.grid(True, axis="y")
    for b, v in zip(bars, vals):
        ax_leak.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # 3) Top 12 LightGBM Gain Feature Importances (highlighting Wavelet features)
    top12 = imp_df.head(12).iloc[::-1]
    feat_cols = [CYAN if (f.startswith("wav_") or f.startswith("cwt_")) else AMBER for f in top12["feature"]]
    ax_imp.barh(top12["feature"], top12["mean_normalized_gain"] * 100.0, color=feat_cols, height=0.68)
    ax_imp.set_xlabel("Mean Normalized Gain Share Across Walk-Forward Folds (%)")
    ax_imp.set_title("Top 12 OOS Features (Cyan = Wavelet/CWT, Amber = Tech/S&R)", fontweight="bold", fontsize=11)
    ax_imp.grid(True, axis="x")

    # 4) Market Regime Robustness
    reg_rows = results["regime_robustness"]
    reg_labels = [f"{r['regime_label']}\n(n={r['n_samples']})" for r in reg_rows]
    reg_accs = [r["directional_accuracy"] * 100.0 for r in reg_rows]
    reg_aucs = [r["roc_auc"] * 100.0 for r in reg_rows]
    x = np.arange(len(reg_labels))
    w = 0.36
    ax_reg.bar(x - w / 2, reg_aucs, width=w, color=CYAN, label="ROC-AUC (%)")
    ax_reg.bar(x + w / 2, reg_accs, width=w, color=EMERALD, label="Directional Acc (%)")
    ax_reg.axhline(50.0, color=TEXT_MUTED, ls=":", lw=1.0)
    ax_reg.set_xticks(x)
    ax_reg.set_xticklabels(reg_labels, fontsize=8.5)
    ax_reg.set_ylim(35, max(max(reg_aucs), max(reg_accs)) + 10)
    ax_reg.set_ylabel("Score (%)")
    ax_reg.set_title("OOS Robustness Across Volatility & Trend Regimes", fontweight="bold", fontsize=11)
    ax_reg.grid(True, axis="y")
    ax_reg.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout(pad=2.0, w_pad=2.6, h_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)


def main() -> None:
    _apply_style()
    cfg = PipelineConfig(
        data_dir=ROOT / "data" / "raw",
        artifacts_dir=ROOT / "artifacts",
        docs_dir=ROOT / "docs",
    )
    img_dir = cfg.docs_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    results = json.loads((cfg.artifacts_dir / "pipeline_results.json").read_text(encoding="utf-8"))
    es_raw = load_futures_data(symbol=cfg.symbol, start=cfg.start_date, interval="1d", cache_dir=cfg.data_dir)
    es_daily, _ = preprocess_futures_ohlcv(es_raw, adjust_rolls=True)

    diag = pd.read_csv(cfg.artifacts_dir / "wavelet_diagnostics.csv", index_col=0, parse_dates=True)
    barriers = pd.read_csv(cfg.artifacts_dir / "triple_barrier_events.csv", index_col=0, parse_dates=True)
    curve_df = pd.read_csv(cfg.artifacts_dir / "oos_equity_curve.csv", index_col=0, parse_dates=True)
    imp_df = pd.read_csv(cfg.artifacts_dir / "feature_importance.csv")

    plot_wavelet_mra_and_cwt(es_daily, diag, img_dir / "wavelet_mra_denoising.png")
    plot_idwt_integrity(results, img_dir / "idwt_roundtrip_integrity.png")
    plot_triple_barrier(es_daily, barriers, img_dir / "triple_barrier_labels.png")
    plot_oos_and_regimes(results, curve_df, imp_df, img_dir / "oos_validation_and_regimes.png")
    print(f"Generated 4 showcase figures in {img_dir}")


if __name__ == "__main__":
    main()
