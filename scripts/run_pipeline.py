#!/usr/bin/env python3
"""End-to-end Quant ML & Wavelet Futures Pipeline Runner.

Executes on real CME futures data (ES=F daily, ES=F 15m intraday, NQ=F daily):
1. Futures ingestion, roll-gap detection/Panama back-adjustment, CME session tagging
2. Exhaustive IDWT & ISWT round-trip integrity suite + Parseval conservation report
3. Wavelet family & level benchmark (db2..coif2, levels 2..4)
4. Strictly causal multi-resolution DWT + CWT + technical/S&R feature engineering
5. Bit-exact causal future-perturbation leakage audit + Causal-vs-Leaky ablation
6. López de Prado Triple Barrier Method labeling + Meta-Labeling + sample uniqueness
7. Purged 5-Fold CV + Expanding Walk-Forward OOS validation + zero-overlap purge proof
8. Model comparison (LightGBM vs XGBoost vs Logistic) & Feature Ablation (Wavelet vs Tech)
9. Cross-instrument generalization test (ES=F trained -> NQ=F out-of-sample evaluation)
10. Confluence Framework + realistic futures cost-adjusted OOS backtest & Regime audit
11. Production ONNX export (zipmap=False) + Python/ORT parity + latency + C# contracts
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_wavelet.config import PipelineConfig
from quant_wavelet.data import load_futures_data, preprocess_futures_ohlcv
from quant_wavelet.export import export_lgbm_to_onnx
from quant_wavelet.features import build_feature_matrix
from quant_wavelet.labeling import apply_triple_barrier
from quant_wavelet.modeling import (
    compute_confluence_signals,
    fit_production_model,
    run_feature_ablation,
    run_futures_backtest,
    run_meta_labeling_validation,
    run_model_comparison,
    run_purged_cv_evaluation,
    run_walk_forward_lgbm,
)
from quant_wavelet.modeling.trainer import prepare_modeling_dataset
from quant_wavelet.validation import (
    evaluate_regime_robustness,
    run_causal_perturbation_audit,
    run_causal_vs_leaky_wavelet_ablation,
    run_purge_overlap_audit,
)
from quant_wavelet.wavelets import (
    benchmark_wavelet_families,
    format_idwt_markdown_report,
    run_full_idwt_integrity_suite,
)


def main() -> None:
    cfg = PipelineConfig(
        data_dir=ROOT / "data" / "raw",
        artifacts_dir=ROOT / "artifacts",
        docs_dir=ROOT / "docs",
    )
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.docs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("QUANT ML & WAVELET FUTURES PIPELINE (ES=F / NQ=F -> ONNX -> C#/.NET)")
    print("=" * 78)

    # 1. Load & preprocess real CME futures feeds
    print("\n[1/10] Loading & preprocessing real CME futures OHLCV data...")
    es_daily_raw = load_futures_data(
        symbol=cfg.symbol, start=cfg.start_date, interval="1d", cache_dir=cfg.data_dir
    )
    es_daily, roll_report_es = preprocess_futures_ohlcv(es_daily_raw, adjust_rolls=True)

    es_15m_raw = load_futures_data(
        symbol=cfg.symbol, period="60d", interval="15m", cache_dir=cfg.data_dir
    )
    es_15m, roll_report_15m = preprocess_futures_ohlcv(es_15m_raw, adjust_rolls=False)

    nq_daily_raw = load_futures_data(
        symbol=cfg.secondary_symbol, start=cfg.start_date, interval="1d", cache_dir=cfg.data_dir
    )
    nq_daily, roll_report_nq = preprocess_futures_ohlcv(nq_daily_raw, adjust_rolls=True)

    print(
        f"  ES=F Daily : {len(es_daily):,} bars ({es_daily.index.min().date()} -> {es_daily.index.max().date()}), "
        f"rolls adjusted={roll_report_es.n_rolls_detected}"
    )
    print(
        f"  ES=F 15m   : {len(es_15m):,} bars (RTH share={es_15m['is_rth'].mean()*100:.1f}%)"
    )
    print(
        f"  NQ=F Daily : {len(nq_daily):,} bars ({nq_daily.index.min().date()} -> {nq_daily.index.max().date()})"
    )

    # 2. IDWT & ISWT Round-Trip Integrity Audit
    print("\n[2/10] Running IDWT & ISWT round-trip numerical integrity matrix...")
    idwt_rows = run_full_idwt_integrity_suite(es_daily["close"].to_numpy(dtype=np.float64))
    n_pass = sum(1 for r in idwt_rows if r.passed)
    f64_max_err = max(r.max_abs_error for r in idwt_rows if r.dtype == "float64")
    idwt_md = format_idwt_markdown_report(idwt_rows, instrument=cfg.symbol)
    (cfg.docs_dir / "IDWT_VERIFICATION_REPORT.md").write_text(idwt_md, encoding="utf-8")
    print(f"  IDWT/ISWT Audit: {n_pass}/{len(idwt_rows)} PASS | worst float64 L_inf={f64_max_err:.2e}")

    # 3. Wavelet Family & Level Selection Benchmark
    print("\n[3/10] Benchmarking wavelet families & decomposition levels...")
    fam_bench = benchmark_wavelet_families(
        np.log(es_daily["close"].to_numpy(dtype=np.float64)),
        window_size=cfg.wavelet.window_size,
        mode=cfg.wavelet.mode,
        threshold_rule=cfg.wavelet.threshold_rule,
    )
    best_fam = sorted(
        fam_bench, key=lambda r: (r.snr_db + 10.0 * r.causal_edge_lag_corr), reverse=True
    )[:3]
    for row in best_fam:
        print(
            f"  Top candidate: {row.wavelet:5s} L={row.level} | SNR={row.snr_db:5.1f} dB | "
            f"SmoothRed={row.smoothness_reduction*100:5.1f}% | LagCorr={row.causal_edge_lag_corr:.3f} | "
            f"IDWT_err={row.idwt_max_abs_err:.1e}"
        )

    # 4. Strictly Causal Feature Engineering
    print("\n[4/10] Computing strictly causal DWT + CWT + technical + S/R features...")
    feat_out = build_feature_matrix(es_daily, wavelet_cfg=cfg.wavelet)
    nq_feat_out = build_feature_matrix(nq_daily, wavelet_cfg=cfg.wavelet)
    print(f"  Engineered {len(feat_out.feature_names)} scale-invariant causal features.")

    # 5. Triple Barrier Method Labeling
    print("\n[5/10] Generating Triple Barrier Method labels & sample uniqueness weights...")
    barriers_es = apply_triple_barrier(
        close=es_daily["close"], high=es_daily["high"], low=es_daily["low"], cfg=cfg.barrier
    )
    barriers_nq = apply_triple_barrier(
        close=nq_daily["close"], high=nq_daily["high"], low=nq_daily["low"], cfg=cfg.barrier
    )
    label_counts = barriers_es["label"].value_counts().to_dict()
    barrier_counts = barriers_es["barrier_type"].value_counts().to_dict()
    print(f"  ES=F Label distribution   : {label_counts}")
    print(f"  ES=F Barrier touch types  : {barrier_counts}")

    X_es, y_es, t1_es, ret_es, sw_es = prepare_modeling_dataset(
        feat_out.features, barriers_es, es_daily.index
    )
    X_nq, y_nq, t1_nq, ret_nq, sw_nq = prepare_modeling_dataset(
        nq_feat_out.features, barriers_nq, nq_daily.index
    )

    # 6. Automated Leakage & Look-Ahead Bias Audit
    print("\n[6/10] Running automated Look-Ahead Bias & Leakage Audit...")
    causal_audit = run_causal_perturbation_audit(es_daily.tail(450), wavelet_cfg=cfg.wavelet)
    leaky_ablation = run_causal_vs_leaky_wavelet_ablation(
        es_daily, feat_out.features, barriers_es["label"], barriers_es["t1"], wavelet_cfg=cfg.wavelet
    )
    print(
        f"  Future-Perturbation Audit : {'PASS' if causal_audit.passed else 'FAIL'} "
        f"(max_delta={causal_audit.max_abs_delta_before_cutoff:.1e} across {causal_audit.n_features_checked} features)"
    )
    print(
        f"  Causal vs Leaky Wavelet   : Causal AUC={leaky_ablation.causal_wavelet_auc:.4f} vs "
        f"Leaky Non-Causal AUC={leaky_ablation.non_causal_leaky_wavelet_auc:.4f} "
        f"(fake inflation={leaky_ablation.artificial_auc_inflation:+.4f})"
    )

    # 7. Purged 5-Fold CV & Expanding Walk-Forward Validation
    print("\n[7/10] Running Purged K-Fold CV & Expanding Walk-Forward OOS validation...")
    purged_summary, purged_splits = run_purged_cv_evaluation(
        X_es, y_es, t1_es, ret_es, sw_es, val_cfg=cfg.validation, random_seed=cfg.random_seed
    )
    wf_art = run_walk_forward_lgbm(
        X_es, y_es, t1_es, ret_es, sw_es, val_cfg=cfg.validation, random_seed=cfg.random_seed
    )
    purge_audit_pkf = run_purge_overlap_audit(X_es.index, t1_es, purged_splits, "PurgedKFold")
    purge_audit_wf = run_purge_overlap_audit(X_es.index, t1_es, wf_art.splits, "WalkForward")

    print(
        f"  Purged 5-Fold CV          : AUC={purged_summary.roc_auc:.4f} | Acc={purged_summary.accuracy:.4f} | "
        f"Overlaps={purge_audit_pkf.overlapping_pairs_found} ({'PASS' if purge_audit_pkf.passed else 'FAIL'})"
    )
    print(
        f"  Walk-Forward OOS ({len(wf_art.splits)} folds): AUC={wf_art.summary.roc_auc:.4f} | "
        f"Acc={wf_art.summary.accuracy:.4f} | Brier={wf_art.summary.brier_score:.4f} | "
        f"IC={wf_art.summary.information_coeff:+.4f} | Overlaps={purge_audit_wf.overlapping_pairs_found}"
    )

    # 8. Model Comparison, Feature Ablation & Meta-Labeling
    print("\n[8/10] Running Model Comparison, Feature Ablation & Meta-Labeling...")
    model_comp = run_model_comparison(
        X_es, y_es, t1_es, ret_es, sw_es, val_cfg=cfg.validation, random_seed=cfg.random_seed
    )
    ablation_rows = run_feature_ablation(
        feat_out.features, barriers_es, es_daily.index, val_cfg=cfg.validation, random_seed=cfg.random_seed
    )
    meta_summary = run_meta_labeling_validation(
        feat_out.features, barriers_es, es_daily.index, val_cfg=cfg.validation, random_seed=cfg.random_seed
    )
    for m in model_comp:
        print(f"  Model    | {m.name:36s} | AUC={m.roc_auc:.4f} | Acc={m.accuracy:.4f} | IC={m.information_coeff:+.4f}")
    for a in ablation_rows:
        print(f"  Ablation | {a.name:50s} | AUC={a.roc_auc:.4f} | Acc={a.accuracy:.4f}")
    print(
        f"  Meta-Lbl | {meta_summary.name:50s} | AUC={meta_summary.roc_auc:.4f} | Acc={meta_summary.accuracy:.4f}"
    )

    # 9. Confluence Framework, Regime Robustness & Cross-Instrument NQ=F Check
    print("\n[9/10] Evaluating Confluence Strategy OOS Backtest, Regimes & Cross-Instrument NQ=F...")
    confluence_df = compute_confluence_signals(
        wf_art.oos_predictions, feat_out.features, cfg=cfg.confluence
    )
    curve_df, bt_summary = run_futures_backtest(
        confluence_df, es_daily["close"], cfg=cfg.confluence, periods_per_year=252.0
    )
    regime_rows = evaluate_regime_robustness(
        wf_art.oos_predictions, es_daily["close"], feat_out.features["vol_regime_pct_60"]
    )
    print(
        f"  OOS Strategy (Cost-Adj)   : Return={bt_summary.total_return_pct:+.2f}% | "
        f"Sharpe={bt_summary.sharpe_ratio:.2f} | Sortino={bt_summary.sortino_ratio:.2f} | "
        f"MaxDD={bt_summary.max_drawdown_pct:.2f}% | PF={bt_summary.profit_factor:.2f} | "
        f"Trades={bt_summary.n_trades} | TimeInMkt={bt_summary.pct_time_in_market:.1f}%"
    )
    print(
        f"  ES=F Buy & Hold Benchmark : Return={bt_summary.buy_and_hold_return_pct:+.2f}% | "
        f"Sharpe={bt_summary.buy_and_hold_sharpe:.2f}"
    )

    # Cross-instrument transfer check: fit on ES=F up to last 20% of dates, test zero-shot on NQ=F
    cutoff_date = X_es.index[int(len(X_es) * 0.75)]
    es_train_mask = (X_es.index < cutoff_date) & (t1_es < cutoff_date)
    transfer_model = fit_production_model(
        X_es.loc[es_train_mask], y_es.loc[es_train_mask], sw_es.loc[es_train_mask], random_seed=cfg.random_seed
    )
    nq_oos_mask = X_nq.index >= cutoff_date
    nq_probs = transfer_model.predict_proba(X_nq.loc[nq_oos_mask].to_numpy(dtype=np.float32))[:, 1]
    from sklearn.metrics import accuracy_score, roc_auc_score

    nq_transfer_auc = float(roc_auc_score(y_nq.loc[nq_oos_mask], nq_probs))
    nq_transfer_acc = float(accuracy_score(y_nq.loc[nq_oos_mask], (nq_probs >= 0.5).astype(int)))
    print(
        f"  Zero-Shot ES->NQ Transfer : OOS N={int(nq_oos_mask.sum())} | "
        f"AUC={nq_transfer_auc:.4f} | Acc={nq_transfer_acc:.4f}"
    )

    # 10. Production Model Fit + ONNX Export & Numerical Parity Verification
    print("\n[10/10] Exporting Production LightGBM -> ONNX & verifying Python<->ORT parity...")
    prod_model = fit_production_model(X_es, y_es, sw_es, random_seed=cfg.random_seed)
    onnx_report = export_lgbm_to_onnx(
        model=prod_model,
        X_verify=X_es.loc[wf_art.oos_predictions.index],
        output_dir=cfg.artifacts_dir,
        wavelet_cfg=cfg.wavelet,
        confluence_cfg=cfg.confluence,
    )
    print(
        f"  ONNX Parity Audit         : {'PASS' if onnx_report.passed else 'FAIL'} | "
        f"max_abs_diff={onnx_report.max_abs_prob_diff:.2e} | "
        f"label_agree={onnx_report.label_agreement_pct:.2f}% | "
        f"latency_median={onnx_report.latency_median_us:.1f} us (p99={onnx_report.latency_p99_us:.1f} us)"
    )

    # Save structured quantitative results JSON for plotting, docs, and reproducibility
    results_payload = {
        "datasets": {
            "es_daily_bars": len(es_daily),
            "es_daily_start": str(es_daily.index.min().date()),
            "es_daily_end": str(es_daily.index.max().date()),
            "es_15m_bars": len(es_15m),
            "es_15m_rth_pct": float(es_15m["is_rth"].mean() * 100.0),
            "nq_daily_bars": len(nq_daily),
            "roll_report_es": asdict(roll_report_es),
        },
        "idwt_audit": {
            "total_cases": len(idwt_rows),
            "passed_cases": n_pass,
            "worst_float64_max_abs_err": f64_max_err,
            "worst_float64_rel_l2": max(r.relative_l2_error for r in idwt_rows if r.dtype == "float64"),
            "rows": [r.to_dict() for r in idwt_rows],
        },
        "wavelet_family_benchmark": [asdict(r) for r in fam_bench],
        "triple_barrier": {
            "label_counts": {str(k): int(v) for k, v in label_counts.items()},
            "barrier_types": {str(k): int(v) for k, v in barrier_counts.items()},
            "mean_holding_bars": float(barriers_es["holding_bars"].mean()),
        },
        "leakage_audits": {
            "causal_perturbation": causal_audit.to_dict(),
            "purge_pkf": purge_audit_pkf.to_dict(),
            "purge_wf": purge_audit_wf.to_dict(),
            "causal_vs_leaky_wavelet": leaky_ablation.to_dict(),
        },
        "validation": {
            "purged_cv": purged_summary.to_dict(),
            "walk_forward_summary": wf_art.summary.to_dict(),
            "walk_forward_folds": wf_art.fold_metrics,
            "model_comparison": [m.to_dict() for m in model_comp],
            "feature_ablation": [a.to_dict() for a in ablation_rows],
            "meta_labeling": meta_summary.to_dict(),
            "cross_instrument_es_to_nq": {
                "cutoff_date": str(cutoff_date.date()),
                "n_oos_samples": int(nq_oos_mask.sum()),
                "roc_auc": nq_transfer_auc,
                "accuracy": nq_transfer_acc,
            },
        },
        "top_features": wf_art.feature_importance.head(15).to_dict(orient="records"),
        "regime_robustness": [r.to_dict() for r in regime_rows],
        "confluence_backtest": bt_summary.to_dict(),
        "onnx_export": onnx_report.to_dict(),
    }
    (cfg.artifacts_dir / "pipeline_results.json").write_text(
        json.dumps(results_payload, indent=2), encoding="utf-8"
    )

    # Save OOS curve + diagnostics for plotting
    curve_df.to_csv(cfg.artifacts_dir / "oos_equity_curve.csv")
    feat_out.diagnostics.to_csv(cfg.artifacts_dir / "wavelet_diagnostics.csv")
    barriers_es.to_csv(cfg.artifacts_dir / "triple_barrier_events.csv")
    wf_art.feature_importance.to_csv(cfg.artifacts_dir / "feature_importance.csv", index=False)

    print("\nPipeline complete. Artifacts saved to:", cfg.artifacts_dir)


if __name__ == "__main__":
    main()
