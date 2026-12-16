"""Tests for Triple Barrier Method, sample uniqueness weights, PurgedKFold, and WalkForward."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_wavelet.config import TripleBarrierConfig
from quant_wavelet.data import generate_synthetic_futures
from quant_wavelet.labeling import (
    apply_meta_labeling,
    apply_triple_barrier,
    compute_sample_uniqueness,
)
from quant_wavelet.validation import PurgedKFold, WalkForwardSplitter, run_purge_overlap_audit


def test_triple_barrier_labels_and_t1_ordering() -> None:
    df = generate_synthetic_futures(n_bars=320, freq="1D", seed=23, inject_rolls=False)
    cfg = TripleBarrierConfig(vol_span=15, pt_mult=1.5, sl_mult=1.5, max_holding_bars=8)
    barriers = apply_triple_barrier(df["close"], df["high"], df["low"], cfg=cfg)

    assert set(barriers["label"].unique()).issubset({-1, 0, 1})
    assert (barriers["t1"] > barriers.index).all()
    assert (barriers["holding_bars"] >= 1).all()
    assert (barriers["holding_bars"] <= cfg.max_holding_bars).all()

    weights = compute_sample_uniqueness(df.index, barriers["t1"])
    assert len(weights) == len(barriers)
    assert (weights > 0).all()
    assert abs(float(weights.mean()) - 1.0) < 1e-6


def test_meta_labeling_binary_output() -> None:
    df = generate_synthetic_futures(n_bars=260, freq="1D", seed=31, inject_rolls=False)
    barriers = apply_triple_barrier(df["close"], df["high"], df["low"])
    primary_side = pd.Series(np.sign(df["close"].diff(3)).fillna(0.0), index=df.index)
    meta = apply_meta_labeling(barriers, primary_side)

    assert set(meta["meta_label"].unique()).issubset({0, 1})
    assert (meta["primary_side"] != 0).all()


def test_purged_kfold_and_walkforward_zero_overlap() -> None:
    df = generate_synthetic_futures(n_bars=500, freq="1D", seed=41, inject_rolls=False)
    barriers = apply_triple_barrier(df["close"], df["high"], df["low"])

    pkf = PurgedKFold(n_splits=5, embargo_pct=0.02)
    pkf_splits = pkf.split(barriers.index, barriers["t1"])
    pkf_audit = run_purge_overlap_audit(barriers.index, barriers["t1"], pkf_splits, "PurgedKFold")
    assert pkf_audit.passed
    assert pkf_audit.overlapping_pairs_found == 0
    assert pkf_audit.total_purged_samples > 0

    wf = WalkForwardSplitter(initial_train_bars=200, test_bars=80, step_bars=80, purge_bars=10)
    wf_splits = wf.split(barriers.index, barriers["t1"])
    wf_audit = run_purge_overlap_audit(barriers.index, barriers["t1"], wf_splits, "WalkForward")
    assert wf_audit.passed
    assert wf_audit.overlapping_pairs_found == 0
