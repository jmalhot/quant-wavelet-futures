"""Purged K-Fold with Embargo and Expanding Walk-Forward validation splitters.

Eliminates the two dominant sources of silent data leakage in financial ML:
1. Overlapping Triple Barrier horizons between training and test observations (Purging).
2. Serial correlation spillover immediately after a test block (Embargoing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldSplit:
    """Single train/test split with explicit purge and embargo accounting."""

    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    n_purged: int
    n_embargoed: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str


class PurgedKFold:
    """López de Prado Purged K-Fold Cross-Validation with post-test Embargo."""

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.02) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if not 0.0 <= embargo_pct < 0.25:
            raise ValueError("embargo_pct must be in [0.0, 0.25).")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, index: pd.DatetimeIndex, t1: pd.Series) -> list[FoldSplit]:
        """Yield ``FoldSplit`` objects with zero ``[t0, t1]`` overlap between train & test."""
        n = len(index)
        t0_arr = index.to_numpy()
        t1_arr = pd.DatetimeIndex(t1.reindex(index)).to_numpy()
        embargo_bars = int(np.ceil(n * self.embargo_pct))

        all_pos = np.arange(n)
        fold_blocks = np.array_split(all_pos, self.n_splits)
        splits: list[FoldSplit] = []

        for fold_id, test_idx in enumerate(fold_blocks):
            if test_idx.size == 0:
                continue
            test_start_ts = t0_arr[test_idx[0]]
            test_max_t1_ts = np.max(t1_arr[test_idx])
            test_last_pos = int(test_idx[-1])

            train_mask = np.ones(n, dtype=bool)
            train_mask[test_idx] = False

            # Purge: remove any training sample whose [t0, t1] overlaps [test_start, test_max_t1]
            overlap_mask = train_mask & (t1_arr >= test_start_ts) & (t0_arr <= test_max_t1_ts)
            n_purged = int(np.sum(overlap_mask))
            train_mask &= ~overlap_mask

            # Embargo: drop immediately following bars after test_last_pos
            embargo_end = min(n, test_last_pos + 1 + embargo_bars)
            embargo_slice = np.zeros(n, dtype=bool)
            embargo_slice[test_last_pos + 1 : embargo_end] = True
            embargo_removed = train_mask & embargo_slice
            n_embargoed = int(np.sum(embargo_removed))
            train_mask &= ~embargo_removed

            train_idx = np.flatnonzero(train_mask)
            splits.append(
                FoldSplit(
                    fold_id=fold_id,
                    train_indices=train_idx,
                    test_indices=test_idx,
                    n_purged=n_purged,
                    n_embargoed=n_embargoed,
                    train_start=str(index[train_idx[0]]) if train_idx.size else "",
                    train_end=str(index[train_idx[-1]]) if train_idx.size else "",
                    test_start=str(index[test_idx[0]]),
                    test_end=str(index[test_idx[-1]]),
                )
            )
        return splits


class WalkForwardSplitter:
    """Expanding-window chronological Walk-Forward validator with exact ``t1`` purging.

    Simulates live production deployment: the model is trained strictly on past bars
    whose Triple Barrier labels have fully resolved *before* the out-of-sample test window
    begins, then evaluated forward across sequential untouched test blocks.
    """

    def __init__(
        self,
        initial_train_bars: int = 750,
        test_bars: int = 180,
        step_bars: int = 180,
        purge_bars: int = 12,
    ) -> None:
        self.initial_train_bars = initial_train_bars
        self.test_bars = test_bars
        self.step_bars = step_bars
        self.purge_bars = purge_bars

    def split(self, index: pd.DatetimeIndex, t1: pd.Series) -> list[FoldSplit]:
        n = len(index)
        t0_arr = index.to_numpy()
        t1_arr = pd.DatetimeIndex(t1.reindex(index)).to_numpy()

        splits: list[FoldSplit] = []
        fold_id = 0
        test_start_pos = self.initial_train_bars

        while test_start_pos + max(30, self.test_bars // 3) <= n:
            test_end_pos = min(n, test_start_pos + self.test_bars)
            test_idx = np.arange(test_start_pos, test_end_pos)
            test_start_ts = t0_arr[test_start_pos]

            raw_train_end = max(0, test_start_pos - self.purge_bars)
            cand_train = np.arange(0, raw_train_end)
            # Strict t1 purge: ensure no training label touches or crosses test_start_ts
            valid_mask = t1_arr[cand_train] < test_start_ts
            train_idx = cand_train[valid_mask]
            n_purged = int(test_start_pos - train_idx.size)

            if train_idx.size >= 100 and test_idx.size >= 20:
                splits.append(
                    FoldSplit(
                        fold_id=fold_id,
                        train_indices=train_idx,
                        test_indices=test_idx,
                        n_purged=n_purged,
                        n_embargoed=0,
                        train_start=str(index[train_idx[0]]),
                        train_end=str(index[train_idx[-1]]),
                        test_start=str(index[test_idx[0]]),
                        test_end=str(index[test_idx[-1]]),
                    )
                )
                fold_id += 1

            test_start_pos += self.step_bars

        return splits
