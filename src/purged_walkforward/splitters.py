"""Purged & Embargoed time-series cross-validation splitters (Lopez de Prado, 2018)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class PurgedWalkForwardSplit:
    """Chronological expanding-window walk-forward splitter with exact purge/embargo gap.

    For every fold:
      - Every training sample ends strictly before `test_start - purge_gap`
        (so a forward label of length `horizon <= purge_gap` NEVER overlaps test timestamps).
      - No future timestamps enter training.
    """

    n_splits: int = 5
    purge_gap: int = 12
    min_train_ratio: float = 0.40

    def split(self, timestamps: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        t = np.asarray(timestamps)
        unique_t = np.unique(t)
        n_t = len(unique_t)
        if n_t < self.n_splits + self.purge_gap + 5:
            raise ValueError(f"Not enough unique timestamps ({n_t}) for {self.n_splits} splits with purge_gap={self.purge_gap}")

        start_idx = max(int(n_t * self.min_train_ratio), self.purge_gap + 2)
        test_span = max(1, (n_t - start_idx) // self.n_splits)

        for fold in range(self.n_splits):
            test_start_pos = start_idx + fold * test_span
            test_end_pos = n_t if fold == self.n_splits - 1 else min(n_t, test_start_pos + test_span)
            train_end_pos = test_start_pos - self.purge_gap
            if train_end_pos <= 0 or test_start_pos >= test_end_pos:
                continue

            train_cutoff = unique_t[train_end_pos - 1]
            test_lo = unique_t[test_start_pos]
            test_hi = unique_t[test_end_pos - 1]

            train_idx = np.flatnonzero(t <= train_cutoff)
            test_idx = np.flatnonzero((t >= test_lo) & (t <= test_hi))
            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx


@dataclass(frozen=True)
class PurgedKFoldSplit:
    """Purged & Embargoed K-Fold CV over contiguous time blocks (Lopez de Prado, Ch. 7).

    Removes training samples whose forward label interval `[t_i, t_i + label_horizon]` overlaps
    the test block `[t_test_min, t_test_max]`, plus an additional post-test `embargo_bars` buffer
    to prevent serial correlation leakage immediately following a test block.
    """

    n_splits: int = 5
    label_horizon: int = 10
    embargo_bars: int = 2

    def split(self, timestamps: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        t = np.asarray(timestamps)
        unique_t = np.unique(t)
        n_t = len(unique_t)
        if n_t < self.n_splits * 2:
            raise ValueError(f"Not enough unique timestamps ({n_t}) for {self.n_splits} folds")

        blocks = np.array_split(unique_t, self.n_splits)
        for block in blocks:
            test_lo = block[0]
            test_hi = block[-1]
            test_mask = (t >= test_lo) & (t <= test_hi)

            # Purge any training sample i whose [t_i, t_i + label_horizon] intersects [test_lo, test_hi]
            # AND embargo any sample right after test_hi within embargo_bars
            overlap_left = (t < test_lo) & (t + self.label_horizon >= test_lo)
            embargo_right = (t > test_hi) & (t <= test_hi + self.embargo_bars)
            train_mask = (~test_mask) & (~overlap_left) & (~embargo_right)

            train_idx = np.flatnonzero(train_mask)
            test_idx = np.flatnonzero(test_mask)
            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx


def verify_no_label_leakage(
    timestamps: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    label_horizon: int,
) -> None:
    """Assert that no training label interval [t_i, t_i + label_horizon] overlaps any test timestamp."""
    t = np.asarray(timestamps)
    tr_t = t[train_idx]
    te_t = t[test_idx]
    if len(tr_t) == 0 or len(te_t) == 0:
        return
    te_min, te_max = te_t.min(), te_t.max()
    # A training observation at time s uses price information in [s, s + label_horizon].
    # It leaks into test block [te_min, te_max] if [s, s + label_horizon] intersects [te_min, te_max].
    leaking = (tr_t <= te_max) & (tr_t + label_horizon >= te_min)
    if np.any(leaking):
        n_bad = int(np.sum(leaking))
        raise AssertionError(
            f"Detected {n_bad} leaking training samples whose [t, t+{label_horizon}] label overlaps test [{te_min}, {te_max}]"
        )
