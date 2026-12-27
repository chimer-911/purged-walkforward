"""Dependency-free exact classification and financial ranking diagnostics."""

from __future__ import annotations

import numpy as np


def exact_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney U ROC-AUC without external ML dependencies."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = ys[yt == 1]
    neg = ys[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(np.mean(cmp))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared probability calibration error (lower is better; constant 0.5 yields 0.25)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((yp - yt) ** 2))


def quintile_spread_bps(y_score: np.ndarray, forward_excess: np.ndarray) -> dict[str, float]:
    """Top-quintile minus bottom-quintile realized forward excess return in basis points."""
    ys = np.asarray(y_score, dtype=np.float64)
    fwd = np.asarray(forward_excess, dtype=np.float64)
    if len(ys) < 10:
        return {"top_quintile_bps": 0.0, "bottom_quintile_bps": 0.0, "long_short_spread_bps": 0.0}
    q80 = float(np.quantile(ys, 0.80))
    q20 = float(np.quantile(ys, 0.20))
    top_bps = float(np.mean(fwd[ys >= q80])) * 10_000.0
    bot_bps = float(np.mean(fwd[ys <= q20])) * 10_000.0
    return {
        "top_quintile_bps": round(top_bps, 2),
        "bottom_quintile_bps": round(bot_bps, 2),
        "long_short_spread_bps": round(top_bps - bot_bps, 2),
    }
