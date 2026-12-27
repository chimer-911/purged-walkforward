"""Strictly causal backward-looking time-series feature engineering."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

CAUSAL_FEATURE_NAMES: tuple[str, ...] = (
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "excess_ret_63d",
    "vol_20d",
    "vol_ratio_5_20",
    "drawdown_63d",
    "rsi_14",
    "zscore_20d",
)


def compute_rsi_14(prices: np.ndarray) -> np.ndarray:
    """Strictly causal 14-bar Relative Strength Index scaled to [0, 1]."""
    p = np.asarray(prices, dtype=np.float64)
    diffs = np.diff(p, prepend=p[0])
    gains = np.maximum(diffs, 0.0)
    losses = np.maximum(-diffs, 0.0)
    rsi = np.full(len(p), 50.0, dtype=np.float64)
    for t in range(14, len(p)):
        ag = float(np.mean(gains[t - 13 : t + 1]))
        al = float(np.mean(losses[t - 13 : t + 1]))
        if al <= 1e-12:
            rsi[t] = 100.0 if ag > 0 else 50.0
        else:
            rs = ag / al
            rsi[t] = 100.0 - (100.0 / (1.0 + rs))
    return rsi / 100.0


def compute_causal_features(prices: np.ndarray, benchmark: np.ndarray, bar_index: int) -> np.ndarray:
    """Compute the 9-element feature vector at `bar_index` using strictly prices[<= bar_index]."""
    if bar_index < 63:
        raise ValueError(f"bar_index must be >= 63, got {bar_index}")
    p = np.asarray(prices[: bar_index + 1], dtype=np.float64)
    b = np.asarray(benchmark[: bar_index + 1], dtype=np.float64)
    log_r = np.diff(np.log(np.maximum(p, 1e-9)), prepend=np.log(max(p[0], 1e-9)))
    rsi = compute_rsi_14(p)

    t = bar_index
    r5 = (p[t] / max(p[t - 5], 1e-9)) - 1.0
    r21 = (p[t] / max(p[t - 21], 1e-9)) - 1.0
    r63 = (p[t] / max(p[t - 63], 1e-9)) - 1.0
    b63 = (b[t] / max(b[t - 63], 1e-9)) - 1.0
    v20 = float(np.std(log_r[t - 19 : t + 1])) * math.sqrt(252.0)
    v5 = float(np.std(log_r[t - 4 : t + 1])) * math.sqrt(252.0)
    vrat = v5 / max(v20, 1e-4)
    hi63 = float(np.max(p[t - 63 : t + 1]))
    dd63 = (p[t] / max(hi63, 1e-9)) - 1.0
    ma20 = float(np.mean(p[t - 19 : t + 1]))
    sd20 = max(float(np.std(p[t - 19 : t + 1])), 1e-6)
    z20 = (p[t] - ma20) / sd20

    return np.array([r5, r21, r63, r63 - b63, v20, vrat, dd63, float(rsi[t]), z20], dtype=np.float32)


def build_panel_dataset(
    closes: dict[str, np.ndarray],
    benchmark: np.ndarray,
    horizon_days: int = 10,
    fee_hurdle: float = 0.0015,
) -> dict[str, Any]:
    """Build a multi-asset strictly causal panel dataset for binary meta-labeling.

    Label y_t = 1 iff asset forward return over (t, t + horizon_days] exceeds benchmark forward
    return by more than `fee_hurdle`.
    """
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    fwd_rows: list[float] = []
    t_rows: list[int] = []
    symbols: list[str] = []

    for sym, px in sorted(closes.items()):
        n = min(len(px), len(benchmark))
        if n < 80 + horizon_days:
            continue
        p = np.asarray(px[-n:], dtype=np.float64)
        b = np.asarray(benchmark[-n:], dtype=np.float64)
        log_r = np.diff(np.log(np.maximum(p, 1e-9)), prepend=np.log(max(p[0], 1e-9)))
        rsi = compute_rsi_14(p)

        for t in range(65, n - horizon_days):
            r5 = (p[t] / max(p[t - 5], 1e-9)) - 1.0
            r21 = (p[t] / max(p[t - 21], 1e-9)) - 1.0
            r63 = (p[t] / max(p[t - 63], 1e-9)) - 1.0
            b63 = (b[t] / max(b[t - 63], 1e-9)) - 1.0
            v20 = float(np.std(log_r[t - 19 : t + 1])) * math.sqrt(252.0)
            v5 = float(np.std(log_r[t - 4 : t + 1])) * math.sqrt(252.0)
            vrat = v5 / max(v20, 1e-4)
            hi63 = float(np.max(p[t - 63 : t + 1]))
            dd63 = (p[t] / max(hi63, 1e-9)) - 1.0
            ma20 = float(np.mean(p[t - 19 : t + 1]))
            sd20 = max(float(np.std(p[t - 19 : t + 1])), 1e-6)
            z20 = (p[t] - ma20) / sd20

            fwd_stock = (p[t + horizon_days] / max(p[t], 1e-9)) - 1.0
            fwd_bench = (b[t + horizon_days] / max(b[t], 1e-9)) - 1.0
            excess = fwd_stock - fwd_bench

            X_rows.append(np.array([r5, r21, r63, r63 - b63, v20, vrat, dd63, float(rsi[t]), z20], dtype=np.float32))
            y_rows.append(1 if excess > fee_hurdle else 0)
            fwd_rows.append(excess)
            t_rows.append(t)
            symbols.append(sym)

    return {
        "X": np.asarray(X_rows, dtype=np.float32) if X_rows else np.zeros((0, len(CAUSAL_FEATURE_NAMES)), dtype=np.float32),
        "y": np.asarray(y_rows, dtype=np.int32),
        "forward_excess": np.asarray(fwd_rows, dtype=np.float64),
        "timestamps": np.asarray(t_rows, dtype=np.int32),
        "symbols": symbols,
    }
