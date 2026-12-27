from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from purged_walkforward import (
    LightGBMMetaLabeler,
    PurgedKFoldSplit,
    PurgedWalkForwardSplit,
    brier_score,
    compute_causal_features,
    exact_roc_auc,
    run_leakage_audit,
    verify_no_label_leakage,
)


def test_causal_features_zero_lookahead() -> None:
    rng = np.random.default_rng(1)
    p1 = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=200)))
    b1 = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.010, size=200)))
    p2 = p1.copy()
    b2 = b1.copy()
    # Massively corrupt all future bars strictly after t=120
    p2[121:] *= 5.0
    b2[121:] *= 0.2

    f1 = compute_causal_features(p1, b1, bar_index=120)
    f2 = compute_causal_features(p2, b2, bar_index=120)
    assert np.allclose(f1, f2, atol=0.0, rtol=0.0)


def test_purged_splitters_enforce_zero_overlap() -> None:
    ts = np.repeat(np.arange(200), 4)
    horizon = 10

    pwf = PurgedWalkForwardSplit(n_splits=4, purge_gap=12)
    wf_folds = list(pwf.split(ts))
    assert len(wf_folds) == 4
    for tr, te in wf_folds:
        verify_no_label_leakage(ts, tr, te, label_horizon=horizon)
        assert ts[tr].max() <= ts[te].min() - 12

    pkf = PurgedKFoldSplit(n_splits=5, label_horizon=horizon, embargo_bars=3)
    kf_folds = list(pkf.split(ts))
    assert len(kf_folds) == 5
    for tr, te in kf_folds:
        verify_no_label_leakage(ts, tr, te, label_horizon=horizon)


def test_verify_no_label_leakage_catches_overlap() -> None:
    ts = np.arange(100)
    tr = np.arange(0, 60)
    te = np.arange(65, 90)
    with pytest.raises(AssertionError):
        verify_no_label_leakage(ts, tr, te, label_horizon=10)


def test_exact_roc_auc_and_brier() -> None:
    y = np.array([0, 0, 1, 1])
    assert exact_roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert exact_roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert exact_roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert abs(brier_score(y, np.full(4, 0.5)) - 0.25) < 1e-12


def test_leakage_audit_and_model_persistence(tmp_path: Path) -> None:
    rep = run_leakage_audit(n_assets=8, n_days=260, horizon_days=10, seed=7)
    # Naive random K-Fold artificially inflates AUC well above honest purged CV on pure random noise
    assert rep["naive_random_kfold"]["mean_roc_auc"] > rep["purged_walk_forward"]["mean_roc_auc"] + 0.05
    assert 0.40 <= rep["purged_walk_forward"]["mean_roc_auc"] <= 0.60

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 9)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    clf = LightGBMMetaLabeler(num_boost_round=25).fit(X, y)
    p1 = clf.predict_proba(X[:10])
    out = tmp_path / "meta.txt"
    clf.save(out)
    clf2 = LightGBMMetaLabeler.load(out)
    p2 = clf2.predict_proba(X[:10])
    assert np.allclose(p1, p2)
