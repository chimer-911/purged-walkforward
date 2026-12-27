"""Leak-free Purged & Embargoed Walk-Forward CV and LightGBM Meta-Labeling."""

from purged_walkforward.features import CAUSAL_FEATURE_NAMES, build_panel_dataset, compute_causal_features
from purged_walkforward.metrics import brier_score, exact_roc_auc, quintile_spread_bps
from purged_walkforward.model import LightGBMMetaLabeler, run_leakage_audit
from purged_walkforward.splitters import (
    PurgedKFoldSplit,
    PurgedWalkForwardSplit,
    verify_no_label_leakage,
)

__all__ = [
    "CAUSAL_FEATURE_NAMES",
    "LightGBMMetaLabeler",
    "PurgedKFoldSplit",
    "PurgedWalkForwardSplit",
    "brier_score",
    "build_panel_dataset",
    "compute_causal_features",
    "exact_roc_auc",
    "quintile_spread_bps",
    "run_leakage_audit",
    "verify_no_label_leakage",
]
