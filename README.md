# purged-walkforward

Leak-free **Purged & Embargoed Cross-Validation** and **LightGBM Meta-Labeling** toolkit for overlapping-horizon time-series problems, implementing the validation methodology of Marcos López de Prado (*Advances in Financial Machine Learning*, 2018).

## Why Standard Cross-Validation Fails on Time Series

When predicting multi-step forward targets (e.g., 10-day excess returns), adjacent rows share 90% of the same future price window. Standard shuffled K-Fold places day `t` in the training set and day `t+1` in the test set, leaking future label outcomes directly across folds and producing artificially inflated ROC-AUC scores—even on pure random noise.

This package provides:
- **`PurgedWalkForwardSplit`** — chronological expanding-window walk-forward splitter with an explicit `purge_gap` separating every training observation from the start of the test window.
- **`PurgedKFoldSplit`** — purged & embargoed K-Fold over contiguous time blocks that strips both left-overlapping training labels and post-test embargo bars.
- **`verify_no_label_leakage`** — runtime assertion proving zero overlap between `[t_i, t_i + horizon]` in train and `[t_test_min, t_test_max]` in test.
- **`compute_causal_features` & `build_panel_dataset`** — strictly backward-looking OHLCV features verified invariant to future perturbations.
- **`LightGBMMetaLabeler`** — regularized binary GBDT wrapper with exact vectorized Mann-Whitney U ROC-AUC, Brier score, and top-vs-bottom quintile spread diagnostics.

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from purged_walkforward import (
    LightGBMMetaLabeler,
    PurgedWalkForwardSplit,
    exact_roc_auc,
    verify_no_label_leakage,
)

splitter = PurgedWalkForwardSplit(n_splits=4, purge_gap=12)
for train_idx, test_idx in splitter.split(timestamps):
    verify_no_label_leakage(timestamps, train_idx, test_idx, label_horizon=10)
    clf = LightGBMMetaLabeler().fit(X[train_idx], y[train_idx])
    probs = clf.predict_proba(X[test_idx])
    print("OOS ROC-AUC:", round(exact_roc_auc(y[test_idx], probs), 4))
```

Run the built-in zero-alpha leakage audit CLI:

```bash
purged-audit --assets 16 --days 520 --horizon 10
```

## Verified Leakage Audit (`7,120` Pure Random-Walk Observations)

On synthetic geometric Brownian motion (zero true predictive signal; true out-of-sample ROC-AUC = `0.5000`, `10`-day forward horizon):

| Validation Scheme | Mean ROC-AUC | Mean Brier Score | Verdict |
|---|---:|---:|---|
| Naive Random 5-Fold K-Fold | **0.6108** | 0.2410 | **Leaked** (false edge on pure noise) |
| Purged & Embargoed 5-Fold | 0.4917 | 0.2581 | **Clean** (honest ~0.50) |
| Purged Walk-Forward (4-fold) | 0.4665 | 0.2660 | **Clean** (honest chronological OOS) |

## Testing

```bash
pytest -v
```

Verifies exact zero-lookahead feature invariance (multiplying all future prices by 5× produces zero bit-level change at bar `t`), purge/embargo non-overlap assertions, exact ROC-AUC equivalence, and LightGBM persistence.

## License

MIT
