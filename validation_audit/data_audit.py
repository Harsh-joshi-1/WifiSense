"""Data quality, duplicate hashing, class imbalance, and leakage audit."""

from __future__ import annotations

import hashlib
from typing import Any, Dict

import numpy as np


def run_data_audit(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    class_names: tuple[str, ...],
) -> Dict[str, Any]:
    """Audit dataset quality, duplicates, train-test contamination, and class balance."""
    n_tr, n_te = len(x_tr), len(x_te)
    nan_tr = int(np.isnan(x_tr).sum())
    nan_te = int(np.isnan(x_te).sum())
    inf_tr = int(np.isinf(x_tr).sum())
    inf_te = int(np.isinf(x_te).sum())

    def _hashes(arr: np.ndarray) -> set[str]:
        return {hashlib.sha256(arr[i].tobytes()).hexdigest() for i in range(len(arr))}

    h_tr = _hashes(x_tr)
    h_te = _hashes(x_te)
    exact_dups_tr = n_tr - len(h_tr)
    cross_overlap = len(h_tr & h_te)

    counts_tr = {class_names[i]: int((y_tr == i).sum()) for i in range(len(class_names))}
    counts_te = {class_names[i]: int((y_te == i).sum()) for i in range(len(class_names))}
    nonzero_counts = [c for c in counts_tr.values() if c > 0]
    imbalance_ratio = (max(nonzero_counts) / min(nonzero_counts)) if nonzero_counts else 1.0

    return {
        "n_train": n_tr,
        "n_test": n_te,
        "nan_count": nan_tr + nan_te,
        "inf_count": inf_tr + inf_te,
        "exact_duplicates_train": exact_dups_tr,
        "train_test_exact_overlap": cross_overlap,
        "class_counts_train": counts_tr,
        "class_counts_test": counts_te,
        "imbalance_ratio": round(float(imbalance_ratio), 2),
        "leakage_status": "PASS" if cross_overlap == 0 else "FAIL",
    }
