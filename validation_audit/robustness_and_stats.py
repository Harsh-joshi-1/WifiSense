"""Robustness, node-drop stress tests, statistical significance, and latency audit."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict

import numpy as np
from scipy.stats import binomtest


def bootstrap_accuracy_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute 95% bootstrap confidence interval for accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs.append(float(np.mean(y_true[idx] == y_pred[idx])))
    return {
        "mean": round(float(np.mean(accs)), 4),
        "ci_low_95": round(float(np.percentile(accs, 2.5)), 4),
        "ci_high_95": round(float(np.percentile(accs, 97.5)), 4),
    }


def mcnemar_vs_baseline(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_base: np.ndarray,
) -> Dict[str, Any]:
    """Exact McNemar's test comparing model vs baseline predictions."""
    m_ok = pred_model == y_true
    b_ok = pred_base == y_true
    n01 = int(np.sum((~m_ok) & b_ok))
    n10 = int(np.sum(m_ok & (~b_ok)))
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "n10_model_only": n10,
        "n01_base_only": n01,
        "p_value": round(p_val, 6),
        "significant_alpha_0_05": p_val < 0.05,
    }


def run_robustness_and_latency(
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_te: np.ndarray,
    y_te: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Gaussian noise, node-drop stress tests, and single-window latency."""
    rng = np.random.default_rng(seed)
    mask_all = np.ones((len(x_te), 3), dtype=np.float32)

    base_probs = predict_fn(x_te, mask_all)
    base_acc = float(np.mean(np.argmax(base_probs, axis=1) == y_te))

    # Gaussian noise perturbation
    noise_results = {}
    for sigma in (0.005, 0.01, 0.02):
        x_noisy = x_te + rng.normal(0.0, sigma, size=x_te.shape).astype(np.float32)
        acc = float(np.mean(np.argmax(predict_fn(x_noisy, mask_all), axis=1) == y_te))
        noise_results[f"sigma_{sigma}"] = round(acc, 4)

    # Node-drop stress test (drop Node 0, Node 1, or Node 2)
    node_drop = {}
    for nid in range(3):
        m_drop = mask_all.copy()
        m_drop[:, nid] = 0.0
        acc = float(np.mean(np.argmax(predict_fn(x_te, m_drop), axis=1) == y_te))
        node_drop[f"drop_node_{nid}"] = round(acc, 4)

    # Single-window latency
    x1 = x_te[:1]
    m1 = mask_all[:1]
    for _ in range(5):
        _ = predict_fn(x1, m1)
    t0 = time.perf_counter()
    for _ in range(30):
        _ = predict_fn(x1, m1)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    return {
        "clean_test_acc": round(base_acc, 4),
        "gaussian_noise_acc": noise_results,
        "node_drop_acc": node_drop,
        "single_window_latency_ms": round(lat_ms, 2),
    }
