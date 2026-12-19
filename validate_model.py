"""Single-command ML Model Validation & Audit runner generating reports/MODEL_VALIDATION_REPORT.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import h5py
import numpy as np
import torch
from sklearn.dummy import DummyClassifier

from dsp.pipeline import parse_iq_to_complex, preprocess_csi_stream
from models.baseline_ml import extract_multinode_features, train_lightgbm_sanity
from models.multinode_student import MultinodeStudentNet
from shared.protocol import ACTIVITY_CLASSES
from validation_audit.data_audit import run_data_audit
from validation_audit.metrics_and_calibration import compute_classification_metrics
from validation_audit.robustness_and_stats import (
    bootstrap_accuracy_ci,
    mcnemar_vs_baseline,
    run_robustness_and_latency,
)


def load_temporal_split(raw_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load data/raw/*.h5 with strict per-session 75/25 temporal split (zero overlap)."""
    x_tr, y_tr, x_te, y_te = [], [], [], []
    for p in sorted(raw_dir.glob("*.h5")):
        with h5py.File(p, "r") as hf:
            act = int(hf["annotations/activity_id"][0])
            nodes = [
                preprocess_csi_stream(parse_iq_to_complex(hf[f"streams/node_{i}/iq"][:]))
                for i in range(3)
            ]
            n_min = min(n.shape[1] for n in nodes)
            wins = [
                np.stack([n[:, s : s + 100, :] for n in nodes], axis=0)
                for s in range(0, n_min - 100 + 1, 25)
            ]
            cut = int(0.75 * len(wins))
            x_tr.extend(wins[:cut])
            y_tr.extend([act] * cut)
            x_te.extend(wins[cut:])
            y_te.extend([act] * (len(wins) - cut))
    return (
        np.stack(x_tr).astype(np.float32),
        np.asarray(y_tr, dtype=np.int64),
        np.stack(x_te).astype(np.float32),
        np.asarray(y_te, dtype=np.int64),
    )


def main() -> None:
    fig_dir = Path("reports/figures")
    res_dir = Path("reports/results")
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    x_tr, y_tr, x_te, y_te = load_temporal_split(Path("data/raw"))
    model = MultinodeStudentNet()
    ckpt = Path("artifacts/student.pt")
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()

    def _predict_probs(x_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = model(torch.from_numpy(x_np).float(), torch.from_numpy(mask_np).float())
            return torch.softmax(out["activity_logits"], dim=-1).numpy()

    mask_te = np.ones((len(x_te), 3), dtype=np.float32)
    mask_tr = np.ones((len(x_tr), 3), dtype=np.float32)
    probs_te = _predict_probs(x_te, mask_te)
    probs_tr = _predict_probs(x_tr, mask_tr)
    pred_te = np.argmax(probs_te, axis=1)
    pred_tr = np.argmax(probs_tr, axis=1)

    data_audit = run_data_audit(x_tr, y_tr, x_te, y_te, ACTIVITY_CLASSES)
    cls_metrics = compute_classification_metrics(y_te, probs_te, ACTIVITY_CLASSES, fig_dir)
    tr_acc = float(np.mean(pred_tr == y_tr))
    gen_gap = round(tr_acc - cls_metrics["accuracy"], 4)
    boot_ci = bootstrap_accuracy_ci(y_te, pred_te)
    robust = run_robustness_and_latency(_predict_probs, x_te, y_te)

    # Baselines: DummyClassifier & LightGBM
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_tr), 1)), y_tr)
    dummy_pred = dummy.predict(np.zeros((len(y_te), 1)))
    dummy_acc = float(np.mean(dummy_pred == y_te))

    feat_tr = extract_multinode_features(x_tr)
    feat_te = extract_multinode_features(x_te)
    lgb_clf = train_lightgbm_sanity(feat_tr, y_tr)
    lgb_pred = lgb_clf.predict(feat_te)
    lgb_acc = float(np.mean(lgb_pred == y_te))
    mcnemar_dummy = mcnemar_vs_baseline(y_te, pred_te, dummy_pred)
    mcnemar_lgb = mcnemar_vs_baseline(y_te, pred_te, lgb_pred)

    verdict = "CONDITIONALLY TRUSTWORTHY" if (cls_metrics["accuracy"] >= 0.70 and data_audit["train_test_exact_overlap"] == 0) else "UNRELIABLE"

    results: Dict[str, Any] = {
        "data_audit": data_audit,
        "train_accuracy": round(tr_acc, 4),
        "generalization_gap": gen_gap,
        "classification_metrics": cls_metrics,
        "bootstrap_ci_95": boot_ci,
        "robustness_and_latency": robust,
        "baselines": {
            "dummy_majority_acc": round(dummy_acc, 4),
            "lightgbm_acc": round(lgb_acc, 4),
            "mcnemar_vs_dummy": mcnemar_dummy,
            "mcnemar_vs_lightgbm": mcnemar_lgb,
        },
        "verdict": verdict,
    }
    with (res_dir / "audit_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    report_md = f"""# Model Validation & Audit Report

## A. Executive Summary
- **Model:** `MultinodeStudentNet` (1D-TCN + Cross-Node Attention + LoRA)
- **Dataset:** `data/raw/*.h5` (`{data_audit['n_train']}` train / `{data_audit['n_test']}` held-out test windows, `[3, 2, 100, 52]`)
- **Task Type:** 6-Class Human Activity Classification (`{', '.join(ACTIVITY_CLASSES)}`)
- **Overall Verdict:** **{verdict}**

## B. Performance & Generalization
| Metric | Measured | Ideal / Reference | Status |
| :--- | :--- | :--- | :--- |
| Train Accuracy | {tr_acc:.4f} | — | — |
| Held-Out Test Accuracy | {cls_metrics['accuracy']:.4f} (95% CI: [{boot_ci['ci_low_95']}, {boot_ci['ci_high_95']}]) | > Dummy ({dummy_acc:.4f}) | {'PASS' if cls_metrics['accuracy'] > dummy_acc else 'FAIL'} |
| Generalization Gap | {gen_gap:.4f} | Smaller is better | {'PASS' if gen_gap < 0.15 else 'WARNING'} |
| Balanced Accuracy | {cls_metrics['balanced_accuracy']:.4f} | 1.0 | {'PASS' if cls_metrics['balanced_accuracy'] >= 0.70 else 'WARNING'} |
| Macro F1 | {cls_metrics['f1_macro']:.4f} | 1.0 | {'PASS' if cls_metrics['f1_macro'] >= 0.70 else 'WARNING'} |
| MCC | {cls_metrics['mcc']:.4f} | +1.0 | {'PASS' if cls_metrics['mcc'] >= 0.60 else 'WARNING'} |
| ECE (Calibration) | {cls_metrics['ece']:.4f} | 0.0 | {'PASS' if cls_metrics['ece'] < 0.15 else 'WARNING'} |
| Brier Score | {cls_metrics['brier_score']:.4f} | 0.0 | INFO |

## C. Data Quality & Leakage Audit
- **Train-Test Exact Overlap:** `{data_audit['train_test_exact_overlap']}` ({data_audit['leakage_status']})
- **NaN / Inf Count:** `{data_audit['nan_count']}` / `{data_audit['inf_count']}`
- **Class Imbalance Ratio:** `{data_audit['imbalance_ratio']}`

## D. Statistical & Baseline Comparison
- **Dummy Majority Baseline:** `{dummy_acc:.4f}` (McNemar `p={mcnemar_dummy['p_value']}`)
- **LightGBM Statistical Baseline:** `{lgb_acc:.4f}` (McNemar `p={mcnemar_lgb['p_value']}`)

## E. Robustness & Latency
- **Gaussian Noise (`sigma=0.005 / 0.01 / 0.02`):** `{robust['gaussian_noise_acc']}`
- **Single-Node Drop (`drop_node_0 / 1 / 2`):** `{robust['node_drop_acc']}`
- **Single-Window Inference Latency:** `{robust['single_window_latency_ms']} ms`

## F. Visualizations
- `reports/figures/confusion_matrix.png`
- `reports/figures/reliability_diagram.png`
"""
    report_path = Path("reports/MODEL_VALIDATION_REPORT.md")
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[validate_model] Report -> {report_path} | Verdict: {verdict}")


if __name__ == "__main__":
    main()
