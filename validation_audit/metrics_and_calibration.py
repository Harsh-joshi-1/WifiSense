"""Classification metrics, calibration (ECE/MCE/Brier), and reliability diagram."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: tuple[str, ...],
    fig_dir: Path,
) -> Dict[str, Any]:
    """Compute full classification + calibration metrics and save confusion/reliability plots."""
    y_pred = np.argmax(probs, axis=1)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    ll = float(log_loss(y_true, probs, labels=labels))

    try:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        roc_auc = float("nan")

    # Top-2 accuracy
    top2 = np.argsort(probs, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_true[i] in top2[i] for i in range(len(y_true))]))

    # Multi-class Brier score & ECE/MCE
    y_onehot = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    confs = np.max(probs, axis=1)
    correct = (y_pred == y_true).astype(np.float32)
    bins = np.linspace(0.0, 1.0, 11)
    ece, mce = 0.0, 0.0
    bin_accs, bin_confs = [], []
    for i in range(10):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            b_acc = float(np.mean(correct[mask]))
            b_conf = float(np.mean(confs[mask]))
            ece += (np.sum(mask) / len(y_true)) * abs(b_acc - b_conf)
            mce = max(mce, abs(b_acc - b_conf))
            bin_accs.append(b_acc)
            bin_confs.append(b_conf)

    # Save Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, class_names, rotation=30, ha="right")
    ax.set_yticks(labels, class_names)
    ax.set_title("Confusion Matrix (Held-Out Test)")
    fig.colorbar(im, ax=ax)
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Save Reliability Diagram
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    if bin_confs:
        ax.plot(bin_confs, bin_accs, "o-", label=f"Model (ECE={ece:.3f})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability Diagram")
    ax.legend()
    fig.savefig(fig_dir / "reliability_diagram.png", dpi=140)
    plt.close(fig)

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1, 4),
        "f2_macro": round(f2, 4),
        "mcc": round(mcc, 4),
        "cohens_kappa": round(kappa, 4),
        "log_loss": round(ll, 4),
        "roc_auc_ovr": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "top2_accuracy": round(top2_acc, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "mce": round(float(mce), 4),
        "confusion_matrix": cm.tolist(),
    }
