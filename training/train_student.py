"""Training utilities, confidence-margin abstention, and ONNX export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch

from models.multinode_student import MultinodeStudentNet


def predict_with_abstention(
    logits: torch.Tensor,
    margin_threshold: float = 0.20,
) -> Tuple[int, float, bool]:
    """Return ``(top1_idx, margin, abstained)`` from activity logits ``[1, C]``."""
    probs = torch.softmax(logits, dim=-1)[0]
    top2 = torch.topk(probs, k=2)
    margin = float((top2.values[0] - top2.values[1]).item())
    return int(top2.indices[0].item()), margin, margin < margin_threshold


def export_student_onnx(model: MultinodeStudentNet, out_path: str | Path) -> Path:
    """Export ``MultinodeStudentNet`` to ONNX for camera-free runtime inference."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy_csi = torch.randn(1, 3, 2, 100, 52)
    dummy_mask = torch.ones(1, 3)
    torch.onnx.export(
        model,
        (dummy_csi, dummy_mask),
        str(path),
        input_names=["csi", "node_mask"],
        output_names=["presence_logit", "activity_logits", "zone_logits", "xy_m"],
        opset_version=17,
    )
    return path
