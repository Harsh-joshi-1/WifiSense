"""Standalone camera-free live inference engine emitting WebSocket JSON payloads."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import torch

from models.multinode_student import MultinodeStudentNet
from shared.protocol import ACTIVITY_CLASSES, ID_TO_ACTIVITY
from training.train_student import predict_with_abstention


def run_single_window_inference(
    model: MultinodeStudentNet,
    csi_window: np.ndarray,
    node_mask: np.ndarray,
    room_id: str = "living_room_a",
    margin_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Run camera-free inference on ``csi_window [3, 2, 100, 52]`` and format JSON."""
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(csi_window).unsqueeze(0).float()
        m = torch.from_numpy(node_mask).unsqueeze(0).float()
        out = model(x, m)

    pres_prob = float(torch.sigmoid(out["presence_logit"][0]).item())
    act_probs = torch.softmax(out["activity_logits"][0], dim=-1).cpu().numpy()
    top1_idx, margin, abstained = predict_with_abstention(out["activity_logits"], margin_threshold)
    zone_id = int(out["zone_logits"][0].argmax().item())
    xy_m = [round(float(v), 2) for v in out["xy_m"][0].cpu().numpy().tolist()]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "timestamp_ns": time.time_ns(),
        "room_id": room_id,
        "camera_active": False,
        "presence": {"detected": pres_prob >= 0.5, "probability": round(pres_prob, 3)},
        "activity": {
            "label": "uncertain" if abstained else ID_TO_ACTIVITY[top1_idx],
            "abstained": abstained,
            "confidence_margin": round(margin, 3),
            "probabilities": {
                name: round(float(act_probs[i]), 3) for i, name in enumerate(ACTIVITY_CLASSES)
            },
        },
        "localization": {"zone_id": zone_id, "xy_m": xy_m},
        "inference_latency_ms": latency_ms,
    }
