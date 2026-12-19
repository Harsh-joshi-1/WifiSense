"""Pluggable YOLO11-Pose / MediaPipe Tasks vision teacher & kinematic activity auto-labeler."""

from __future__ import annotations

import numpy as np


def kinematic_activity_label(
    keypoints_seq: np.ndarray,
    dt_s: float = 0.033,
) -> str:
    """Auto-label ``empty | standing | sitting | walking | waving | fallen`` from COCO-17 poses.

    Args:
        keypoints_seq: ``[T, 17, 3]`` normalized ``(x, y, conf)`` sequence.
        dt_s: Frame interval in seconds.
    """
    if keypoints_seq.size == 0 or np.all(np.isnan(keypoints_seq)):
        return "empty"

    valid = keypoints_seq[~np.isnan(keypoints_seq[:, 0, 0])]
    if len(valid) == 0:
        return "empty"

    # Hip & shoulder vertical span (y increases downward in image coords)
    hip_y = 0.5 * (valid[:, 11, 1] + valid[:, 12, 1])
    sh_y = 0.5 * (valid[:, 5, 1] + valid[:, 6, 1])
    torso_dy = float(np.mean(np.abs(hip_y - sh_y)))

    if torso_dy < 0.08:
        return "fallen"

    if len(valid) >= 2:
        hip_speed = float(np.mean(np.linalg.norm(np.diff(valid[:, 11, :2], axis=0), axis=-1)) / max(dt_s, 1e-4))
        wrist_speed = float(np.mean(np.linalg.norm(np.diff(valid[:, 9, :2], axis=0), axis=-1)) / max(dt_s, 1e-4))
        if hip_speed > 0.25:
            return "walking"
        if wrist_speed > 0.45:
            return "waving"

    knee_y = 0.5 * (valid[:, 13, 1] + valid[:, 14, 1])
    if float(np.mean(np.abs(knee_y - hip_y))) < 0.12:
        return "sitting"

    return "standing"
