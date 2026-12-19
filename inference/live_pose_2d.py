"""2D COCO-17 skeleton point display using OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

COCO_BONES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def draw_2d_skeleton(
    keypoints_17x3: np.ndarray,
    label: str = "",
    size: int = 480,
    conf_thresh: float = 0.2,
) -> np.ndarray:
    """Render a 2D COCO-17 skeleton ``[17, 3]`` onto a ``size x size`` canvas."""
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    pts = keypoints_17x3[:, :2]
    conf = keypoints_17x3[:, 2]

    # Map normalized [-1, 1] or [0, 1] coordinates to canvas pixels
    if np.nanmin(pts) < 0.0:
        px = (pts * (size * 0.3) + (size * 0.5)).astype(np.int32)
    else:
        px = (pts * size).astype(np.int32)

    for s, d in COCO_BONES:
        if conf[s] >= conf_thresh and conf[d] >= conf_thresh:
            cv2.line(canvas, tuple(px[s]), tuple(px[d]), (80, 220, 140), 2, cv2.LINE_AA)
    for i in range(17):
        if conf[i] >= conf_thresh:
            cv2.circle(canvas, tuple(px[i]), 4, (255, 180, 60), -1, cv2.LINE_AA)

    if label:
        cv2.putText(canvas, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    return canvas
