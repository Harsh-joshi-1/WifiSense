"""4-point floor homography calibration mapping image pixels to 4m x 4m room zones."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from shared.protocol import ROOM_BOUNDS_M, ROOM_GRID_SIZE


class FloorHomography:
    """Maps 2D image footpoint ``(u, v)`` to room floor ``(x_m, y_m)`` and ``zone_id``."""

    def __init__(self, image_pts: np.ndarray, floor_pts_m: np.ndarray) -> None:
        h_mat, _ = cv2.findHomography(
            np.asarray(image_pts, dtype=np.float64),
            np.asarray(floor_pts_m, dtype=np.float64),
        )
        if h_mat is None:
            raise ValueError("Failed to compute floor homography from 4 points.")
        self.h_mat = h_mat

    def pixel_to_floor(self, u: float, v: float) -> Tuple[float, float, int]:
        pt = np.array([[[u, v]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.h_mat)[0, 0]
        x_m, y_m = float(mapped[0]), float(mapped[1])
        gx, gy = ROOM_GRID_SIZE
        bx, by = ROOM_BOUNDS_M
        ix = int(np.clip(np.floor((x_m / bx) * gx), 0, gx - 1))
        iy = int(np.clip(np.floor((y_m / by) * gy), 0, gy - 1))
        return x_m, y_m, iy * gx + ix
