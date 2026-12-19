"""Camera-supervised vision teacher: 4-point homography & YOLO11-Pose / MediaPipe Tasks."""

from .homography import FloorHomography
from .teacher import kinematic_activity_label

__all__ = ["FloorHomography", "kinematic_activity_label"]
