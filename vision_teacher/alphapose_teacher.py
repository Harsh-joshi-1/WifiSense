"""AlphaPose offline pose estimation wrapper outputting COCO-17 [F, 17, 3] keypoints."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def run_alphapose(
    video_path: str | Path,
    out_dir: str | Path,
    alphapose_dir: str | Path = "third_party/AlphaPose",
    cfg_rel: str = "configs/coco/resnet/256x192_res50_lr1e-3_1x.yaml",
    ckpt_rel: str = "pretrained_models/fast_res50_256x192.pth",
) -> Path:
    """Run AlphaPose ``demo_inference.py --pose_track`` on ``video_path``."""
    repo = Path(alphapose_dir)
    demo = repo / "scripts" / "demo_inference.py"
    if not demo.exists():
        raise FileNotFoundError(
            f"AlphaPose not found at {demo}. Clone AlphaPose into {repo} to run offline extraction."
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd: List[str] = [
        sys.executable,
        str(demo),
        "--cfg", str(repo / cfg_rel),
        "--checkpoint", str(repo / ckpt_rel),
        "--video", str(Path(video_path).resolve()),
        "--outdir", str(out.resolve()),
        "--pose_track",
    ]
    subprocess.run(cmd, cwd=str(repo), check=True)
    return out / "alphapose-results.json"


def load_alphapose_keypoints(alphapose_json: str | Path, num_frames: int) -> np.ndarray:
    """Parse ``alphapose-results.json`` into ``float32 [num_frames, 17, 3]`` (x, y, conf)."""
    with Path(alphapose_json).open("r", encoding="utf-8") as f:
        dets: List[Dict[str, Any]] = json.load(f)

    out = np.full((num_frames, 17, 3), np.nan, dtype=np.float32)
    best_score: Dict[int, float] = {}
    for det in dets:
        img_id = str(det.get("image_id", "0"))
        digits = "".join(c for c in Path(img_id).stem if c.isdigit())
        if not digits:
            continue
        f_idx = int(digits)
        if not (0 <= f_idx < num_frames):
            continue
        score = float(det.get("score", 0.0))
        if f_idx not in best_score or score > best_score[f_idx]:
            best_score[f_idx] = score
            kp = np.asarray(det["keypoints"], dtype=np.float32).reshape(17, 3)
            out[f_idx] = kp
    return out
