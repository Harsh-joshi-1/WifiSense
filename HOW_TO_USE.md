# How to Use Guide (`HOW_TO_USE.md`)

Step-by-step workflow from raw hardware recording to model training, unseen-room adaptation, and live skeleton inference.

---

## Step 1 — Configure Ports & Hotspot MACs

Edit [`01_data_labeling/config_labeling.yaml`](01_data_labeling/config_labeling.yaml):
- Set `hardware.nodes[0..2].port` (`COM3`, `COM4`, `COM5` on Windows or `/dev/ttyUSB0..2` on Linux).
- Set `hardware.nodes[0..2].router_mac` to your 3 mobile hotspots' BSSID/MAC addresses.
- Set `hardware.nodes[0..2].coords_xyz` to each ESP32's `(x, y, z)` position in meters.

---

## Step 2 — Record Sessions (`01_data_labeling/`)

1. **Record an Empty-Room Baseline first** (no person in the room, 30–60 s):

```bash
python 01_data_labeling/capture/collect_session.py \
  --config 01_data_labeling/config_labeling.yaml \
  --room_id 0 --subject_id -1 --activity empty --session_type empty_baseline \
  --duration 45 --disable_camera
```

2. **Record Active Sessions** (perform **3 sharp claps/jumps** at the start for sync calibration):

```bash
python 01_data_labeling/capture/collect_session.py \
  --config 01_data_labeling/config_labeling.yaml \
  --room_id 0 --subject_id 1 --activity walking --duration 60
```

3. **Record Negative Controls** (e.g., oscillating fan / empty traffic):

```bash
python 01_data_labeling/capture/collect_session.py \
  --config 01_data_labeling/config_labeling.yaml \
  --room_id 0 --subject_id -1 --activity negative_control --session_type negative_control \
  --duration 45 --disable_camera
```

---

## Step 3 — Run AlphaPose, Verify Sync & Export HDF5

```bash
# 1. Extract 2D AlphaPose keypoints (--pose_track)
python 01_data_labeling/vision/run_alphapose.py --sessions_dir raw_sessions/

# 2. Calibrate CSI-to-webcam USB latency offset (writes sync_offset_ms to meta.json)
python 01_data_labeling/vision/verify_sync.py --session_dir raw_sessions/room0_subj1_walking_000001/

# 3. Export validated HDF5 dataset
python 01_data_labeling/export/build_hdf5.py \
  --config 01_data_labeling/config_labeling.yaml \
  --raw_root raw_sessions/ \
  --out_path artifacts/csi_pose_dataset.h5
```

*(Optional)* Export webcam-free raw sessions for self-supervised CSI-MAE pretraining:

```bash
python 01_data_labeling/export/build_unlabeled_hdf5.py \
  --config 01_data_labeling/config_labeling.yaml \
  --raw_root raw_unlabeled/ \
  --out_path artifacts/unlabeled_csi_mae.h5
```

---

## Step 4 — Train & Evaluate Models (`02_ml_dl_models/`)

1. **Fast LightGBM Sanity Check**:

```bash
python 02_ml_dl_models/ml_baseline/train_lightgbm.py \
  --h5_path artifacts/csi_pose_dataset.h5 --split_mode temporal
```

2. **Train 2D Pose-DANN (Leave-One-Room-Out)**:

```bash
python 02_ml_dl_models/training/train_pose.py \
  --config 02_ml_dl_models/config_models.yaml \
  --h5_path artifacts/csi_pose_dataset.h5 --split_mode loro
```

3. **Optional CSI-MAE Pretraining + 3D Pose (`fk_6d` / `diffusion`)**:

```bash
python 02_ml_dl_models/pretraining/train_mae.py \
  --unlabeled_h5 artifacts/unlabeled_csi_mae.h5 --out_ckpt runs/pretrained_csi_mae.pt

python 02_ml_dl_models/training/train_pose_3d.py \
  --config 02_ml_dl_models/config_models.yaml \
  --h5_path artifacts/csi_pose_dataset.h5 \
  --decoder_type fk_6d --mae_ckpt runs/pretrained_csi_mae.pt
```

4. **Unseen-Room Empty-Baseline TTA & Automated Ablations**:

```bash
python 02_ml_dl_models/training/tta_adapt.py \
  --checkpoint runs/pose_dann/best_pose_dann.pt \
  --empty_room_h5 artifacts/unseen_room_empty.h5

python 02_ml_dl_models/evaluation/run_ablations.py \
  --h5_path artifacts/csi_pose_dataset.h5 --out_dir results/ablations/
```

---

## Step 5 — Live Real-Time Inference

```bash
# 2D OpenCV live skeleton
python 02_ml_dl_models/inference/live_demo.py \
  --config 01_data_labeling/config_labeling.yaml \
  --checkpoint runs/pose_dann/best_pose_dann.pt

# 3D Matplotlib live skeleton + DFS spectrogram
python 02_ml_dl_models/inference/live_demo_3d.py \
  --config 01_data_labeling/config_labeling.yaml \
  --checkpoint runs/pose_dann/3d_fk_6d/best_pose_3d.pt
```
