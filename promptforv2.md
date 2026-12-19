# Role & Objective (Add-On Upgrade Patch)
You are working inside an existing, already-implemented `wifi_csi_multistatic/` repository containing `shared/`, `01_data_labeling/`, and `02_ml_dl_models/`.

Extend this codebase with two high-impact upgrades while keeping full backward compatibility with the existing 2D AlphaPose pipeline via YAML configuration flags:
1. **Monocular 3D Pose Lifting (`01_data_labeling/`)**: Lift 2D AlphaPose COCO-17 tracks into root-relative 3D skeletons (H36M-17 topology) via a pluggable **MotionBERT** backend (plus a fast unlabeled-CSI HDF5 exporter for self-supervised pretraining).
2. **State-of-the-Art 3D Deep Learning Suite (`02_ml_dl_models/`)**: Add **Masked CSI Autoencoder (CSI-MAE)** self-supervised pretraining, a **Differentiable 6D-Rotation Forward Kinematics (FK)** head, an optional lightweight **Conditional DDIM Diffusion** pose refinement head, 3D evaluation metrics (MPJPE, 3D PA-MPJPE, MPJVE), and a live 3D skeleton viewer.

Do **not** break existing 2D tests, schemas, or CLI entrypoints. Every new capability must be opt-in through `config_labeling.yaml` and `config_models.yaml`.

---

## Files to Add or Update

```text
wifi_csi_multistatic/
├── shared/
│   ├── schema.py                           # [UPDATE] Add H36M-17 topology, kinematic tree parents, 3D & unlabeled HDF5 keys
│   └── kinematics_utils.py                 # [NEW] Shared COCO-17 -> H36M-17 mapper, bone lengths, 6D rotation <-> rotmat
├── 01_data_labeling/
│   ├── config_labeling.yaml                # [UPDATE] Add lift_3d backend config & unlabeled export settings
│   ├── vision/
│   │   ├── lift_3d.py                      # [NEW] Pluggable Monocular 3D Lifter (MotionBERT + WHAM adapter + synthetic test mock)
│   │   └── parse_poses.py                  # [UPDATE] Add optional 3D post-smoothing & root-relative H36M-17 output
│   ├── export/
│   │   ├── build_hdf5.py                   # [UPDATE] Conditionally write pose_3d [N,17,3], bone_lengths [N,16], pose_rot_6d
│   │   └── build_unlabeled_hdf5.py         # [NEW] Export webcam-free raw 3-ESP32 sessions for MAE pretraining
│   └── tests/
│       └── test_3d_labeling.py             # [NEW] Verify COCO->H36M mapping, 3D lifting, FK round-trip, & HDF5 schema
└── 02_ml_dl_models/
    ├── config_models.yaml                  # [UPDATE] Add MAE pretraining, decoder_type (coord | fk_6d | diffusion), & 3D loss weights
    ├── pretraining/
    │   ├── mae_csi.py                      # [NEW] Masked CSI Autoencoder (block/tube time-subcarrier masking across 3 nodes)
    │   └── train_mae.py                    # [NEW] Self-supervised pretraining loop exporting pretrained encoder weights
    ├── dl_models/
    │   ├── kinematics.py                   # [NEW] Differentiable Gram-Schmidt 6D rotation -> 3x3 rotmat -> Forward Kinematics layer
    │   ├── diffusion_head.py               # [NEW] Lightweight conditional DDIM denoiser (5-10 step sampling) conditioned on RF embeddings
    │   ├── pose_3d_net.py                  # [NEW] Upgraded MultistaticCSI3DPoseNet supporting MAE init, fk_6d, diffusion, & DANN
    │   └── losses_3d.py                    # [NEW] Confidence-weighted 3D MPJPE, 6D geodesic/rotation, velocity (MPJVE), & DANN losses
    ├── training/
    │   └── train_pose_3d.py                # [NEW] Supports MAE weight loading, warmup encoder unfreezing, AMP, & 3D checkpoints
    ├── evaluation/
    │   └── metrics.py                      # [UPDATE] Add 3D Kabsch PA-MPJPE, N-MPJPE, 3D PCK@150mm, MPJVE, & bone-length std
    ├── inference/
    │   └── live_demo_3d.py                 # [NEW] Real-time 3-ESP32 serial -> DSP -> 3D rotating skeleton + DFS plot
    └── tests/
        └── test_3d_dl_pipeline.py          # [NEW] End-to-end pytest for MAE -> weight load -> FK/Diffusion train -> 3D metrics
```

---

# ==============================================================================
# UPGRADE 1 — SHARED KINEMATICS & MONOCULAR 3D LABELING (`shared/`, `01_data_labeling/`)
# ==============================================================================

### 1. Shared Topology & Rotation Math (`shared/schema.py`, `shared/kinematics_utils.py`)
- Define the standard **H36M-17** 3D skeleton topology (root `0: Pelvis`, `1: RHip`, `2: RKnee`, `3: RAnkle`, `4: LHip`, `5: LKnee`, `6: LAnkle`, `7: Spine`, `8: Thorax`, `9: Neck/Nose`, `10: Head`, `11: LShoulder`, `12: LElbow`, `13: LWrist`, `14: RShoulder`, `15: RElbow`, `16: RWrist`) alongside its directed kinematic parent tree (`PARENT_INDICES` of length 17, with `-1` for Pelvis) and canonical bone vectors.
- Implement `coco17_to_h36m17(kp_2d, conf)`:
  - Computes `Pelvis = 0.5 * (LHip + RHip)`, `Thorax = 0.5 * (LShoulder + RShoulder)`, `Spine = 0.5 * (Pelvis + Thorax)`, and maps all remaining joints cleanly while propagating minimum/mean confidence scores.
- Extend HDF5 schema constants (backward compatible):
  - `pose_3d`: `float32 [N, 17, 3]` (root-relative meters, pelvis at `[0, 0, 0]`, normalized Y-up or Z-up coordinate convention)
  - `bone_lengths`: `float32 [N, 16]` (exact Euclidean length of each child-to-parent bone per sample)
  - `pose_rot_6d`: `float32 [N, 16, 6]` (optional continuous 6D bone-orientation targets for direct rotation supervision)
  - Unlabeled MAE HDF5 schema: `csi [M, 3, 2, T, K]`, `dfs [M, 3, F, T_spec]`, `node_coords [M, 3, 3]`, `room_id [M]`.

### 2. Monocular 3D Lifter (`01_data_labeling/vision/lift_3d.py`)
Build a clean abstract base class `Monocular3DLifter` with three concrete implementations selectable in `config_labeling.yaml`:
1. **`MotionBERTLifter`**:
   - Converts AlphaPose 2D tracks to H36M-17 normalized image coordinates `[-1, 1]` preserving aspect ratio.
   - Feeds overlapping temporal clips (default `clip_len=243` frames with center-weighted overlap blending) through MotionBERT's DSTformer checkpoint (configurable `checkpoint_path` and repo path, raising a clear setup message with download instructions if weights are absent).
   - Supports horizontal flip-test augmentation (average original prediction with flipped-back prediction for smoother 3D depth).
   - Converts output into root-relative metric coordinates (scaled using a configurable subject height or canonical torso height of `0.52 m` when height is unknown).
2. **`External3DAdapter`**:
   - Imports precomputed 3D joints from external tools (**WHAM** or **4DHumans / HMR 2.0** `.pkl`/`.npz` exports) and maps them into the exact `H36M-17` `[T_frames, 17, 3]` format so the user can swap vision teachers later with zero pipeline rewrites.
3. **`MockAnalytical3DLifter`**:
   - Deterministic, dependency-free 2D-to-3D lifter for CI/synthetic testing that constructs valid 3D skeletons with realistic limb lengths and depth cycles so `pytest` runs anywhere without GPU checkpoints.
- Apply optional One-Euro or Savitzky-Golay temporal smoothing per 3D joint, and store `pose_3d`, `bone_lengths`, and `pose_conf` during `build_hdf5.py`.

### 3. Unlabeled CSI Exporter (`01_data_labeling/export/build_unlabeled_hdf5.py`)
- Processes long, webcam-free 3-ESP32 raw capture directories (e.g., background daily room recordings) through the exact same `dsp/` calibration and resampling pipeline.
- Exports sliding windows into `artifacts/unlabeled_csi_mae.h5` for self-supervised pretraining.

---

# ==============================================================================
# UPGRADE 2 — ADVANCED 3D DEEP LEARNING (`02_ml_dl_models/`)
# ==============================================================================

### 1. Self-Supervised Masked CSI Autoencoder (`pretraining/mae_csi.py`, `train_mae.py`)
- **Input:** Unlabeled 3-node CSI `[B, 3, 2, 100, 52]` and `node_coords [B, 3, 3]`.
- **Patchification & RF-Aware Masking:**
  - Split each node's `[2, 100, 52]` tensor into non-overlapping patches (e.g., patch size `(10, 4)` -> `10 x 13 = 130` patches per node) projected to `embed_dim`.
  - Implement **structured block/tube masking** (masking `65%` of patches across contiguous time–subcarrier blocks rather than isolated pixels) so the encoder cannot cheat via local linear interpolation and must learn multipath dynamics and cross-node coherence.
  - Add 2D (time, subcarrier) positional encodings + physical `(x, y, z)` node geometry embeddings.
- **Encoder–Decoder:** Encode only visible tokens through a shared Transformer/CNN-Transformer backbone + cross-node attention; reconstruct masked patches using a shallow 2-layer Transformer decoder.
- **Objective:** Normalized MSE loss computed strictly on masked patches.
- **Weight Export:** Save clean encoder state dict (`pretrained_csi_mae.pt`) with a helper `load_mae_backbone(model, ckpt_path, strict=False)` for downstream 3D pose fine-tuning.

### 2. Differentiable Forward Kinematics & 6D Rotation Layer (`dl_models/kinematics.py`)
- Implement Zhou et al. continuous 6D rotation mapping:
  - `rot6d_to_rotmat(x)`: `[B, ..., 6]` -> Gram-Schmidt orthonormalization -> `[B, ..., 3, 3]` valid $SO(3)$ rotation matrices (numerically stabilized with `eps=1e-6`).
- Implement `DifferentiableFK(nn.Module)`:
  - Takes predicted local 6D rotations `[B, 16, 6]` (or per-bone unit direction vectors + bone lengths) and bone lengths `[B, 16]` (either predicted via a low-variance subject bone-length head or fixed canonical lengths).
  - Traverses the H36M-17 kinematic tree from root `Pelvis = (0, 0, 0)` outward to wrists/ankles/head, outputting `[B, 17, 3]` 3D joint positions whose bone lengths match anatomical constraints by construction.
  - Include a unit test confirming differentiability (`loss.backward()` flows non-zero gradients to all 6D rotation parameters) and exact bone-length preservation.

### 3. Conditional DDIM Diffusion Pose Head (`dl_models/diffusion_head.py`)
- Build an optional, lightweight conditional denoising MLP/Transformer operating directly on 3D pose targets `x_0` (`[B, 17, 3]` or `[B, 16, 6]`) conditioned on the fused multistatic RF embedding `c [B, D_fused]` via FiLM (scale/shift) or cross-attention.
- Implement cosine beta schedule (`T_train = 100` diffusion steps), forward noising `q_sample`, epsilon/v-prediction training loss, and fast deterministic **DDIM sampling** (`num_inference_steps = 8`) so inference remains viable for near-real-time demos and avoids deterministic L1 "blurred average limb" artifacts under multipath ambiguity.
- Support multi-hypothesis evaluation (sampling $K$ hypotheses and averaging or reporting best-of-$K$ vs. mean-of-$K$ in evaluation).

### 4. Unified 3D Model, Losses & Training (`pose_3d_net.py`, `losses_3d.py`, `train_pose_3d.py`)
- **`MultistaticCSI3DPoseNet`**:
  - Supports loading pretrained CSI-MAE backbone weights (`mae_ckpt_path`).
  - Retains dual CSI + DFS encoding, physical `(x, y, z)` geometry embeddings, Cross-Node Transformer fusion, optional auxiliary activity head, and the Gradient Reversal Layer (GRL) room/subject DANN head.
  - Configurable `decoder_type`:
    - `"coord"`: Direct 3D coordinate regression `[B, 17, 3]` (baseline comparison).
    - `"fk_6d"`: Predicts `[B, 16, 6]` rotations + `[B, 16]` bone scales -> `DifferentiableFK` -> `[B, 17, 3]`.
    - `"diffusion"`: Conditional DDIM head over 3D joints or 6D rotations -> `DifferentiableFK`.
- **`losses_3d.py`**:
  - Confidence-weighted 3D MPJPE + Smooth-L1 loss (`mask = conf >= 0.3`).
  - Bone-length / rotation consistency loss.
  - Temporal velocity loss (MPJVE) when consecutive sequence windows are batched (`[B, S, 17, 3]`).
  - Domain-adversarial room/subject cross-entropy loss with ramped GRL `alpha`.
- **`train_pose_3d.py`**:
  - Supports 2-stage fine-tuning when initialized from MAE: freeze encoder for `warmup_epochs` (e.g., 5 epochs) while training heads, then unfreeze encoder with a lower learning rate (`0.1x` backbone LR multiplier).
  - Logs 3D MPJPE, PA-MPJPE, MPJVE, and room discriminator accuracy to TensorBoard.

### 5. 3D Metrics & Live 3D Viewer (`evaluation/metrics.py`, `inference/live_demo_3d.py`)
- **`metrics.py`**:
  - `mpjpe_mm(pred, gt, conf)`: Root-relative Euclidean error in millimeters.
  - `pa_mpjpe_mm(pred, gt, conf)`: Optimal 3D rigid alignment (rotation + translation + uniform scale via SVD/Kabsch algorithm, handling reflections cleanly with `det(R) = +1`) before computing MPJPE.
  - `n_mpjpe_mm(pred, gt, conf)`: Scale-only normalized MPJPE.
  - `pck_3d(pred, gt, threshold_mm=150.0)` and per-limb group breakdown (torso, upper arms, wrists, thighs, ankles).
  - `mpjve_mm(pred_seq, gt_seq)`: Mean Per-Joint Velocity Error across consecutive frames.
- **`live_demo_3d.py`**:
  - Extends real-time 3-ESP32 capture + DSP to render an interactive 3D wireframe skeleton (`matplotlib` 3D axes with fixed floor grid and configurable viewing elevation/azimuth) updated live alongside a scrolling DFS Doppler spectrogram.

---

## Execution Rules
1. **Execute in 3 clean phases** without truncating any files:
   - **Phase A:** `shared/schema.py`, `shared/kinematics_utils.py`, and all `01_data_labeling/` 3D lifting + unlabeled HDF5 updates + `test_3d_labeling.py`.
   - **Phase B:** `02_ml_dl_models/pretraining/` (CSI-MAE) and `02_ml_dl_models/dl_models/` (`kinematics.py`, `diffusion_head.py`, `pose_3d_net.py`, `losses_3d.py`).
   - **Phase C:** `train_pose_3d.py`, 3D updates to `evaluation/metrics.py`, `inference/live_demo_3d.py`, `config_models.yaml`, and `test_3d_dl_pipeline.py`.
2. Verify all tensor shapes explicitly in comments (e.g., `# [B, 16, 6] -> [B, 17, 3]`) and include zero `# TODO` placeholders.
3. After each phase, give the exact `pytest` and CLI verification commands before moving to the next phase.

Begin with **Phase A** now.