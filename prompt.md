# Role & Overall Goal
Act as a Principal RF Signal Processing Engineer, Embedded Systems Architect, and PyTorch Research Scientist. Build a modular, publication-grade codebase for a **multistatic Wi-Fi CSI human pose reconstruction and activity recognition system** using **1x 3-antenna Wi-Fi router (TX)**, **3x spatially separated ESP32 / ESP32-S3 nodes (RX)**, and **AlphaPose** webcam ground truth (with an optional **HLK-LD2410 24 GHz mmWave radar** benchmark hook).

## Strict Architectural Decoupling
Organize the repository into **two independent top-level directories** plus a thin shared schema contract so the labeling pipeline and the ML/DL pipeline can be developed, tested, and rerun independently:

```text
wifi_csi_multistatic/
├── README.md
├── requirements.txt
├── shared/
│   ├── schema.py                   # Single source of truth: HDF5 keys, tensor shapes, COCO-17 bones, activity map
│   └── config_loader.py            # Shared YAML loader with validation
├── 01_data_labeling/               # PART 1: Hardware capture, AlphaPose labeling, DSP & HDF5 export
│   ├── config_labeling.yaml
│   ├── firmware/
│   │   └── esp32_csi_setup.md      # esp-csi menuconfig, MAC filter, 921600 baud, GPIO sync wiring
│   ├── capture/
│   │   ├── udp_pacer.py            # Drift-compensated 100 Hz UDP broadcast packet generator
│   │   ├── collect_session.py      # 3x ESP32 serial threads + OpenCV main-thread recorder + live HUD
│   │   └── radar_logger.py         # Optional HLK-LD2410 UART logger
│   ├── vision/
│   │   ├── run_alphapose.py        # Offline AlphaPose batch wrapper (COCO-17 + pose tracking)
│   │   ├── parse_poses.py          # Hip-centered torso-scale normalization + One-Euro smoothing
│   │   └── verify_sync.py          # Clap/jump cross-correlation aligning CSI energy spikes to pose velocity
│   ├── dsp/
│   │   ├── parser.py               # Robust CSI_DATA parser & active subcarrier selector (52/56 configurable)
│   │   ├── calibration.py          # Per-frame L2 AGC normalization, Hampel filter, intra-node linear phase sanitization
│   │   ├── clutter_and_filters.py  # Empty-room/EMA static clutter removal & zero-phase Butterworth bandpass
│   │   └── spectrograms.py         # PCA-denoised STFT Doppler Frequency Shift (DFS) spectrogram builder
│   ├── export/
│   │   └── build_hdf5.py           # 100 Hz uniform resampling, sliding windows, pose alignment -> .h5
│   └── tests/
│       ├── generate_synthetic_sessions.py  # Synthetic raw ESP32 CSV + AlphaPose JSON generator
│       └── test_labeling_pipeline.py       # Verifies capture schema, DSP stages, sync, and HDF5 contract
└── 02_ml_dl_models/                # PART 2: Independent ML/DL training, TTA, ablations & live inference
    ├── config_models.yaml
    ├── data/
    │   ├── splits.py               # Leakage-free Temporal, LOSO, and LORO group splitters
    │   └── torch_dataset.py        # HDF5 PyTorch Dataset + RF augmentations + packet-drop stress simulator
    ├── ml_baseline/
    │   ├── feature_extract.py      # Time, statistical, spectral & cross-node envelope features
    │   └── train_lightgbm.py       # Fast cross-session activity sanity-check classifier
    ├── dl_models/
    │   ├── encoders.py             # Dual-branch per-node CSI 2D-ResNet/CNN + DFS spectrogram encoder
    │   ├── pose_dann_net.py        # Geometry-aware Cross-Node Transformer + Gradient Reversal DANN head
    │   └── losses.py               # Confidence-weighted Smooth-L1/MPJPE + bone-length + velocity + DANN loss
    ├── training/
    │   ├── train_pose.py           # AMP PyTorch training loop, AdamW, cosine LR, TensorBoard, checkpoints
    │   └── tta_adapt.py            # Unseen-room Few-Shot Test-Time Adaptation via empty-room CSI
    ├── evaluation/
    │   ├── metrics.py              # MPJPE, PA-MPJPE, PCK@0.2/0.5, per-limb breakdown, Macro-F1, latency
    │   └── run_ablations.py        # Automated 1/2/3-node, DSP-stage, loss, and packet-drop ablation runner
    ├── inference/
    │   └── live_demo.py            # Real-time 3-ESP32 serial buffer -> DSP -> PyTorch skeleton stream
    └── tests/
        └── test_model_pipeline.py  # Verifies zero-leakage splits, LightGBM baseline, DL train step & metrics
```

## Shared Physical-Layer & Data Contract (`shared/schema.py`)
- **RF Constraint:** Each ESP32 has a single RF chain and an independent crystal oscillator. Do **not** implement raw cross-node phase differencing (unsynchronized CFO/PLL offsets do not cancel). Sanitize phase intra-node only, and fuse across the 3 nodes in representation space using physical `(x, y, z)` node coordinates.
- **HDF5 Output Contract** (written by `01_data_labeling/export/build_hdf5.py` and consumed by `02_ml_dl_models/`):
  - `csi`: `float32 [N, 3, 2, T, K]` (3 nodes, `[amplitude, sanitized_phase]`, `T=100` samples @ 100 Hz, `K=52` active subcarriers)
  - `dfs`: `float32 [N, 3, F, T_spec]` (per-node Doppler Frequency Shift spectrograms)
  - `pose`: `float32 [N, 17, C]` (root-normalized COCO-17 keypoints; `C=2` default, extensible to `C=3`)
  - `pose_conf`: `float32 [N, 17]` (AlphaPose per-joint confidence in `[0, 1]`)
  - `node_coords`: `float32 [N, 3, 3]` (physical `(x, y, z)` meters of each ESP32 relative to router)
  - `room_id`, `subject_id`, `session_id`, `activity_id`: `int64 [N]`

---

# ==============================================================================
# PART 1 PROMPT — DATA COLLECTION, DSP & ALPHAPOSE LABELING (`01_data_labeling/`)
# ==============================================================================
Build `shared/` and the entire `01_data_labeling/` directory as a self-contained data-engineering package that produces verified HDF5 datasets from raw hardware recordings.

### Part 1 Requirements
1. **Firmware Setup Guide (`firmware/esp32_csi_setup.md`):** Document exact `esp-csi` configuration: fixed 2.4 GHz channel/bandwidth, TX router MAC filter, `921600` baud UART, AGC/gain logging options, and shared 10 Hz GPIO hardware sync pulse wiring across all 3 ESP32s.
2. **Synchronized Capture (`capture/`):**
   - `udp_pacer.py`: Precision 100 Hz UDP broadcast generator using `time.perf_counter()` drift compensation.
   - `collect_session.py`: Spawns 3 daemon serial reader threads (`COMx` on Windows / `/dev/ttyUSBx` on Linux) + 1 UDP pacer thread, while recording webcam video on the main thread via OpenCV. Stamps every CSI row and video frame with `time.time_ns()`. Saves raw `node_{0,1,2}.csv`, `video.mp4`, `frame_ts.csv`, and `meta.json` (`room_id`, `subject_id`, `activity`, `session_type` including `empty_baseline` and `negative_control`, `node_coords`, `sync_offset_ms`). Includes a live terminal HUD showing per-node Hz and low-rate warnings below 85 Hz, with graceful `Ctrl+C` shutdown.
   - `radar_logger.py`: Optional background UART logger for an HLK-LD2410 24 GHz radar stamped with `time.time_ns()`.
3. **AlphaPose Extraction & Sync Verification (`vision/`):**
   - `run_alphapose.py`: CLI wrapper to execute offline AlphaPose (`--pose_track`) over one or more session folders.
   - `parse_poses.py`: Maps `image_id` to `frame_ts.csv`, selects the tracked target person, centers keypoints on the hip midpoint `(joints 11, 12)`, scales by torso length `(shoulder midpoint [5, 6] to hip midpoint)`, and applies a configurable One-Euro filter while retaining raw confidence scores.
   - `verify_sync.py`: Cross-correlates the 3-node dynamic CSI variance envelope against vertical wrist/hip velocity during a 3-jump/clap sync gesture to measure USB latency offset (ms), writes `sync_offset_ms` into `meta.json`, and saves an overlay plot.
4. **Pure-Function DSP Pipeline (`dsp/`):**
   - `parser.py`: Parses ESP32 `CSI_DATA` lines with configurable `[imag, real]` ordering, router MAC filter, and active subcarrier indexing.
   - `calibration.py`: Applies per-frame L2 subcarrier power normalization (AGC step suppression), sliding Hampel outlier filtering, and intra-node phase unwrapping + linear least-squares detrending (`a*k + b` subtraction) to mitigate CFO/SFO/PDD. Include an optional flag for intra-node subcarrier ratio (`H_k / H_ref`).
   - `clutter_and_filters.py`: Subtracts either a matched `empty_baseline` session mean or slow EMA per subcarrier, followed by zero-phase 3rd-order Butterworth bandpass filtering (`0.2–15.0 Hz`).
   - `spectrograms.py`: Runs PCA across subcarriers and computes STFT magnitude DFS spectrograms per node.
5. **HDF5 Builder & Synthetic Verification (`export/`, `tests/`):**
   - `build_hdf5.py`: Applies `sync_offset_ms`, interpolates real/imaginary CSI onto a uniform 100 Hz grid (rejecting windows spanning gaps exceeding 50 ms), runs DSP, extracts sliding windows (`T=100`, `stride=10`), aligns each window center to the nearest AlphaPose timestamp (rejecting offsets exceeding 50 ms), and writes the compressed HDF5 dataset conforming strictly to `shared/schema.py`.
   - `generate_synthetic_sessions.py` & `test_labeling_pipeline.py`: Generates realistic multi-room synthetic sessions (simulated AGC steps, CFO/SFO phase ramps, Doppler motion correlated with synthetic COCO-17 skeletons) and validates the entire `01_data_labeling/` pipeline via `pytest`.

---

# ==============================================================================
# PART 2 PROMPT — ML & DL MODELING, TRAINING & INFERENCE (`02_ml_dl_models/`)
# ==============================================================================
Build the entire `02_ml_dl_models/` directory as a self-contained modeling package that consumes ONLY the standardized HDF5 artifact defined in `shared/schema.py` (importing pure DSP helpers solely for `inference/live_demo.py`).

### Part 2 Requirements
1. **Zero-Leakage Splits & RF Augmentations (`data/`):**
   - `splits.py`: Group-based splitters for **Temporal Cross-Session**, **Leave-One-Subject-Out (LOSO)**, and **Leave-One-Room-Out (LORO)** with hard assertions verifying disjoint `session_id` sets across train, validation, and test partitions.
   - `torch_dataset.py`: Lazy/indexed HDF5 PyTorch `Dataset` implementing RF-specific augmentations (random circular time shift, Gaussian SNR noise, random subcarrier dropout, and configurable random packet-drop simulation from 0% to 50%).
2. **Fast ML Sanity Baseline (`ml_baseline/`):**
   - `feature_extract.py` & `train_lightgbm.py`: Extracts per-node time-domain stats (mean, std, IQR, skewness), FFT band energies, and pairwise cross-node envelope correlations to train a LightGBM activity classifier across sessions/subjects before deep learning.
3. **Physics-Informed Deep Learning Architecture (`dl_models/`):**
   - `encoders.py`: Dual-branch per-node encoder fusing a 2D ResNet/CNN on sanitized CSI `[2, T, K]` with a 2D CNN on DFS spectrograms `[1, F, T_spec]`.
   - `pose_dann_net.py`: Adds learned MLP projections of each node's physical `(x, y, z)` coordinates to node embeddings, fuses the 3 multistatic views via a multi-layer **Cross-Node Transformer Encoder**, and branches into: (a) Pose regression head `[B, 17, C]`, (b) Optional auxiliary activity classifier head, and (c) Room/Subject Domain-Adversarial classifier preceded by a **Gradient Reversal Layer (GRL)** with scheduleable `alpha`.
   - `losses.py`: Composite loss combining confidence-weighted Smooth-L1/MPJPE (masking joints with `conf < 0.3`), COCO-17 rigid bone-length consistency loss, temporal velocity smoothness loss, and GRL domain-adversarial cross-entropy loss.
4. **Training & Unseen-Room Adaptation (`training/`):**
   - `train_pose.py`: Full CUDA/AMP training loop with AdamW, cosine LR decay, GRL `alpha` warm-up schedule, gradient clipping, TensorBoard logging, best-checkpoint saving, and deterministic seeding.
   - `tta_adapt.py`: Few-Shot Test-Time Adaptation routine accepting 15–30 seconds of unlabeled empty-room CSI from an unseen room to recalibrate static clutter baselines and update BatchNorm running stats prior to evaluation.
5. **Evaluation, Ablations & Real-Time Demo (`evaluation/`, `inference/`, `tests/`):**
   - `metrics.py`: Computes MPJPE, Procrustes-Aligned MPJPE (PA-MPJPE), PCK@0.2, PCK@0.5, per-limb breakdown (torso, upper limbs, wrists, lower limbs, ankles), activity/fall Macro-F1, negative-control false alarm rate, and single-window inference latency (ms).
   - `run_ablations.py`: Automated CLI benchmark running: (1) 1 vs. 2 vs. 3 ESP32 nodes, (2) amplitude-only vs. +sanitized phase vs. +DFS, (3) pose-only vs. +bone/velocity vs. +DANN, and (4) 0%/10%/30%/50% packet-drop stress tests, exporting CSV and Markdown summary tables.
   - `live_demo.py`: Sliding-window real-time inference loop reading all 3 ESP32 serial streams, running live DSP calibration, executing `MultistaticCSIPoseNet`, and rendering live 2D/3D skeleton predictions.
   - `test_model_pipeline.py`: End-to-end `pytest` verification running on the synthetic HDF5 produced by Part 1.

---

# Execution Rules
1. Implement **Part 1 (`shared/` + `01_data_labeling/`) completely first**, and pause with exact shell commands to run `pytest 01_data_labeling/tests/test_labeling_pipeline.py`.
2. After confirmation, implement **Part 2 (`02_ml_dl_models/`) completely**, and provide exact shell commands to run `pytest 02_ml_dl_models/tests/test_model_pipeline.py` and `run_ablations.py`.
3. Write complete, fully typed Python 3.10+ code with explicit tensor shape comments (e.g., `# [B, 3, 2, 100, 52]`) and zero `# TODO` stubs.

Start with **shared/** and **Part 1 (`01_data_labeling/`)** now.