# Multistatic Wi-Fi CSI Human Pose & Activity Sensing Pipeline

A decoupled, publication-oriented RF sensing platform combining **1x commodity 3-antenna Wi-Fi router (TX)**, **3x spatially separated ESP32 / ESP32-S3 nodes (RX)**, and offline **AlphaPose** computer-vision supervision (with optional **HLK-LD2410 24 GHz mmWave radar** benchmarking).

The repository is split into two independent sub-projects—**`01_data_labeling/`** and **`02_ml_dl_models/`**—communicating strictly through a versioned HDF5 dataset contract (`shared/schema.py`).

---

## 1. System Architecture & Block Diagram

```mermaid
flowchart TB
    subgraph HW["Physical Layer (Multistatic RF + Ground Truth)"]
        direction LR
        TX["3-Antenna Wi-Fi Router<br/>Fixed 2.4 GHz Ch (20/40 MHz)<br/>100 Hz UDP Broadcast Pacer"]
        RX0["ESP32 Node 0<br/>(x0, y0, z0)"]
        RX1["ESP32 Node 1<br/>(x1, y1, z1)"]
        RX2["ESP32 Node 2<br/>(x2, y2, z2)"]
        CAM["USB Webcam<br/>30-60 FPS RGB"]
        RAD["Optional HLK-LD2410<br/>24 GHz mmWave Radar"]
        TX -. "Multipath RF + Human Reflections" .-> RX0
        TX -. "Multipath RF + Human Reflections" .-> RX1
        TX -. "Multipath RF + Human Reflections" .-> RX2
    end

    subgraph P1["01_data_labeling/ (Capture, Vision Labeling & DSP)"]
        direction TB
        CAP["collect_session.py<br/>3x Serial Threads + OpenCV Main Thread<br/>Nanosecond Host Clock + GPIO Sync"]
        AP["vision/run_alphapose.py & parse_poses.py<br/>COCO-17 -> Hip-Centered Torso Norm<br/>+ One-Euro Filter"]
        SYNC["vision/verify_sync.py<br/>Jump/Clap Cross-Correlation<br/>USB Latency Offset (ms)"]
        DSP["dsp/ Calibration Pipeline<br/>1. 100 Hz Uniform Resampling<br/>2. L2 AGC Norm + Hampel Filter<br/>3. Intra-Node Linear Phase Detrend<br/>4. Empty-Room / EMA Clutter Removal<br/>5. Bandpass (0.2-15 Hz) + PCA-STFT DFS"]
        EXP["export/build_hdf5.py<br/>Sliding Windows (1.0 s, 0.1 s stride)<br/>Pose Alignment (max 50 ms delta)"]

        CAP --> AP
        CAP --> DSP
        AP --> SYNC
        DSP --> SYNC
        SYNC --> EXP
        AP --> EXP
        DSP --> EXP
    end

    subgraph CONTRACT["shared/schema.py (Data Contract)"]
        H5[("csi_pose_dataset.h5<br/>csi: [N, 3, 2, 100, 52]<br/>dfs: [N, 3, F, T_spec]<br/>pose: [N, 17, 2/3] + pose_conf<br/>node_coords + room/subject/session IDs")]
    end

    subgraph P2["02_ml_dl_models/ (ML Sanity Check, Deep Learning & Live Demo)"]
        direction TB
        SPL["data/splits.py & torch_dataset.py<br/>Zero-Leakage Temporal / LOSO / LORO<br/>+ RF Augmentations & Packet-Drop Sim"]
        LGBM["ml_baseline/train_lightgbm.py<br/>Fast Cross-Session Activity Sanity Check"]
        ENC["dl_models/encoders.py<br/>Per-Node Dual-Stream Encoder<br/>(CSI 2D-CNN + DFS Spectrogram CNN)"]
        FUS["dl_models/pose_dann_net.py<br/>+ Physical (x,y,z) Geometry Encoding<br/>-> Cross-Node Transformer Encoder"]
        HEADS["Multi-Task & Domain-Invariant Heads<br/>1. Pose Head (Conf Smooth-L1 + Bone + Vel)<br/>2. Activity Head (Auxiliary CE)<br/>3. Room/Subject DANN Head (GRL)"]
        TTA["training/tta_adapt.py<br/>Empty-Room Few-Shot TTA"]
        EVAL["evaluation/metrics.py & run_ablations.py<br/>MPJPE, PA-MPJPE, PCK, Macro-F1, Latency"]
        LIVE["inference/live_demo.py<br/>Real-Time 3-Node Skeleton Stream"]

        SPL --> LGBM
        SPL --> ENC
        ENC --> FUS
        FUS --> HEADS
        HEADS --> TTA
        TTA --> EVAL
        HEADS --> LIVE
    end

    RX0 --> CAP
    RX1 --> CAP
    RX2 --> CAP
    CAM --> CAP
    RAD -.-> CAP
    EXP --> H5
    H5 --> SPL
```

---

## 2. Physical-Layer Design & Multistatic Geometry

Standard ESP32 and ESP32-S3 modules operate on a single 2.4 GHz RF chain ($\lambda \approx 12.5\text{ cm}$) with independent crystal oscillators. This architecture explicitly accounts for commodity RF limitations:

* **Resolving Fresnel Blind Zones:** A single TX–RX link forms concentric elliptical Fresnel zones where tangential motion produces near-zero phase/amplitude sensitivity. Placing three ESP32 nodes at non-collinear azimuths (ideally $90^\circ$ to $120^\circ$ separation around the room) ensures human motion crosses at least two links near-orthogonally.
* **No Invalid Cross-Node Phase Differencing:** Because each ESP32 has an unclocked independent oscillator, Carrier Frequency Offset (CFO), Sampling Frequency Offset (SFO), Packet Detection Delay (PDD), and PLL phase offsets do not cancel across boards. All phase calibration is performed **intra-node**, and cross-node fusion occurs in learned feature space conditioned on physical `(x, y, z)` coordinates.
* **Nyquist-Doppler Sampling Budget:** Steady packet injection at $f_s = 100\text{ Hz}$ via UDP broadcast supports unaliased radial limb velocities up to:
  $$v_{\max} = \frac{\lambda f_s}{4} \approx \frac{0.125 \times 100}{4} \approx 3.12\text{ m/s}$$
  This captures typical walking, sit-to-stand transitions, and rapid arm swings without Doppler aliasing.

---

## 3. Repository Structure

```text
wifi_csi_multistatic/
├── README.md
├── requirements.txt
├── shared/                         # Shared HDF5 schema, COCO-17 topology & YAML loader
├── 01_data_labeling/               # Standalone data capture, AlphaPose labeling & DSP
│   ├── config_labeling.yaml
│   ├── firmware/                   # ESP32 esp-csi setup & GPIO sync instructions
│   ├── capture/                    # UDP pacer, 3-node serial + webcam recorder, radar hook
│   ├── vision/                     # Offline AlphaPose runner, pose normalizer & sync verifier
│   ├── dsp/                        # Parser, AGC/phase sanitizer, clutter filter, DFS STFT
│   ├── export/                     # HDF5 dataset compiler
│   └── tests/                      # Synthetic raw session generator & labeling pytest suite
└── 02_ml_dl_models/                # Standalone ML/DL training, TTA, ablations & inference
    ├── config_models.yaml
    ├── data/                       # Leakage-free Temporal/LOSO/LORO splitters & augmentations
    ├── ml_baseline/                # Statistical/spectral feature extractor + LightGBM
    ├── dl_models/                  # Dual-branch encoders, Cross-Node Transformer + DANN, losses
    ├── training/                   # PyTorch training loop & unseen-room empty-baseline TTA
    ├── evaluation/                 # Pose/activity metrics & automated ablation harness
    ├── inference/                  # Live 3-ESP32 serial -> skeleton inference demo
    └── tests/                      # Modeling pipeline pytest suite
```

---

## 4. Signal Model & DSP Pipeline (`01_data_labeling/dsp/`)

The complex CSI measured at node $m \in \{0, 1, 2\}$ and subcarrier $k \in \{1, \dots, K\}$ is modeled as:

$$H_{m,k}(t) = G_{\text{AGC},m}(t) \cdot \left( H_{m,k}^{\text{static}} + \sum_{l \in \mathcal{D}} \alpha_{m,l}(t) e^{-j 2\pi f_k \tau_{m,l}(t)} \right) e^{-j\left(\phi_{\text{CFO},m}(t) + 2\pi \Delta f_k (\tau_{\text{SFO},m}(t) + \tau_{\text{PDD},m}) + \phi_{\text{PLL},m}\right)} + n_{m,k}(t)$$

| Stage | Target Artifact | Implementation |
| :--- | :--- | :--- |
| **1. QC & Resampling** | Packet jitter, short drops | MAC + packet length filter; reject gaps exceeding 50 ms; resample real/imag separately onto uniform 100 Hz grid. |
| **2. AGC Suppression** | Gain jumps $G_{\text{AGC},m}(t)$ | Per-frame L2 subcarrier power normalization + sliding Hampel outlier filter. |
| **3. Phase Sanitization** | $\phi_{\text{CFO}}$, $\tau_{\text{SFO}}$, $\tau_{\text{PDD}}$ | Unwrap across subcarriers $k$ and subtract least-squares linear fit $\hat{a}k + \hat{b}$ per frame (optional subcarrier ratio mode). |
| **4. Clutter Removal** | Static furniture $H_{m,k}^{\text{static}}$ | Subtract matched empty-room baseline mean or slow exponential moving average (EMA). |
| **5. Bandpass & DFS** | Noise $n_{m,k}(t)$ & motion velocity | 3rd-order zero-phase Butterworth bandpass (`0.2–15 Hz`) + PCA-denoised STFT Doppler spectrograms. |

---

## 5. Shared HDF5 Data Contract (`shared/schema.py`)

`01_data_labeling/` writes—and `02_ml_dl_models/` reads—a single compressed `.h5` file with the following datasets:

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `csi` | `[N, 3, 2, 100, 52]` | `float32` | 3 nodes, `[sanitized_amp, sanitized_phase]`, 1.0 s @ 100 Hz, 52 active subcarriers (verify count for your ESP-IDF config) |
| `dfs` | `[N, 3, F, T_spec]` | `float32` | Per-node PCA-denoised Doppler Frequency Shift spectrogram |
| `pose` | `[N, 17, 2]` | `float32` | Hip-centered, torso-scaled COCO-17 keypoints (`[..., 3]` if 3D lifted) |
| `pose_conf` | `[N, 17]` | `float32` | AlphaPose per-joint confidence scores in `[0, 1]` |
| `node_coords` | `[N, 3, 3]` | `float32` | Physical `(x, y, z)` coordinates (m) of the 3 ESP32 nodes relative to router |
| `room_id` | `[N]` | `int64` | Room identifier for LORO splits and DANN domain head |
| `subject_id` | `[N]` | `int64` | Participant identifier for LOSO splits |
| `session_id` | `[N]` | `int64` | Recording session identifier enforcing zero-leakage splits |
| `activity_id` | `[N]` | `int64` | Discrete class label (`empty`, `standing`, `sitting`, `walking`, `fall`, `negative_control`) |

---

## 6. Quickstart Guide

### Step 0 — Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 1 — Verify Both Pipelines on Synthetic Data (Before Connecting Hardware)
```bash
# Generate synthetic 3-node CSI + AlphaPose sessions and build HDF5
pytest 01_data_labeling/tests/test_labeling_pipeline.py -v

# Verify leakage-free splits, LightGBM baseline, and PyTorch DANN training step
pytest 02_ml_dl_models/tests/test_model_pipeline.py -v
```

### Step 2 — Run Real Data Collection & Labeling (`01_data_labeling/`)
1. Flash all 3 ESP32 / ESP32-S3 boards per `01_data_labeling/firmware/esp32_csi_setup.md` and lock the 3-antenna router to a fixed 2.4 GHz channel.
2. Update COM/TTY ports, router MAC, and node `(x, y, z)` coordinates in `01_data_labeling/config_labeling.yaml`.
3. Record an **empty-room baseline** first, followed by active sessions (perform 3 claps/jumps at session start for latency calibration):
```bash
python 01_data_labeling/capture/collect_session.py \
  --config 01_data_labeling/config_labeling.yaml \
  --room_id 0 --subject_id 1 --activity walking --duration 60
```
4. Extract AlphaPose keypoints offline, verify CSI-to-video sync, and export the HDF5 dataset:
```bash
python 01_data_labeling/vision/run_alphapose.py --sessions_dir raw_sessions/
python 01_data_labeling/vision/verify_sync.py --session_dir raw_sessions/room0_subj1_walking_01/
python 01_data_labeling/export/build_hdf5.py \
  --config 01_data_labeling/config_labeling.yaml \
  --raw_root raw_sessions/ \
  --out_path artifacts/csi_pose_dataset.h5
```

### Step 3 — Train Models, Run Ablations & Launch Live Demo (`02_ml_dl_models/`)
```bash
# 1. Fast LightGBM hardware & DSP sanity check (cross-session split)
python 02_ml_dl_models/ml_baseline/train_lightgbm.py \
  --h5_path artifacts/csi_pose_dataset.h5 --split_mode temporal

# 2. Train MultistaticCSIPoseNet (Leave-One-Room-Out generalization)
python 02_ml_dl_models/training/train_pose.py \
  --config 02_ml_dl_models/config_models.yaml \
  --h5_path artifacts/csi_pose_dataset.h5 \
  --split_mode loro

# 3. Optional Few-Shot Test-Time Adaptation on an unseen room's empty baseline
python 02_ml_dl_models/training/tta_adapt.py \
  --checkpoint runs/best_pose_dann.pt \
  --empty_room_h5 artifacts/unseen_room_empty.h5

# 4. Run full PhD ablation matrix (1/2/3 nodes, DSP stages, losses, packet drops)
python 02_ml_dl_models/evaluation/run_ablations.py \
  --h5_path artifacts/csi_pose_dataset.h5 --out_dir results/ablations/

# 5. Real-time 3-ESP32 skeleton visualization
python 02_ml_dl_models/inference/live_demo.py \
  --config 01_data_labeling/config_labeling.yaml \
  --checkpoint runs/best_pose_dann.pt
```

---

## 7. Evaluation Protocol & Negative Controls

Adjacent 100 Hz CSI windows are highly correlated; random frame-level splits inflate accuracy artificially. All evaluations in `02_ml_dl_models/` enforce strict session-grouped splits:

* **Temporal In-Domain:** Train on earlier sessions, evaluate on separate recording days in the same room.
* **Leave-One-Subject-Out (LOSO):** Evaluate on unseen participants.
* **Leave-One-Room-Out (LORO):** Train in Rooms A & B; evaluate zero-shot and after empty-room TTA in unseen Room C.
* **Required Negative Controls:** Include empty-room traffic, oscillating pedestal fans, moving doors/chairs, and shifted furniture sessions to measure false-alarm robustness alongside **MPJPE**, **PA-MPJPE**, **PCK@0.2 / PCK@0.5**, **Macro-F1**, and inference latency (ms).