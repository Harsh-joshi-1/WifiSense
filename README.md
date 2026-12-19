# Multistatic Wi-Fi CSI Human Sensing (3x ESP32-S3 + 1x Android Hotspot)

A hardware-grounded, end-to-end Wi-Fi Channel State Information (CSI) human sensing system using **3x ESP32-S3 RX nodes**, **1x stationary Android Mobile Hotspot (TX)**, **COBS-framed USB-Serial binary streaming (50 Hz, TSF-synchronized)**, **YOLO11-Pose / AlphaPose** training supervision, and **camera-free real-time inference**.

---

## 1. System Architecture

```mermaid
flowchart LR
    AP["Stationary Android Hotspot (2.4 GHz)<br/>+ Termux UDP Responder (:5501)"] -. "50 Hz OFDM CSI" .-> N0["ESP32-S3 Node 0"]
    AP -. "50 Hz OFDM CSI" .-> N1["ESP32-S3 Node 1"]
    AP -. "50 Hz OFDM CSI" .-> N2["ESP32-S3 Node 2"]

    N0 & N1 & N2 -- "USB-Serial COBS<br/>921600 baud (CSI1)" --> COL["collector/ingest.py & record_episode.py<br/>TSF Clock Alignment -> HDF5"]
    CAM["Laptop Webcam<br/>(Training Only)"] --> VIS["vision_teacher/<br/>YOLO11-Pose / AlphaPose + Homography"]
    COL & VIS --> H5[("data/raw/*.h5")]

    H5 --> DSP["dsp/pipeline.py<br/>[Im, Re] -> L2 Norm -> 11 Hz Butterworth<br/>[3, 2, 100, 52]"]
    DSP --> MOD["models/multinode_student.py<br/>1D-TCN -> Cross-Node Attention -> LoRA"]
    MOD --> VAL["validate_model.py<br/>Audit + PDF Report"]
    MOD --> INF["inference/runtime.py<br/>Camera-Free Live Sensing (2.51 ms)"]
```

---

## 2. Repository Structure

| Directory / File | Purpose |
| :--- | :--- |
| `firmware/esp32_csi_node/` | ESP-IDF v5.5 multi-target firmware (`esp32s3/c6/c5/c3`) |
| `firmware/arduino_esp32_csi_node/` | Arduino IDE `.ino` sketch (`CSI1` binary + COBS + 50 Hz UDP probe) |
| `shared/protocol.py` | Binary `CSI1` codec (24-byte header + IQ + CRC16-CCITT), COBS, HDF5 writer |
| `collector/` | Multi-node USB-Serial ingestion (`ingest.py`), episode recorder (`record_episode.py`), TSF aligner |
| `vision_teacher/` | 4-point floor homography, YOLO11-Pose / AlphaPose wrappers, kinematic auto-labeler |
| `dsp/pipeline.py` | `[Im, Re]` parsing, 52-subcarrier LLTF selection, L2 gain norm, 11 Hz Butterworth low-pass |
| `models/` | `MultinodeStudentNet` (1D-TCN + Cross-Node Attention + Rank-8 LoRA) & `baseline_ml.py` (LightGBM) |
| `training/` & `calibration/` | ONNX export (`train_student.py`), confidence-margin abstention, and ~30s room LoRA calibration |
| `inference/` | Camera-free live inference (`runtime.py`) & OpenCV 2D skeleton viewer (`live_pose_2d.py`) |
| `mobile_companion/udp_responder.py` | Termux UDP echo responder ensuring 50 Hz OFDM CSI replies |
| `validation_audit/` & `validate_model.py` | Leakage, calibration (ECE/Brier), McNemar, noise/node-drop audit & PDF report |
| `tests/` | Synthetic 3-node simulator (`simulator.py`), protocol & C-struct parity tests |

---

## 3. Hardware & Room Setup

1. **Placement:** Place the **Android hotspot** at one corner/edge of a `4m x 4m` (`3x3` zone) area and the **3 ESP32-S3s** at the other 3 corners/edges at chest/waist height (~1.0–1.2 m) so human motion crosses multiple links.
2. **Credentials:** Copy `.env.example` to `.env` and set `HOTSPOT_0_SSID` and `HOTSPOT_0_PASSWORD`.
3. **Flashing:** Flash `firmware/arduino_esp32_csi_node/arduino_esp32_csi_node.ino` via Arduino IDE (`NODE_ID = 0, 1, 2`) or `firmware/esp32_csi_node/` via ESP-IDF v5.5.
4. **Termux Responder (on Android phone):**
   ```bash
   python -c "import socket; s=socket.socket(2,2); s.bind(('0.0.0.0',5501)); [s.sendto(d,a) for d,a in iter(lambda:s.recvfrom(1024),None)]"
   ```

---

## 4. Quickstart

### Step 1 — Environment & Tests
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests/test_phase1_protocol.py tests/test_phase2_c_struct_parity.py -v
```

### Step 2 — Verify Live 3-Node Stream (~50 pps)
```powershell
python collector/ingest.py --ports COM11 COM12 COM6 --duration 15
```

### Step 3 — Record Training Episodes
```powershell
python collector/record_episode.py --ports COM11 COM12 COM6 --room_id room_a --session_id s01_empty --activity empty --duration 45 --no_camera
python collector/record_episode.py --ports COM11 COM12 COM6 --room_id room_a --session_id s02_standing --activity standing --duration 60
```

### Step 4 — Validate Model & Generate PDF Report
```powershell
python validate_model.py
python reports/generate_pdf_report.py
```

---

## 5. Measured Audit Results (`MultinodeStudentNet`)

Evaluated on a strict **75/25 per-session temporal split** (`499` train / `172` held-out test windows, `0` train-test overlap):
- **Held-Out Test Accuracy:** `94.19%` (95% CI: `[90.70%, 97.67%]`)
- **Macro F1 / MCC:** `0.9398` / `0.9315`
- **Baselines:** Dummy `17.44%`, LightGBM `55.81%` (McNemar `p = 0.0`)
- **Single-Window Inference Latency:** `2.51 ms`
