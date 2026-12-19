# Multistatic Wi-Fi CSI Human Sensing (3x ESP32-S3 + 1x Android Hotspot)

End-to-end Wi-Fi Channel State Information (CSI) human sensing system using **3x ESP32-S3 RX nodes**, **1x stationary Android Mobile Hotspot (TX)**, **USB-Serial COBS binary streaming (50 Hz, TSF-synchronized)**, **YOLO11-Pose / AlphaPose** training supervision, and **camera-free real-time inference**.

---

## Repository Structure

- `firmware/esp32_csi_node/` — ESP-IDF v5.5 multi-target firmware (`esp32s3/c6/c5/c3`)
- `firmware/arduino_esp32_csi_node/` — Arduino IDE `.ino` sketch (`CSI1` binary + COBS + 50 Hz UDP probe)
- `shared/protocol.py` — Binary `CSI1` codec, COBS framing, CRC16-CCITT, and HDF5 episode schema
- `collector/` — Multi-node USB-Serial ingestion (`ingest.py`, `record_episode.py`, `tsf_aligner.py`)
- `vision_teacher/` — 4-point floor homography, YOLO11-Pose / AlphaPose wrappers, kinematic auto-labeler
- `dsp/` — `[Im, Re]` parsing, L2 gain normalization, 11 Hz Butterworth low-pass (`pipeline.py`)
- `models/` — `MultinodeStudentNet` (1D-TCN + Cross-Node Attention + Rank-8 LoRA) & `baseline_ml.py`
- `training/` & `calibration/` — Training, ONNX export (`train_student.py`), and ~30s room LoRA calibration
- `inference/` — Camera-free live inference (`runtime.py`) & 2D skeleton viewer (`live_pose_2d.py`)
- `mobile_companion/` — Termux UDP OFDM responder (`udp_responder.py`)
- `validation_audit/` & `validate_model.py` — Automated model validation, leakage/calibration audit & PDF report

---

## Quickstart

```powershell
# 1. Environment Setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Verify Protocol & Struct Parity
python -m pytest tests/test_phase1_protocol.py tests/test_phase2_c_struct_parity.py -v

# 3. Record Sessions (with Termux UDP responder on Android hotspot)
python collector/record_episode.py --ports COM11 COM12 COM6 --room_id room_a --session_id s01_empty --activity empty --duration 45 --no_camera

# 4. Run Model Validation & Generate PDF Report
python validate_model.py
python reports/generate_pdf_report.py
```
