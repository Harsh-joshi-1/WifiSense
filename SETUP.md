# System Setup Guide (`SETUP.md`)

Complete hardware, firmware, and Python environment setup for the **3-Mobile-Hotspot + 3-ESP32 Wi-Fi CSI Human Pose & Activity Sensing** system.

---

## 1. Python Environment Setup (Windows / Linux)

1. Install **Python 3.10+** and create a virtual environment at the repository root:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies for Part 1 and Part 2
pip install -r 01_data_labeling/requirements.txt
pip install -r 02_ml_dl_models/requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r 01_data_labeling/requirements.txt
pip install -r 02_ml_dl_models/requirements.txt
```

2. Verify installation on synthetic data before connecting hardware:

```bash
pytest 01_data_labeling/tests/test_labeling_pipeline.py -v
pytest 02_ml_dl_models/tests/test_model_pipeline.py -v
```

---

## 2. Hardware & 3-Mobile-Hotspot Setup

### Bill of Materials
- **3x Mobile Hotspots** (2.4 GHz, 20 MHz bandwidth) acting as TX sources
- **3x ESP32 / ESP32-S3** boards connected via USB-UART to the host PC
- **1x USB Webcam** (30–60 FPS) for AlphaPose ground truth
- *(Optional)* **1x HLK-LD2410 24 GHz mmWave Radar**

### Physical Placement
Place the 3 ESP32 nodes at non-collinear azimuths around the room (ideally $90^\circ\text{–}120^\circ$ apart) and pair each ESP32 with its corresponding mobile hotspot:
1. Enable **2.4 GHz** on all 3 mobile hotspots (set distinct non-overlapping channels such as **1, 6, 11** if possible to minimize co-channel interference).
2. Note each hotspot's **BSSID / MAC address** and enter them into `01_data_labeling/config_labeling.yaml` under `hardware.nodes[0..2].router_mac`.
3. Measure each ESP32 node's `(x, y, z)` coordinates in meters relative to your room origin and update `hardware.nodes[0..2].coords_xyz`.

---

## 3. ESP32 Firmware (`esp-csi`)

Follow [`01_data_labeling/firmware/esp32_csi_setup.md`](01_data_labeling/firmware/esp32_csi_setup.md) to flash all 3 boards:
- Enable `CONFIG_ESP_WIFI_CSI_ENABLED=y`
- Disable AMPDU (`CONFIG_ESP_WIFI_AMPDU_RX_ENABLED=n`)
- Set UART baudrate to **`921600`**
- Filter incoming frames by each node's paired hotspot `router_mac`
- Wire the shared **10 Hz GPIO sync pulse** across GPIO 5 + common `GND`

---

## 4. AlphaPose & Optional 3D Lifter Setup

1. Clone AlphaPose into `third_party/AlphaPose` (or update `vision.alphapose_repo_dir` in `01_data_labeling/config_labeling.yaml`).
2. *(Optional 3D Lifting)*: To enable 3D H36M-17 ground truth, set `vision.lift_3d.enabled: true` in `01_data_labeling/config_labeling.yaml` and choose:
   - `backend: "motionbert"` (provide `motionbert_checkpoint`)
   - `backend: "external"` (provide WHAM/HMR2 `.npz` exports)
   - `backend: "mock"` (for synthetic testing without GPU checkpoints)
