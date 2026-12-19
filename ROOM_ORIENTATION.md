# Room Orientation & Synchronization Guide (`ROOM_ORIENTATION.md`)

## 1. Clock & Cloud Requirements

- **No Common RF Clock / PLL Required:** Each ESP32 and each of the 3 mobile hotspots operates on an independent crystal oscillator. All phase sanitization in [`01_data_labeling/dsp/calibration.py`](01_data_labeling/dsp/calibration.py) is **strictly intra-node** (never differencing raw phase across boards).
- **No Cloud Required:** Capture, AlphaPose labeling, RF DSP, training, and live 2D/3D inference all run **100% locally** on your PC.
- **Optional Timestamp Sync:** The **10 Hz GPIO sync pulse** (see [`01_data_labeling/firmware/esp32_csi_setup.md`](01_data_labeling/firmware/esp32_csi_setup.md)) only shares a common `GND` wire across the 3 ESP32s for sample-index alignment. Even without it, [`01_data_labeling/vision/verify_sync.py`](01_data_labeling/vision/verify_sync.py) aligns CSI to webcam frames via 3-jump/clap cross-correlation.

---

## 2. Complete Room Orientation & Coordinate Layout

Place the **3 TX–RX pairs** at **90°–120° azimuths** around the sensing zone so human motion crosses at least two links near-orthogonally (resolving Fresnel blind zones).

```text
                        +Y (North, e.g. +2.5 m)
                                 ▲
                                 │
                         [ESP32 Node 1]
                         (0.0, 2.5, 1.2)
                                 ▲
                                 │  Link 1
                                 │
   [ESP32 Node 2] ◄─────── (Sensing Zone) ───────► [ESP32 Node 0]
  (-2.0, 1.8, 1.2)         Subject (0,0)           (2.5, 0.0, 1.2)
         ▲                     │                         ▲
         │                     ▼                         │
     [Hotspot 2]          [USB Webcam]               [Hotspot 0]
                         Facing +Y toward
                           Sensing Zone
```

*(Place **Hotspot 1** on the opposite side of the sensing zone from **ESP32 Node 1**, e.g. near the webcam/south edge, so Link 1 passes straight through the subject.)*

---

## 3. Practical Placement Checklist

1. **Height (`z`):** Mount all 3 ESP32s and 3 mobile hotspots at **chest/waist height (~1.0–1.2 m)** (`z = 1.2`).
2. **Hotspot ↔ ESP32 Pairing:** Position each mobile hotspot **1.5–3.0 m** across the sensing zone from its paired ESP32 so the subject moves *between* each TX hotspot and its RX ESP32.
3. **Origin `(0, 0, 0)`:** Define the center of the floor in the sensing zone as `(0, 0, 0)`, measure each ESP32's `(x, y, z)` in meters, and enter them under `hardware.nodes[0..2].coords_xyz` in [`01_data_labeling/config_labeling.yaml`](01_data_labeling/config_labeling.yaml).
4. **Webcam Framing:** Place the USB webcam at the front edge facing `+Y` toward the sensing zone so the subject's full body (head to ankles) remains visible.
