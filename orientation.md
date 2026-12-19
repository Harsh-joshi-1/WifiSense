# Room Orientation Guide (`orientation.md`)

Physical placement for **1 stationary Android Mobile Hotspot** + **3 ESP32-S3 nodes** covering a **`4m x 4m` (`3x3` zone)** sensing area.

---

## Top-Down Layout (`4m x 4m`)

```text
   [ESP32 Node 1]                      [ESP32 Node 2]
   (0.0, 4.0, 1.2)                     (4.0, 4.0, 1.2)
          ▲                                   ▲
           \            3x3 Zone             /
            \         (4m x 4m)             /
             \      Sensing Grid           /
              \                           /
               \                         /
                ──── [Android Hotspot] ────► [ESP32 Node 0]
                     (0.0, 0.0, 1.2)         (4.0, 0.0, 1.2)
```

---

## Placement Rules

1. **Non-Collinear Links:** Place the **Android hotspot** at one corner/edge `(0.0, 0.0, 1.2)` and the **3 ESP32-S3 nodes** at the other 3 corners/edges so the 3 RF links (`Hotspot → Node 0/1/2`) fan across the `3x3` grid.
2. **Height (`z`):** Mount the phone and all 3 ESP32-S3s at **chest/waist height (~1.0–1.2 m)**.
3. **Training Camera:** Place your laptop webcam at the front edge facing the `4m x 4m` grid during training and room calibration only; **zero camera** is used during live inference.
4. **No GPIO Sync Wire Needed:** All 3 ESP32-S3s synchronize timestamps via the Android hotspot's IEEE 802.11 TSF.
