# Hardware Setup & Bring-Up Runbook

## 1. Mobile Hotspot Setup (Android / iOS)
- Enable **2.4 GHz** band (avoid 5 GHz-only mode).
- Disable **AP/Client Isolation** if using UDP mode; for `usb_serial` training mode, client isolation does not affect capture.
- Keep the phone plugged into power so Android/iOS does not throttle or sleep the hotspot.

## 2. Flashing ESP32-S3 / C6 / C5 / C3
- **ESP-IDF:** Pin `v5.4` or `v5.5` (avoid `v6.1` until `esp_csi_gain_ctrl` ships v6.1 archives).
- **Bootloader Flash Offsets:**
  - `esp32s3` / `esp32c6` / `esp32c3`: `0x0`
  - `esp32c5`: `0x2000`
- Configure `CONFIG_CSI_NODE_ID` (`0`, `1`, `2`), `CONFIG_CSI_WIFI_SSID`, and `CONFIG_CSI_WIFI_PASSWORD` via `idf.py menuconfig`, then run `idf.py -p COMx flash`.

## 3. Troubleshooting Low CSI Yield (< 20 pps)
- Verify `esp_wifi_set_ps(WIFI_PS_NONE)` is active.
- Run `mobile_companion/udp_responder.py` on the hotspot/host to guarantee OFDM downlink replies instead of 802.11b.
