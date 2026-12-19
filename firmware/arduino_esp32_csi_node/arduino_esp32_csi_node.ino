// Arduino IDE Sketch for ESP32-S3 CSI Node (CSI1 Binary + COBS @ 921600 baud)
// Board: ESP32S3 Dev Module (esp32 by Espressif Systems v3.x)
// Set NODE_ID (0, 1, or 2) and your Android Hotspot SSID/PASSWORD below, then click Upload.

#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_wifi.h"
#include "esp_timer.h"

#define NODE_ID       2
#define WIFI_SSID     "motog64"
#define WIFI_PASSWORD "22334455"

#define CSI_MAGIC_V1  0x43534931UL
#define MAX_CSI_BYTES 512

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint8_t  version;
  uint8_t  node_id;
  uint16_t seq;
  uint64_t tsf_us;
  int8_t   rssi;
  int8_t   noise_floor;
  uint8_t  channel;
  uint8_t  agc_gain;
  int8_t   fft_gain;
  uint8_t  flags;
  uint16_t csi_len;
} csi_packet_hdr_t;

static volatile bool s_has_pkt = false;
static csi_packet_hdr_t s_hdr;
static int8_t s_iq[MAX_CSI_BYTES];
static uint8_t s_ap_bssid[6] = {0};
static bool s_bssid_valid = false;
static uint16_t s_seq = 0;
static WiFiUDP s_udp;
static unsigned long s_last_probe_ms = 0;

static uint16_t crc16_ccitt(const uint8_t *data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; b++) {
      crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) : (crc << 1);
    }
  }
  return crc;
}

static size_t cobs_encode(const uint8_t *in, size_t len, uint8_t *out) {
  size_t r = 0, w = 1, c_idx = 0;
  uint8_t code = 1;
  while (r < len) {
    if (in[r] == 0) {
      out[c_idx] = code; code = 1; c_idx = w++; r++;
    } else {
      out[w++] = in[r++]; code++;
      if (code == 0xFF) { out[c_idx] = code; code = 1; c_idx = w++; }
    }
  }
  out[c_idx] = code;
  out[w++] = 0x00;
  return w;
}

static void IRAM_ATTR wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf || info->len <= 0 || info->len > MAX_CSI_BYTES || s_has_pkt) return;
  if (s_bssid_valid && memcmp(info->mac, s_ap_bssid, 6) != 0) return;

  s_hdr.magic = CSI_MAGIC_V1;
  s_hdr.version = 1;
  s_hdr.node_id = NODE_ID;
  s_hdr.seq = s_seq++;
  s_hdr.tsf_us = (uint64_t)esp_timer_get_time();
  s_hdr.rssi = (int8_t)info->rx_ctrl.rssi;
  s_hdr.noise_floor = (int8_t)info->rx_ctrl.noise_floor;
  s_hdr.channel = (uint8_t)info->rx_ctrl.channel;
  s_hdr.agc_gain = 0;
  s_hdr.fft_gain = 0;
  s_hdr.flags = info->first_word_invalid ? 1 : 0;
  s_hdr.csi_len = (uint16_t)info->len;
  memcpy(s_iq, info->buf, info->len);
  if (info->first_word_invalid && s_hdr.csi_len >= 4) memset(s_iq, 0, 4);
  s_has_pkt = true;
}

void setup() {
  Serial.begin(921600);
  WiFi.mode(WIFI_STA);
  esp_wifi_set_ps(WIFI_PS_NONE);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) delay(250);

  wifi_ap_record_t ap;
  if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
    memcpy(s_ap_bssid, ap.bssid, 6);
    s_bssid_valid = true;
  }

  wifi_csi_config_t cfg = {
    .lltf_en = true, .htltf_en = false, .stbc_htltf2_en = false,
    .ltf_merge_en = true, .channel_filter_en = true, .manu_scale = false,
    .shift = false, .dump_ack_en = false
  };
  esp_wifi_set_csi_config(&cfg);
  esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL);
  esp_wifi_set_csi(true);
}

void loop() {
  unsigned long now_ms = millis();
  if (now_ms - s_last_probe_ms >= 20) {  // 50 Hz excitation to hotspot gateway
    s_last_probe_ms = now_ms;
    s_udp.beginPacket(WiFi.gatewayIP(), 5501);
    s_udp.write((const uint8_t *)"CSI", 3);
    s_udp.endPacket();
  }
  if (!s_has_pkt) return;
  uint8_t pkt[sizeof(csi_packet_hdr_t) + MAX_CSI_BYTES + 2];
  uint8_t cobs[sizeof(pkt) + 16];
  size_t body = sizeof(csi_packet_hdr_t) + s_hdr.csi_len;
  memcpy(pkt, &s_hdr, sizeof(csi_packet_hdr_t));
  memcpy(pkt + sizeof(csi_packet_hdr_t), s_iq, s_hdr.csi_len);
  s_has_pkt = false;

  uint16_t crc = crc16_ccitt(pkt, body);
  memcpy(pkt + body, &crc, 2);
  size_t out_len = cobs_encode(pkt, body + 2, cobs);
  Serial.write(cobs, out_len);
}
