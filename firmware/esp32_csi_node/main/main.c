#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/ringbuf.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include "lwip/sockets.h"
#include "esp_csi_gain_ctrl.h"
#include "csi_packet.h"

static const char *TAG = "csi_node";

#define MAX_CSI_BYTES 512
#define RINGBUF_BYTES (16 * 1024)

typedef struct {
    int64_t  local_rx_us;
    int8_t   rssi;
    int8_t   noise_floor;
    uint8_t  channel;
    uint8_t  agc_gain;
    int8_t   fft_gain;
    uint8_t  flags;
    uint16_t csi_len;
    int8_t   iq[MAX_CSI_BYTES];
} csi_ring_item_t;

static RingbufHandle_t s_csi_rb = NULL;
static uint8_t s_ap_bssid[6] = {0};
static bool s_bssid_valid = false;
static uint32_t s_gw_ip_addr = 0;
static volatile uint32_t s_rx_valid_count = 0;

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
    size_t read_idx = 0, write_idx = 1, code_idx = 0;
    uint8_t code = 1;
    while (read_idx < len) {
        if (in[read_idx] == 0) {
            out[code_idx] = code;
            code = 1;
            code_idx = write_idx++;
            read_idx++;
        } else {
            out[write_idx++] = in[read_idx++];
            code++;
            if (code == 0xFF) {
                out[code_idx] = code;
                code = 1;
                code_idx = write_idx++;
            }
        }
    }
    out[code_idx] = code;
    out[write_idx++] = 0x00;
    return write_idx;
}

/* Non-blocking Wi-Fi CSI callback: zero printf, zero float math, zero sockets */
static void IRAM_ATTR wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info) {
    if (!info || !info->buf || info->len <= 0 || info->len > MAX_CSI_BYTES) {
        return;
    }
    if (s_bssid_valid && memcmp(info->mac, s_ap_bssid, 6) != 0) {
        return;
    }

#if CONFIG_SOC_WIFI_HE_SUPPORT
    if (info->rx_ctrl.rx_channel_estimate_info_vld == 0) {
        return;
    }
#endif

    csi_ring_item_t item;
    item.local_rx_us = esp_timer_get_time();
    item.rssi = (int8_t)info->rx_ctrl.rssi;
    item.noise_floor = (int8_t)info->rx_ctrl.noise_floor;
    item.channel = (uint8_t)info->rx_ctrl.channel;
    item.flags = 0;

    uint8_t agc = 0;
    int8_t fft = 0;
    esp_csi_gain_ctrl_get_rx_gain(&info->rx_ctrl, &agc, &fft);
    item.agc_gain = agc;
    item.fft_gain = fft;

    item.csi_len = (uint16_t)info->len;
    memcpy(item.iq, info->buf, info->len);

    if (info->first_word_invalid) {
        item.flags |= CSI_FLAG_FIRST_WORD_INVALID;
        if (item.csi_len >= 4) {
            memset(item.iq, 0, 4);
        }
    }

    s_rx_valid_count++;
    xRingbufferSendFromISR(s_csi_rb, &item, sizeof(csi_ring_item_t), NULL);
}

static void transport_task(void *arg) {
    uint16_t seq = 0;
    int64_t tsf_offset_us = 0;
    int64_t last_tsf_sync_us = 0;
    uint32_t last_yield_check_us = 0;
    uint32_t last_rx_cnt = 0;

    uint8_t pkt_buf[sizeof(csi_packet_hdr_t) + MAX_CSI_BYTES + 2];
    uint8_t cobs_buf[sizeof(pkt_buf) + 16];

    while (1) {
        int64_t now_us = esp_timer_get_time();
        if (now_us - last_tsf_sync_us >= 1000000LL) {
            int64_t tsf = esp_wifi_get_tsf_time(WIFI_IF_STA);
            if (tsf > 0) {
                tsf_offset_us = tsf - now_us;
            }
            last_tsf_sync_us = now_us;
        }
        if ((uint32_t)(now_us / 1000000LL) != last_yield_check_us) {
            last_yield_check_us = (uint32_t)(now_us / 1000000LL);
            uint32_t pps = s_rx_valid_count - last_rx_cnt;
            last_rx_cnt = s_rx_valid_count;
            if (s_bssid_valid && pps < 20) {
                ESP_LOGW(TAG, "Low OFDM CSI yield: %lu pps (check 802.11b / hotspot throttling)", (unsigned long)pps);
            }
        }

        size_t item_size = 0;
        csi_ring_item_t *item = (csi_ring_item_t *)xRingbufferReceive(s_csi_rb, &item_size, pdMS_TO_TICKS(20));
        if (!item) {
            continue;
        }

        csi_packet_hdr_t hdr = {
            .magic = CSI_MAGIC_V1,
            .version = CSI_PROTO_VERSION,
            .node_id = (uint8_t)CONFIG_CSI_NODE_ID,
            .seq = seq++,
            .tsf_us = (uint64_t)(item->local_rx_us + tsf_offset_us),
            .rssi = item->rssi,
            .noise_floor = item->noise_floor,
            .channel = item->channel,
            .agc_gain = item->agc_gain,
            .fft_gain = item->fft_gain,
            .flags = item->flags,
            .csi_len = item->csi_len,
        };
        memcpy(pkt_buf, &hdr, sizeof(hdr));
        memcpy(pkt_buf + sizeof(hdr), item->iq, item->csi_len);
        size_t body_len = sizeof(hdr) + item->csi_len;
        uint16_t crc = crc16_ccitt(pkt_buf, body_len);
        memcpy(pkt_buf + body_len, &crc, 2);
        vRingbufferReturnItem(s_csi_rb, item);

#if CONFIG_CSI_TRANSPORT_USB_SERIAL
        size_t out_len = cobs_encode(pkt_buf, body_len + 2, cobs_buf);
        uart_write_bytes(UART_NUM_0, (const char *)cobs_buf, out_len);
#endif
    }
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_bssid_valid = false;
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        s_gw_ip_addr = ev->ip_info.gw.addr;
        wifi_ap_record_t ap_info;
        if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
            memcpy(s_ap_bssid, ap_info.bssid, 6);
            s_bssid_valid = true;
        }
    }
}

void app_main(void) {
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    s_csi_rb = xRingbufferCreate(RINGBUF_BYTES, RINGBUF_TYPE_NOSPLIT);

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL));

#ifndef CSI_ENV_WIFI_SSID
#define CSI_ENV_WIFI_SSID CONFIG_CSI_WIFI_SSID
#endif
#ifndef CSI_ENV_WIFI_PASSWORD
#define CSI_ENV_WIFI_PASSWORD CONFIG_CSI_WIFI_PASSWORD
#endif

    wifi_config_t sta_cfg = {
        .sta = {
            .ssid = CSI_ENV_WIFI_SSID,
            .password = CSI_ENV_WIFI_PASSWORD,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_config_11b_rate(WIFI_IF_STA, true));

#if CONFIG_SOC_WIFI_HE_SUPPORT
    wifi_csi_acquire_config_t csi_cfg = {
        .enable = 1,
        .acquire_csi_legacy = 1,
        .acquire_csi_ht20 = 1,
#if CONFIG_SOC_WIFI_MAC_VERSION_NUM == 3
        .acquire_csi_force_lltf = 1,
        .lltf_bit_mode = 1,
#endif
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
#else
    wifi_csi_config_t csi_cfg = {
        .lltf_en = true,
        .htltf_en = false,
        .ltf_merge_en = true,
        .channel_filter_en = true,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
#endif
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    xTaskCreate(transport_task, "csi_tx", 4096, NULL, 5, NULL);
}
