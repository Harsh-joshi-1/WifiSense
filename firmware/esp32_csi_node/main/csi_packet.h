#pragma once
#include <stdint.h>

#define CSI_MAGIC_V1 0x43534931UL
#define CSI_PROTO_VERSION 1

#define CSI_FLAG_FIRST_WORD_INVALID (1U << 0)
#define CSI_FLAG_GAIN_LOCKED        (1U << 1)
#define CSI_FLAG_HE_LTF             (1U << 2)
#define CSI_FLAG_HT_LTF             (1U << 3)
#define CSI_FLAG_STBC               (1U << 4)

typedef struct __attribute__((packed)) {
    uint32_t magic;       /* 0..3:   0x43534931 ("CSI1") */
    uint8_t  version;     /* 4:      1 */
    uint8_t  node_id;     /* 5:      0, 1, or 2 */
    uint16_t seq;         /* 6..7:   monotonic frame counter */
    uint64_t tsf_us;      /* 8..15:  AP-synchronized TSF timestamp (us) */
    int8_t   rssi;        /* 16:     dBm */
    int8_t   noise_floor; /* 17:     dBm */
    uint8_t  channel;     /* 18:     primary Wi-Fi channel */
    uint8_t  agc_gain;    /* 19:     hardware AGC gain */
    int8_t   fft_gain;    /* 20:     signed FFT gain */
    uint8_t  flags;       /* 21:     status bitmask */
    uint16_t csi_len;     /* 22..23: payload byte count */
} csi_packet_hdr_t;
