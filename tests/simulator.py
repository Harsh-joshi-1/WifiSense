"""Synthetic 3-node multipath CSI + mock camera simulator for hardware-free testing."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from shared.protocol import (
    ACTIVITY_TO_ID,
    CSIPacketV1,
    FLAG_FIRST_WORD_INVALID,
    ROOM_BOUNDS_M,
    ROOM_GRID_SIZE,
)


def xy_to_zone_id(x_m: float, y_m: float) -> int:
    """Map 2D floor coordinates ``(x, y)`` in ``[0, 4] x [0, 4]`` to ``0..8``."""
    gx, gy = ROOM_GRID_SIZE
    bx, by = ROOM_BOUNDS_M
    ix = int(np.clip(np.floor((x_m / bx) * gx), 0, gx - 1))
    iy = int(np.clip(np.floor((y_m / by) * gy), 0, gy - 1))
    return iy * gx + ix


def simulate_3node_episode(
    duration_s: float = 6.0,
    rate_hz: float = 50.0,
    activity: str = "walking",
    drop_rate: float = 0.02,
    seed: int = 42,
) -> Tuple[Dict[int, list[CSIPacketV1]], Dict[str, np.ndarray]]:
    """Generate synchronized 3-node ``CSIPacketV1`` streams and camera annotations."""
    rng = np.random.default_rng(seed)
    n_csi = int(round(duration_s * rate_hz))
    t_s = np.arange(n_csi, dtype=np.float64) / rate_hz
    t0_tsf_us = 1_000_000_000
    t0_host_ns = 1_797_532_800_000_000_000

    # Simulate subject trajectory
    if activity == "empty":
        xy = np.full((n_csi, 2), np.nan, dtype=np.float32)
        person_count = np.zeros(n_csi, dtype=np.uint8)
        zone_id = np.full(n_csi, -1, dtype=np.int16)
    else:
        x = 2.0 + 1.2 * np.sin(2.0 * np.pi * 0.25 * t_s)
        y = 2.0 + 1.0 * np.cos(2.0 * np.pi * 0.25 * t_s)
        xy = np.stack([x, y], axis=-1).astype(np.float32)
        person_count = np.ones(n_csi, dtype=np.uint8)
        zone_id = np.asarray([xy_to_zone_id(float(px), float(py)) for px, py in xy], dtype=np.int16)

    act_val = ACTIVITY_TO_ID[activity]
    act_arr = np.full(n_csi, act_val, dtype=np.int16)
    frame_ts_ns = t0_host_ns + np.round(t_s * 1e9).astype(np.int64)
    pose_kp = rng.normal(0.5, 0.1, size=(n_csi, 17, 3)).astype(np.float32)
    if activity == "empty":
        pose_kp[:] = np.nan

    annotations = {
        "frame_ts_ns": frame_ts_ns,
        "person_count": person_count,
        "activity_id": act_arr,
        "zone_id": zone_id,
        "position_xy_m": xy,
        "pose_keypoints": pose_kp,
    }

    streams: Dict[int, list[CSIPacketV1]] = {0: [], 1: [], 2: []}
    k_sub = np.arange(64, dtype=np.float64) - 32.0
    for nid in range(3):
        for i in range(n_csi):
            if rng.random() < drop_rate:
                continue
            jitter_us = int(rng.integers(-400, 400))
            tsf_us = t0_tsf_us + int(round(t_s[i] * 1e6)) + jitter_us
            mod = 0.0 if activity == "empty" else 12.0 * np.sin(2.0 * np.pi * 1.5 * t_s[i] + nid)
            iq_complex = (30.0 + mod) * np.exp(1j * (0.05 * k_sub + rng.uniform(-0.2, 0.2)))
            iq_int8 = np.empty(128, dtype=np.int8)
            iq_int8[0::2] = np.clip(np.round(iq_complex.imag), -127, 127).astype(np.int8)
            iq_int8[1::2] = np.clip(np.round(iq_complex.real), -127, 127).astype(np.int8)
            flags = FLAG_FIRST_WORD_INVALID if i == 5 else 0
            if flags & FLAG_FIRST_WORD_INVALID:
                iq_int8[:4] = 0
            streams[nid].append(
                CSIPacketV1(
                    node_id=nid,
                    seq=i,
                    tsf_us=tsf_us,
                    rssi=-48 - nid * 3,
                    noise_floor=-92,
                    channel=6,
                    agc_gain=28,
                    fft_gain=-4,
                    flags=flags,
                    csi_iq=iq_int8,
                )
            )
    return streams, annotations
