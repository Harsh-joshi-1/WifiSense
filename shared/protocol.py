"""Single source of truth for binary CSI1 protocol, COBS framing, CRC16-CCITT, and HDF5 schema."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Binary CSI1 Packet Contract
# ---------------------------------------------------------------------------
CSI_MAGIC: int = 0x43534931  # "CSI1"
CSI_VERSION: int = 1
# <I B B H Q b b B B b B H  -> 4+1+1+2+8+1+1+1+1+1+1+2 = 24 bytes
HEADER_FORMAT: str = "<IBBHQbbBBbBH"
HEADER_SIZE: int = struct.calcsize(HEADER_FORMAT)  # 24
CRC_SIZE: int = 2

FLAG_FIRST_WORD_INVALID: int = 1 << 0
FLAG_GAIN_LOCKED: int = 1 << 1
FLAG_HE_LTF: int = 1 << 2
FLAG_HT_LTF: int = 1 << 3
FLAG_STBC: int = 1 << 4

# Subcarrier masks (64-pt FFT, DC at index 32)
LLTF_52_INDICES: np.ndarray = np.concatenate([np.arange(6, 32), np.arange(33, 59)])
HT20_56_INDICES: np.ndarray = np.concatenate([np.arange(4, 32), np.arange(33, 61)])

# Sensing Task Taxonomy
ACTIVITY_CLASSES: Tuple[str, ...] = (
    "empty",
    "standing",
    "sitting",
    "walking",
    "waving",
    "fallen",
)
ACTIVITY_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(ACTIVITY_CLASSES)}
ID_TO_ACTIVITY: Dict[int, str] = {i: name for i, name in enumerate(ACTIVITY_CLASSES)}

ROOM_GRID_SIZE: Tuple[int, int] = (3, 3)
ROOM_BOUNDS_M: Tuple[float, float] = (4.0, 4.0)


@dataclass(frozen=True)
class CSIPacketV1:
    """Decoded binary CSI1 frame."""

    node_id: int
    seq: int
    tsf_us: int
    rssi: int
    noise_floor: int
    channel: int
    agc_gain: int
    fft_gain: int
    flags: int
    csi_iq: np.ndarray  # int8 [csi_len]


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """Compute CRC16-CCITT (poly 0x1021, init 0xFFFF)."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def cobs_encode(data: bytes) -> bytes:
    """Consistent Overhead Byte Stuffing (COBS) encoding (without trailing 0x00 delimiter)."""
    out = bytearray()
    code_idx = 0
    out.append(0)
    code = 1
    for b in data:
        if b == 0:
            out[code_idx] = code
            code_idx = len(out)
            out.append(0)
            code = 1
        else:
            out.append(b)
            code += 1
            if code == 0xFF:
                out[code_idx] = code
                code_idx = len(out)
                out.append(0)
                code = 1
    out[code_idx] = code
    return bytes(out)


def cobs_decode(data: bytes) -> bytes:
    """Decode a COBS-encoded payload (without 0x00 delimiter)."""
    if not data:
        raise ValueError("Empty COBS frame.")
    out = bytearray()
    idx = 0
    n = len(data)
    while idx < n:
        code = data[idx]
        if code == 0:
            raise ValueError("Unexpected 0x00 byte inside COBS frame.")
        idx += 1
        end = idx + code - 1
        if end > n:
            raise ValueError("Truncated COBS frame.")
        out.extend(data[idx:end])
        idx = end
        if code < 0xFF and idx < n:
            out.append(0)
    return bytes(out)


def encode_csi_packet(pkt: CSIPacketV1, cobs: bool = False) -> bytes:
    """Pack a ``CSIPacketV1`` into little-endian binary bytes (optionally COBS-framed + 0x00)."""
    iq_bytes = np.asarray(pkt.csi_iq, dtype=np.int8).tobytes()
    header = struct.pack(
        HEADER_FORMAT,
        CSI_MAGIC,
        CSI_VERSION,
        int(pkt.node_id),
        int(pkt.seq) & 0xFFFF,
        int(pkt.tsf_us),
        int(pkt.rssi),
        int(pkt.noise_floor),
        int(pkt.channel),
        int(pkt.agc_gain),
        int(pkt.fft_gain),
        int(pkt.flags),
        len(iq_bytes),
    )
    body = header + iq_bytes
    crc = crc16_ccitt(body)
    frame = body + struct.pack("<H", crc)
    if cobs:
        return cobs_encode(frame) + b"\x00"
    return frame


def decode_csi_packet(raw: bytes, cobs: bool = False) -> CSIPacketV1:
    """Decode and CRC-verify a binary CSI1 packet."""
    frame = cobs_decode(raw.rstrip(b"\x00")) if cobs else raw
    if len(frame) < HEADER_SIZE + CRC_SIZE:
        raise ValueError(f"Frame too short ({len(frame)} bytes).")

    magic, ver, node_id, seq, tsf_us, rssi, nf, ch, agc, fft_g, flags, csi_len = struct.unpack(
        HEADER_FORMAT, frame[:HEADER_SIZE]
    )
    if magic != CSI_MAGIC:
        raise ValueError(f"Invalid magic 0x{magic:08X}.")
    if ver != CSI_VERSION:
        raise ValueError(f"Unsupported version {ver}.")
    expected_len = HEADER_SIZE + csi_len + CRC_SIZE
    if len(frame) != expected_len:
        raise ValueError(f"Length mismatch: got {len(frame)}, expected {expected_len}.")

    payload = frame[:-CRC_SIZE]
    (rx_crc,) = struct.unpack("<H", frame[-CRC_SIZE:])
    calc_crc = crc16_ccitt(payload)
    if rx_crc != calc_crc:
        raise ValueError(f"CRC mismatch: rx=0x{rx_crc:04X}, calc=0x{calc_crc:04X}.")

    iq = np.frombuffer(frame[HEADER_SIZE : HEADER_SIZE + csi_len], dtype=np.int8).copy()
    return CSIPacketV1(
        node_id=node_id,
        seq=seq,
        tsf_us=tsf_us,
        rssi=rssi,
        noise_floor=nf,
        channel=ch,
        agc_gain=agc,
        fft_gain=fft_g,
        flags=flags,
        csi_iq=iq,
    )


def write_hdf5_episode(
    out_path: str | Path,
    metadata: Dict[str, Any],
    streams: Dict[int, Dict[str, np.ndarray]],
    annotations: Dict[str, np.ndarray],
    calibration: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Write a complete recording session to HDF5 following the v1 episode schema."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        for k, v in metadata.items():
            hf.attrs[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
        if "created_utc" not in hf.attrs:
            hf.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()

        for nid, node_data in streams.items():
            grp = hf.create_group(f"streams/node_{nid}")
            for dkey, arr in node_data.items():
                grp.create_dataset(dkey, data=arr, compression="gzip")

        ann_grp = hf.create_group("annotations")
        for akey, arr in annotations.items():
            ann_grp.create_dataset(akey, data=arr, compression="gzip")

        if calibration:
            cal_grp = hf.create_group("calibration")
            for ckey, arr in calibration.items():
                cal_grp.create_dataset(ckey, data=arr, compression="gzip")
    return path
