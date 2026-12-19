"""Phase 1 unit tests: binary CSI1 codec, COBS, CRC16, HDF5 episode, and simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.protocol import (  # noqa: E402
    CSIPacketV1,
    decode_csi_packet,
    encode_csi_packet,
    write_hdf5_episode,
)
from tests.simulator import simulate_3node_episode  # noqa: E402


def test_binary_csi_packet_and_cobs_roundtrip() -> None:
    iq = np.random.default_rng(1).integers(-120, 120, size=128, dtype=np.int8)
    pkt = CSIPacketV1(
        node_id=1,
        seq=42,
        tsf_us=123456789,
        rssi=-51,
        noise_floor=-92,
        channel=6,
        agc_gain=24,
        fft_gain=-3,
        flags=1,
        csi_iq=iq,
    )
    raw = encode_csi_packet(pkt, cobs=False)
    assert len(raw) == 24 + 128 + 2
    dec = decode_csi_packet(raw, cobs=False)
    assert dec.node_id == 1 and dec.seq == 42 and dec.tsf_us == 123456789
    assert np.array_equal(dec.csi_iq, iq)

    cobs_raw = encode_csi_packet(pkt, cobs=True)
    assert cobs_raw.endswith(b"\x00")
    dec_cobs = decode_csi_packet(cobs_raw, cobs=True)
    assert np.array_equal(dec_cobs.csi_iq, iq)

    # Corrupt 1 byte -> CRC failure
    corrupted = bytearray(raw)
    corrupted[10] ^= 0xFF
    with pytest.raises(ValueError, match="CRC mismatch"):
        decode_csi_packet(bytes(corrupted), cobs=False)


def test_simulator_and_hdf5_episode(tmp_path: Path) -> None:
    streams, annotations = simulate_3node_episode(duration_s=2.0, rate_hz=50.0, activity="walking")
    assert all(len(streams[nid]) > 80 for nid in (0, 1, 2))

    h5_streams = {}
    for nid, pkts in streams.items():
        h5_streams[nid] = {
            "iq": np.stack([p.csi_iq for p in pkts], axis=0),
            "tsf_us": np.asarray([p.tsf_us for p in pkts], dtype=np.uint64),
        }

    out_h5 = tmp_path / "room_a_sess_01.h5"
    write_hdf5_episode(
        out_path=out_h5,
        metadata={"schema_version": 1, "room_id": "room_a", "esp32_variant": "esp32s3"},
        streams=h5_streams,
        annotations=annotations,
    )
    with h5py.File(out_h5, "r") as hf:
        assert hf.attrs["room_id"] == "room_a"
        assert "streams/node_0/iq" in hf
        assert "annotations/activity_id" in hf
