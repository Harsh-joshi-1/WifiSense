"""Multi-node USB-Serial (COBS) and UDP binary CSI ingestion daemon."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import serial

from shared.protocol import CSIPacketV1, decode_csi_packet

from collector.tsf_aligner import NodeLinkHealth, TSFClockAligner


class SerialCSIIngestor(threading.Thread):
    """Reads COBS-framed ``CSI1`` packets from one ESP32 USB-Serial port."""

    def __init__(
        self,
        node_id: int,
        port: str,
        on_packet: Callable[[CSIPacketV1, int], None],
        baudrate: int = 921600,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__(name=f"csi-serial-{node_id}", daemon=True)
        self.node_id = node_id
        self.port = port
        self.baudrate = baudrate
        self.on_packet = on_packet
        self.stop_event = stop_event or threading.Event()
        self.health = NodeLinkHealth(node_id=node_id)
        self.aligner = TSFClockAligner()

    def run(self) -> None:
        buf = bytearray()
        ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = self.baudrate
        ser.timeout = 0.05
        ser.dtr = False
        ser.rts = False
        ser.open()
        with ser:
            while not self.stop_event.is_set():
                chunk = ser.read(512)
                if not chunk:
                    continue
                buf.extend(chunk)
                while b"\x00" in buf:
                    idx = buf.index(0)
                    raw_frame = bytes(buf[:idx])
                    del buf[: idx + 1]
                    if not raw_frame:
                        continue
                    try:
                        pkt = decode_csi_packet(raw_frame, cobs=True)
                    except ValueError as exc:
                        if self.health.packets_rx == 0:
                            print(f"\n[N{self.node_id} decode_err] {exc} (len={len(raw_frame)})")
                        continue
                    host_ns = time.time_ns()
                    aligned_ns = self.aligner.update(pkt.node_id, pkt.tsf_us, host_ns)
                    if self.health.last_seq >= 0 and pkt.seq > self.health.last_seq + 1:
                        self.health.packets_dropped += pkt.seq - self.health.last_seq - 1
                    self.health.last_seq = pkt.seq
                    self.health.packets_rx += 1
                    self.health.last_rssi_dbm = pkt.rssi
                    self.health.last_host_ns = aligned_ns
                    self.on_packet(pkt, aligned_ns)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Live 3-node USB-Serial CSI1 ingestion check.")
    parser.add_argument("--ports", nargs=3, required=True, help="3 COM ports, e.g. COM3 COM4 COM5")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--duration", type=float, default=30.0, help="Seconds to run (0 = until Ctrl+C)")
    args = parser.parse_args()

    stop_event = threading.Event()
    ingestors = [
        SerialCSIIngestor(
            node_id=i,
            port=args.ports[i],
            on_packet=lambda pkt, ts: None,
            baudrate=args.baudrate,
            stop_event=stop_event,
        )
        for i in range(3)
    ]
    for ing in ingestors:
        ing.start()

    print(f"[ingest] Listening on {args.ports} @ {args.baudrate} baud...")
    t0 = time.monotonic()
    try:
        while args.duration <= 0.0 or (time.monotonic() - t0) < args.duration:
            time.sleep(1.0)
            elapsed = max(time.monotonic() - t0, 1e-6)
            status = " | ".join(
                f"N{ing.node_id}: {ing.health.packets_rx / elapsed:.1f}pps "
                f"rssi={ing.health.last_rssi_dbm}dBm drop={ing.health.drop_pct:.1f}%"
                for ing in ingestors
            )
            print(f"\r{status}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        for ing in ingestors:
            ing.join(timeout=1.5)
        print("\n[ingest] Stopped.")


if __name__ == "__main__":
    main()
