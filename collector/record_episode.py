"""Record a synchronized 3-node CSI1 + optional webcam episode into data/raw/{room}_{session}.h5."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
import numpy as np

from collector.ingest import SerialCSIIngestor
from shared.protocol import ACTIVITY_TO_ID, CSIPacketV1, write_hdf5_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 3-node CSI + webcam HDF5 episode.")
    parser.add_argument("--ports", nargs=3, required=True, help="3 COM ports, e.g. COM11 COM12 COM6")
    parser.add_argument("--room_id", type=str, default="room_a")
    parser.add_argument("--session_id", type=str, required=True)
    parser.add_argument("--activity", type=str, required=True, choices=list(ACTIVITY_TO_ID.keys()))
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--out_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--no_camera", action="store_true")
    args = parser.parse_args()

    buffers: Dict[int, List[tuple[CSIPacketV1, int]]] = {0: [], 1: [], 2: []}
    locks = {0: threading.Lock(), 1: threading.Lock(), 2: threading.Lock()}
    stop_event = threading.Event()

    def _make_cb(nid: int):
        def _cb(pkt: CSIPacketV1, aligned_ns: int) -> None:
            with locks[nid]:
                buffers[nid].append((pkt, aligned_ns))
        return _cb

    ingestors = [
        SerialCSIIngestor(node_id=i, port=args.ports[i], on_packet=_make_cb(i), stop_event=stop_event)
        for i in range(3)
    ]
    for ing in ingestors:
        ing.start()

    cap = None if args.no_camera else cv2.VideoCapture(0)
    writer = None
    if cap is not None and cap.isOpened():
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        args.out_dir.mkdir(parents=True, exist_ok=True)
        vid_path = args.out_dir / f"{args.room_id}_{args.session_id}_video.mp4"
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))

    frame_ts_ns: List[int] = []
    t0 = time.monotonic()
    print(f"[record_episode] Recording '{args.activity}' for {args.duration:.0f}s...")

    try:
        while (time.monotonic() - t0) < args.duration:
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    frame_ts_ns.append(time.time_ns())
                    if writer is not None:
                        writer.write(frame)
            else:
                frame_ts_ns.append(time.time_ns())
                time.sleep(0.033)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        for ing in ingestors:
            ing.join(timeout=1.5)
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()

    streams = {}
    for nid in range(3):
        with locks[nid]:
            items = buffers[nid]
        streams[nid] = {
            "iq": np.stack([p.csi_iq for p, _ in items], axis=0) if items else np.zeros((0, 128), dtype=np.int8),
            "tsf_us": np.asarray([p.tsf_us for p, _ in items], dtype=np.uint64),
            "host_ts_ns": np.asarray([ts for _, ts in items], dtype=np.int64),
        }

    n_f = len(frame_ts_ns)
    annotations = {
        "frame_ts_ns": np.asarray(frame_ts_ns, dtype=np.int64),
        "activity_id": np.full(n_f, ACTIVITY_TO_ID[args.activity], dtype=np.int16),
    }
    out_path = args.out_dir / f"{args.room_id}_{args.session_id}.h5"
    write_hdf5_episode(
        out_path=out_path,
        metadata={"schema_version": 1, "room_id": args.room_id, "session_id": args.session_id, "activity": args.activity},
        streams=streams,
        annotations=annotations,
    )
    print(f"[record_episode] Saved {out_path} (N0={len(streams[0]['iq'])}, N1={len(streams[1]['iq'])}, N2={len(streams[2]['iq'])})")


if __name__ == "__main__":
    main()
