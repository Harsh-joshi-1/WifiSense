"""TSF-to-host wall-clock aligner and per-node link-health telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class NodeLinkHealth:
    node_id: int
    packets_rx: int = 0
    packets_dropped: int = 0
    last_seq: int = -1
    last_rssi_dbm: int = -100
    last_host_ns: int = 0

    @property
    def drop_pct(self) -> float:
        total = self.packets_rx + self.packets_dropped
        return (100.0 * self.packets_dropped / total) if total > 0 else 0.0


class TSFClockAligner:
    """Maps each node's AP-synchronized ``tsf_us`` to host ``time.time_ns()``."""

    def __init__(self) -> None:
        self._min_offset_ns: Dict[int, int] = {}

    def update(self, node_id: int, tsf_us: int, host_rx_ns: int) -> int:
        tsf_ns = int(tsf_us) * 1000
        sample_offset = int(host_rx_ns) - tsf_ns
        if node_id not in self._min_offset_ns or sample_offset < self._min_offset_ns[node_id]:
            self._min_offset_ns[node_id] = sample_offset
        return tsf_ns + self._min_offset_ns[node_id]
