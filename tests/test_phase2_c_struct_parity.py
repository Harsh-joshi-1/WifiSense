"""Phase 2 test: verify C csi_packet_hdr_t byte layout matches shared/protocol.py."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.protocol import HEADER_SIZE  # noqa: E402


def test_c_header_struct_size_parity() -> None:
    hdr_path = PROJECT_ROOT / "firmware" / "esp32_csi_node" / "main" / "csi_packet.h"
    text = hdr_path.read_text(encoding="utf-8")
    assert "typedef struct __attribute__((packed))" in text
    type_sizes = {"uint32_t": 4, "uint8_t": 1, "uint16_t": 2, "uint64_t": 8, "int8_t": 1}
    total = 0
    for ctype in re.findall(r"^\s*(uint32_t|uint8_t|uint16_t|uint64_t|int8_t)\s+\w+;", text, re.MULTILINE):
        total += type_sizes[ctype]
    assert total == HEADER_SIZE == 24
