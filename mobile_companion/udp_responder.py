"""Minimal UDP OFDM echo responder for Android Termux / host excitation."""

from __future__ import annotations

import argparse
import socket


def main() -> None:
    parser = argparse.ArgumentParser(description="UDP OFDM echo responder.")
    parser.add_argument("--port", type=int, default=5501)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    print(f"[udp_responder] Listening on 0.0.0.0:{args.port}")
    while True:
        data, addr = sock.recvfrom(1024)
        sock.sendto(data, addr)


if __name__ == "__main__":
    main()
