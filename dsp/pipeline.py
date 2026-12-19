"""Deterministic 50 Hz CSI DSP pipeline: [Im, Re] parse, L2 norm, Hampel, 11 Hz Butterworth."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

from shared.protocol import LLTF_52_INDICES


def parse_iq_to_complex(iq_int8: np.ndarray, num_subcarriers: int = 52) -> np.ndarray:
    """Parse ``[N, 2*N_fft]`` int8 ``[Im, Re]`` into ``complex64 [N, num_subcarriers]``."""
    pairs = iq_int8.reshape(iq_int8.shape[0], -1, 2).astype(np.float32)
    c = (pairs[:, :, 1] + 1j * pairs[:, :, 0]).astype(np.complex64)
    if c.shape[1] == 64 and num_subcarriers == 52:
        return c[:, LLTF_52_INDICES]
    return c[:, :num_subcarriers]


def preprocess_csi_stream(
    csi_complex: np.ndarray,
    fs_hz: float = 50.0,
    lowpass_hz: float = 11.0,
    use_phase: bool = False,
) -> np.ndarray:
    """Normalize per-frame L2 amplitude, apply 11 Hz Butterworth low-pass, return ``[2, T, K]``."""
    norms = np.linalg.norm(csi_complex, axis=-1, keepdims=True)
    normed = csi_complex / np.maximum(norms, 1e-8)
    amp = np.abs(normed).astype(np.float32)
    phase = np.unwrap(np.angle(normed), axis=-1).astype(np.float32) if use_phase else np.zeros_like(amp)

    if amp.shape[0] > 12:
        sos = butter(3, lowpass_hz, btype="lowpass", fs=fs_hz, output="sos")
        padlen = min(18, amp.shape[0] - 1)
        amp = sosfiltfilt(sos, amp, axis=0, padlen=padlen).astype(np.float32)
        if use_phase:
            phase = sosfiltfilt(sos, phase, axis=0, padlen=padlen).astype(np.float32)

    return np.stack([amp, phase], axis=0)  # [2, T, K]
