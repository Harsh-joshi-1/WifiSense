"""Interpretable multi-node statistical + FFT spectral feature extractor + LightGBM baseline."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier


def extract_multinode_features(csi_windows: np.ndarray, fs_hz: float = 50.0) -> np.ndarray:
    """Extract ``[N, D]`` features from ``csi_windows [N, 3, 2, T, K]``."""
    feats = []
    freqs = np.fft.rfftfreq(csi_windows.shape[3], d=1.0 / fs_hz)
    for i in range(csi_windows.shape[0]):
        row = []
        for nid in range(csi_windows.shape[1]):
            amp = csi_windows[i, nid, 0]  # [T, K]
            row.extend([float(np.mean(amp)), float(np.std(amp)), float(np.percentile(amp, 90) - np.percentile(amp, 10))])
            env = np.mean(amp, axis=-1)
            pow_spec = np.abs(np.fft.rfft(env - np.mean(env))) ** 2
            tot = float(np.sum(pow_spec)) + 1e-8
            row.append(float(np.sum(pow_spec[(freqs >= 0.3) & (freqs < 3.0)]) / tot))
            row.append(float(np.sum(pow_spec[(freqs >= 3.0) & (freqs < 11.0)]) / tot))
        feats.append(row)
    return np.asarray(feats, dtype=np.float32)


def train_lightgbm_sanity(x_tr: np.ndarray, y_tr: np.ndarray) -> LGBMClassifier:
    clf = LGBMClassifier(n_estimators=80, learning_rate=0.05, random_state=42, verbose=-1)
    clf.fit(x_tr, y_tr)
    return clf
