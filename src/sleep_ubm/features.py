"""Band-power features per 30-s epoch, per-night normalisation and temporal context.

For every channel and epoch: log absolute power in seven bands (0.5-2, 2-4, 4-8, 8-12, 12-16,
16-30, 30-45 Hz), the same powers relative to 0.5-45 Hz, the 95 % spectral edge frequency,
spectral entropy, log standard deviation and the Hjorth mobility and complexity (19 features).
EEG and EOG are band-passed 0.3-45 Hz, EMG 10-45 Hz, all at 100 Hz.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from sleep_ubm.constants import EPOCH_SEC
from sleep_ubm.signals import band_pass, resample

BANDS = (("delta1", 0.5, 2.0), ("delta2", 2.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0),
         ("sigma", 12.0, 16.0), ("beta", 16.0, 30.0), ("gamma", 30.0, 45.0))
FEATURE_NAMES = ([f"log_{b[0]}" for b in BANDS] + [f"rel_{b[0]}" for b in BANDS]
                 + ["sef95", "spectral_entropy", "log_std", "hjorth_mobility",
                    "hjorth_complexity"])
N_FEATURES = len(FEATURE_NAMES)
FILTERS = {"eeg": (0.3, 45.0), "eog": (0.3, 45.0), "emg": (10.0, 45.0)}
_EPS = 1e-12


def epochs_matrix(x: np.ndarray, sfreq: float, start: int, stop: int) -> np.ndarray:
    """Cut one channel into 30-s epochs ``start``..``stop - 1`` -> (n_epochs, samples)."""
    n = int(round(EPOCH_SEC * sfreq))
    segment = x[start * n:stop * n]
    if len(segment) < (stop - start) * n:
        raise ValueError(f"signal too short for epochs {start}-{stop}")
    return segment.reshape(stop - start, n)


def channel_features(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """19 features for each row of ``epochs`` (volts) -> (n_epochs, 19)."""
    x = np.asarray(epochs, dtype=np.float64) * 1e6  # microvolts
    nperseg = int(round(4 * sfreq))
    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    df = freqs[1] - freqs[0]
    in_total = (freqs >= 0.5) & (freqs < 45.0)
    total = psd[:, in_total].sum(axis=1) * df + _EPS
    absolute = np.stack([psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) * df
                         for _, lo, hi in BANDS], axis=1)
    p = psd[:, in_total]
    cumulative = np.cumsum(p, axis=1) / (p.sum(axis=1, keepdims=True) + _EPS)
    sef95 = freqs[in_total][np.argmax(cumulative >= 0.95, axis=1)]
    pn = p / (p.sum(axis=1, keepdims=True) + _EPS)
    entropy = -(pn * np.log(pn + _EPS)).sum(axis=1) / np.log(p.shape[1])
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    var_x, var_dx, var_ddx = x.var(axis=1), dx.var(axis=1), ddx.var(axis=1)
    mobility = np.sqrt(var_dx / (var_x + _EPS))
    complexity = np.sqrt(var_ddx / (var_dx + _EPS)) / (mobility + _EPS)
    return np.column_stack([np.log10(absolute + _EPS), absolute / total[:, None], sef95,
                            entropy, np.log10(np.sqrt(var_x) + _EPS), mobility, complexity])


def night_features(data: np.ndarray, sfreq: float, kinds: list[str], start: int, stop: int,
                   target_sfreq: float = 100.0) -> dict[str, np.ndarray]:
    """Features of epochs ``start``..``stop - 1`` grouped by channel kind.

    ``data`` holds one row per channel (volts) and ``kinds`` gives each row's kind. Returns
    ``{"eeg": (n, 19 * n_eeg), "eog": ..., "emg": ...}`` for the kinds present.
    """
    signals = resample(np.asarray(data, dtype=np.float64), sfreq, target_sfreq)
    blocks: dict[str, list[np.ndarray]] = {}
    for row, kind in zip(signals, kinds, strict=True):
        filtered = band_pass(row, target_sfreq, *FILTERS[kind])
        epochs = epochs_matrix(filtered, target_sfreq, start, stop)
        blocks.setdefault(kind, []).append(channel_features(epochs, target_sfreq))
    return {kind: np.concatenate(parts, axis=1).astype(np.float32)
            for kind, parts in blocks.items()}


def impute_dropped_channel(eeg_block: np.ndarray, channel: int) -> np.ndarray:
    """Replace one channel's features by the mean of the other EEG channels (missing input)."""
    n = len(eeg_block)
    per_channel = eeg_block.reshape(n, -1, N_FEATURES).copy()
    others = [c for c in range(per_channel.shape[1]) if c != channel]
    per_channel[:, channel] = per_channel[:, others].mean(axis=1)
    return per_channel.reshape(n, -1)


def channel_mean(eeg_block: np.ndarray) -> np.ndarray:
    """Average the per-channel features over EEG channels (montage-independent)."""
    return eeg_block.reshape(len(eeg_block), -1, N_FEATURES).mean(axis=1)


def robust_standardize(x: np.ndarray, clip: float = 10.0) -> np.ndarray:
    """Per-night standardisation of every column: (x - median) / (IQR / 1.349), clipped.

    Uses only the night's own (unlabelled) data, so it is applied identically to training and
    test nights and removes differences in overall amplitude between recordings.
    """
    x = np.asarray(x, dtype=np.float32)
    median = np.median(x, axis=0)
    q75, q25 = np.percentile(x, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    fallback = x.std(axis=0)
    scale = np.where(scale > 1e-8, scale, np.where(fallback > 1e-8, fallback, 1.0))
    return np.clip((x - median) / scale, -clip, clip).astype(np.float32)


def stack_context(x: np.ndarray, k: int) -> np.ndarray:
    """Concatenate each epoch with its ``k`` neighbours on each side (edges repeated)."""
    if k <= 0:
        return x
    n = len(x)
    index = np.clip(np.arange(n)[:, None] + np.arange(-k, k + 1)[None, :], 0, n - 1)
    return x[index].reshape(n, -1)
