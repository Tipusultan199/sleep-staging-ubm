from __future__ import annotations

import numpy as np

from sleep_ubm.features import (
    FEATURE_NAMES,
    N_FEATURES,
    channel_features,
    channel_mean,
    epochs_matrix,
    impute_dropped_channel,
    robust_standardize,
    stack_context,
)
from sleep_ubm.signals import apply_fault, fault_channel, resample


def _sine(freq, sfreq=100.0, seconds=30.0, amp=20e-6):
    t = np.arange(int(seconds * sfreq)) / sfreq
    return amp * np.sin(2 * np.pi * freq * t)


def test_band_powers_find_the_dominant_rhythm():
    epochs = np.stack([_sine(10.0), _sine(1.0), _sine(13.5)])
    feats = channel_features(epochs, 100.0)
    rel = feats[:, FEATURE_NAMES.index("rel_delta1"):FEATURE_NAMES.index("rel_gamma") + 1]
    assert feats.shape == (3, N_FEATURES)
    assert rel[0].argmax() == 3  # alpha
    assert rel[1].argmax() == 0  # slow delta
    assert rel[2].argmax() == 4  # sigma (spindle band)
    assert np.isfinite(feats).all()


def test_epochs_matrix_cuts_30_s_epochs():
    x = np.arange(100 * 30 * 5, dtype=float)
    m = epochs_matrix(x, 100.0, 1, 4)
    assert m.shape == (3, 3000)
    assert m[0, 0] == 3000


def test_robust_standardize_handles_constant_columns():
    x = np.column_stack([np.arange(100.0), np.full(100, 5.0)])
    z = robust_standardize(x)
    assert np.isfinite(z).all()
    assert abs(np.median(z[:, 0])) < 1e-6
    assert np.all(z[:, 1] == 0)


def test_stack_context_repeats_edges():
    x = np.arange(4.0)[:, None]
    out = stack_context(x, 1)
    assert out.tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 3]]
    assert stack_context(x, 0) is x


def test_channel_mean_and_imputation():
    block = np.concatenate([np.full((2, N_FEATURES), v) for v in (1.0, 2.0, 3.0, 6.0)], axis=1)
    assert np.allclose(channel_mean(block), 3.0)
    imputed = impute_dropped_channel(block, 3)
    assert np.allclose(imputed[:, 3 * N_FEATURES:], 2.0)  # mean of 1, 2, 3


def test_faults_are_reproducible_and_local():
    rng = np.random.default_rng(0)
    eeg = rng.normal(0, 20e-6, (4, 5000))
    ch = fault_channel("SN001", 4, seed=42)
    assert ch == fault_channel("SN001", 4, seed=42)
    noisy, keep = apply_fault(eeg, "noise", ch, "SN001", 42, 3.0)
    again, _ = apply_fault(eeg, "noise", ch, "SN001", 42, 3.0)
    assert keep.all() and np.array_equal(noisy, again)
    others = [c for c in range(4) if c != ch]
    assert np.array_equal(noisy[others], eeg[others])
    assert noisy[ch].std() > 2.5 * eeg[ch].std()
    flat, _ = apply_fault(eeg, "flat", ch, "SN001", 42)
    assert flat[ch].std() < 1e-6
    _, keep = apply_fault(eeg, "drop", ch, "SN001", 42)
    assert keep.sum() == 3 and not keep[ch]


def test_resample_256_to_100_hz_keeps_duration():
    x = np.zeros((2, 256 * 30))
    assert resample(x, 256.0, 100.0).shape == (2, 3000)
    assert resample(x, 100.0, 100.0) is x
