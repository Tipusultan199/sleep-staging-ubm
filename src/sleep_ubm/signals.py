"""Reading signals from EDF, resampling, simulated electrode faults and model input files."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from sleep_ubm.datasets import ChannelSpec, edf_header, match_channels
from sleep_ubm.utils import stable_seed

FLAT_RMS_V = 0.1e-6  # a disconnected or saturated input: almost flat, not exactly zero


def read_channels(psg: Path, specs: tuple[ChannelSpec, ...] | list[ChannelSpec]
                  ) -> tuple[np.ndarray, float, list[ChannelSpec]]:
    """Signals (volts, one row per found channel, in ``specs`` order) and the sampling rate."""
    import mne

    labels, _ = edf_header(psg)
    mapping = match_channels(labels, specs)
    found = [spec for spec in specs if spec.name in mapping]
    picks = [mapping[spec.name] for spec in found]
    raw = mne.io.read_raw_edf(psg, include=picks, preload=True, verbose="error")
    data = raw.get_data()[[raw.ch_names.index(label) for label in picks]]
    return data, float(raw.info["sfreq"]), found


def resample(data: np.ndarray, sfreq: float, target: float) -> np.ndarray:
    """Polyphase resampling along the last axis (with anti-alias filtering)."""
    if abs(sfreq - target) < 1e-9:
        return data
    ratio = Fraction(target / sfreq).limit_denominator(1000)
    return resample_poly(data, ratio.numerator, ratio.denominator, axis=-1)


def band_pass(data: np.ndarray, sfreq: float, l_freq: float | None,
              h_freq: float | None) -> np.ndarray:
    import mne

    return mne.filter.filter_data(np.asarray(data, dtype=np.float64), sfreq, l_freq, h_freq,
                                  verbose="error")


def robust_std(x: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation."""
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) or float(np.std(x)) or 1e-6


def fault_channel(night_id: str, n_eeg: int, seed: int) -> int:
    """Index of the EEG channel that receives the simulated fault in this night (fixed)."""
    return int(np.random.default_rng(stable_seed(seed, night_id, "channel")).integers(n_eeg))


def apply_fault(eeg: np.ndarray, kind: str, channel: int, night_id: str, seed: int,
                noise_scale: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Corrupt one EEG channel for the whole night, at the native sampling rate.

    * ``flat``: the electrode is disconnected; the channel is replaced by 0.1 uV noise.
    * ``noise``: a loose electrode; broadband noise with ``noise_scale`` times the channel's
      robust standard deviation is added (signal-to-noise ratio about -10 dB for 3x).
    * ``drop``: the channel is missing altogether.

    The same night, fault and seed always give the same corruption, so the band-power features
    and the foundation-model embeddings see identical signals. Returns the signals and a mask
    of the channels that are still present.
    """
    out = np.array(eeg, dtype=np.float64, copy=True)
    keep = np.ones(len(out), dtype=bool)
    rng = np.random.default_rng(stable_seed(seed, night_id, kind))
    if kind == "flat":
        out[channel] = rng.normal(0.0, FLAT_RMS_V, out.shape[1])
    elif kind == "noise":
        out[channel] += rng.normal(0.0, noise_scale * robust_std(out[channel]), out.shape[1])
    elif kind == "drop":
        keep[channel] = False
    elif kind != "clean":
        raise ValueError(f"unknown fault {kind!r}")
    return out, keep


def standard_montage():
    """The template 10-05 electrode positions (named ``colin27_1005`` from MNE 1.13 on)."""
    import mne

    try:
        return mne.channels.make_standard_montage("colin27_1005")
    except ValueError:
        return mne.channels.make_standard_montage("standard_1005")


def write_model_input(path: Path, eeg: np.ndarray, sfreq: float, names: list[str],
                      t0: float, t1: float, target_sfreq: float) -> Path:
    """Write EEG between ``t0`` and ``t1`` (s) as a FIF file with standard electrode positions.

    The Universal Brain Model's processor reads any file MNE can read and uses the 3-D electrode
    positions. EDF files carry no positions, so the channels are renamed to the 10-20 label of
    their active electrode (e.g. "EEG C4-M1" -> "C4") and the standard 10-05 montage is set.
    The data are resampled to the model's rate (200 Hz) here, so that the processor's band-pass
    filter (up to 75 Hz) is always below the Nyquist frequency.
    """
    import mne

    i0, i1 = int(round(t0 * sfreq)), int(round(t1 * sfreq))
    segment = resample(eeg[:, i0:i1], sfreq, target_sfreq)
    info = mne.create_info(list(names), target_sfreq, ch_types="eeg")
    raw = mne.io.RawArray(segment, info, verbose="error")
    raw.set_montage(standard_montage(), match_case=False, verbose="error")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(path, overwrite=True, verbose="error")
    return path
