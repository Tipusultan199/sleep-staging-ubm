"""YASA (Vallat & Walker, eLife 2021): an established open-source automatic sleep stager.

It was trained on thousands of nights from the National Sleep Research Resource and is used
here as published, without re-training: one central EEG (C4-M1), one EOG (E1-M2, left outer
canthus) and the chin EMG. HMC is not part of its training data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sleep_ubm.constants import N_STAGES
from sleep_ubm.datasets import ChannelSpec, Night, Scoring, edf_header, match_channels

# YASA names the stages W/N1/N2/N3/R before version 0.7 and WAKE/N1/N2/N3/REM since.
STAGE_INDEX = {"W": 0, "WAKE": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}


def yasa_available() -> bool:
    try:
        import yasa  # noqa: F401
    except Exception:
        return False
    return True


def yasa_probabilities(staging: Any) -> Any:
    """The per-epoch stage probabilities (a DataFrame) of a ``yasa.SleepStaging``:
    ``predict_proba()`` before YASA 0.7, the ``proba`` of the hypnogram ``predict()`` returns
    since."""
    if hasattr(staging, "predict_proba"):
        return staging.predict_proba()
    proba = getattr(staging.predict(), "proba", None)
    if proba is None:
        raise RuntimeError("this YASA version returns no stage probabilities")
    return proba


def stage_matrix(frame: Any) -> np.ndarray:
    """YASA's probability columns as an (n_epochs, 5) array in the order W, N1, N2, N3, REM."""
    proba = np.zeros((len(frame), N_STAGES))
    found = set()
    for column in frame.columns:
        index = STAGE_INDEX.get(str(column).upper())
        if index is not None:
            proba[:, index] = np.asarray(frame[column], dtype=float)
            found.add(index)
    if len(found) != N_STAGES:
        raise ValueError(f"unexpected YASA probability columns: {list(frame.columns)}")
    return proba


def yasa_night(night: Night, scoring: Scoring, channels: tuple[ChannelSpec, ...]) -> np.ndarray:
    """YASA stage probabilities (n_evaluated_epochs, 5) aligned with the technician epochs."""
    import mne
    import yasa

    labels, _ = edf_header(night.psg)
    mapping = match_channels(labels, channels)
    eeg, eog, emg = mapping["C4"], mapping["E1"], mapping["EMG"]
    raw = mne.io.read_raw_edf(night.psg, include=[eeg, eog, emg], preload=True,
                              verbose="error")
    staging = yasa.SleepStaging(raw, eeg_name=eeg, eog_name=eog, emg_name=emg)
    proba = stage_matrix(yasa_probabilities(staging))
    out = np.full((scoring.n_window, N_STAGES), 1.0 / N_STAGES)  # uniform if YASA stops early
    available = max(0, min(len(proba), scoring.stop) - scoring.start)
    out[:available] = proba[scoring.start:scoring.start + available]
    return out.astype(np.float32)
