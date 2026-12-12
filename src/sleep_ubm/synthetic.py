"""Synthetic recordings in the real file formats, and a stand-in for the foundation model.

Used by the smoke configuration, the tests and CI, so that every stage runs end to end
without downloading data or model weights. The signals have stage-typical content (alpha in
wake, spindles and K-complexes in N2, slow waves in N3, rapid eye movements and low chin tone
in REM) on top of 1/f background noise, with night-to-night amplitude differences.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from sleep_ubm.constants import EPOCH_SEC

# Stage-to-stage transition probabilities per 30-s epoch (rows W, N1, N2, N3, REM).
TRANSITIONS = np.array([
    [0.86, 0.11, 0.02, 0.00, 0.01],
    [0.08, 0.50, 0.38, 0.00, 0.04],
    [0.02, 0.03, 0.86, 0.06, 0.03],
    [0.01, 0.01, 0.10, 0.88, 0.00],
    [0.03, 0.04, 0.04, 0.00, 0.89],
])
HMC_LABELS = ("EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EOG E1-M2", "EOG E2-M2",
              "EMG chin", "ECG")
HMC_TYPES = ("eeg", "eeg", "eeg", "eeg", "eog", "eog", "emg", "ecg")
SLEEPEDF_LABELS = ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal", "EMG submental")
SLEEPEDF_TYPES = ("eeg", "eeg", "eog", "emg")
HMC_TEXT = ("Sleep stage W", "Sleep stage N1", "Sleep stage N2", "Sleep stage N3",
            "Sleep stage R")
EMG_UV = (25.0, 12.0, 8.0, 7.0, 2.0)


def hypnogram(rng: np.random.Generator, n_epochs: int, lead_wake: int = 4) -> np.ndarray:
    """A Markov-chain hypnogram that starts awake."""
    stages = np.zeros(n_epochs, dtype=np.int8)
    for t in range(lead_wake, n_epochs):
        stages[t] = rng.choice(5, p=TRANSITIONS[stages[t - 1]])
    return stages


def _pink(rng: np.random.Generator, n: int, sfreq: float) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    spectrum /= np.sqrt(np.maximum(freqs, 0.5))
    x = np.fft.irfft(spectrum, n)
    return x / x.std()


def _bursts(rng: np.random.Generator, n: int, sfreq: float, freq: float, count: int,
            width_s: float, amp: float) -> np.ndarray:
    t = np.arange(n) / sfreq
    out = np.zeros(n)
    for centre in rng.uniform(1.0, n / sfreq - 1.0, count):
        out += amp * np.exp(-0.5 * ((t - centre) / (width_s / 2.5)) ** 2) * np.sin(
            2 * np.pi * freq * (t - centre))
    return out


def _eeg_epoch(rng: np.random.Generator, stage: int, n: int, sfreq: float,
               occipital: float) -> np.ndarray:
    t = np.arange(n) / sfreq
    phase = rng.uniform(0, 2 * np.pi)
    if stage == 0:
        x = occipital * 14 * np.sin(2 * np.pi * rng.uniform(9, 11) * t + phase)
        x += 4 * rng.standard_normal(n)
    elif stage == 1:
        x = 10 * np.sin(2 * np.pi * rng.uniform(5, 7) * t + phase)
    elif stage == 2:
        x = _bursts(rng, n, sfreq, rng.uniform(12, 14), 3, 1.0, 16)
        x += _bursts(rng, n, sfreq, 1.0, 1, 1.2, 55)
    elif stage == 3:
        x = 55 * np.sin(2 * np.pi * rng.uniform(0.7, 1.5) * t + phase)
    else:
        x = 8 * np.sin(2 * np.pi * rng.uniform(4.5, 6) * t + phase)
        x += _bursts(rng, n, sfreq, 3.0, 2, 1.5, 9)
    return x


def _eog_epoch(rng: np.random.Generator, stage: int, n: int, sfreq: float) -> np.ndarray:
    t = np.arange(n) / sfreq
    if stage == 0:
        return _bursts(rng, n, sfreq, 0.8, 2, 0.4, 90)
    if stage == 1:
        return 40 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi))
    if stage == 4:
        return _bursts(rng, n, sfreq, 2.0, int(rng.integers(3, 7)), 0.3, 70)
    return np.zeros(n)


def synth_night(rng: np.random.Generator, stages: np.ndarray, sfreq: float,
                montage: str) -> np.ndarray:
    """Signals (volts) for each channel of the HMC or Sleep-EDF layout."""
    n = int(round(EPOCH_SEC * sfreq))
    total = n * len(stages)
    gain = rng.uniform(0.7, 1.3)
    if montage == "hmc":
        occipital = (0.7, 0.8, 1.5, 0.8)
        types = HMC_TYPES
    else:
        occipital = (0.6, 1.4)
        types = SLEEPEDF_TYPES
    rows = []
    eog = np.concatenate([_eog_epoch(rng, s, n, sfreq) for s in stages])
    eeg_count = eog_count = 0
    for kind in types:
        if kind == "eeg":
            occ = occipital[eeg_count]
            eeg_count += 1
            x = np.concatenate([_eeg_epoch(rng, s, n, sfreq, occ) for s in stages])
            x = gain * rng.uniform(0.85, 1.15) * x + 8 * _pink(rng, total, sfreq)
        elif kind == "eog":  # E1 and E2 deflect in opposite directions
            x = (-1.0) ** eog_count * eog + 6 * _pink(rng, total, sfreq)
            eog_count += 1
        elif kind == "emg":
            x = np.repeat(np.array([EMG_UV[s] for s in stages]), n) * rng.standard_normal(total)
        else:  # ecg
            x = 0.05 * _pink(rng, total, sfreq)
            x[(np.arange(total) % int(sfreq)) == 0] += 800
        rows.append(x)
    return np.vstack(rows) * 1e-6


def _export_edf(path: Path, data: np.ndarray, sfreq: float, labels: tuple[str, ...],
                types: tuple[str, ...], start: dt.datetime, annotations=None) -> None:
    import mne

    info = mne.create_info(list(labels), sfreq, ch_types=list(types))
    raw = mne.io.RawArray(data, info, verbose="error")
    raw.set_meas_date(start)
    if annotations is not None:
        raw.set_annotations(annotations)
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="error")


def write_hmc_like(root: Path, n_nights: int, epochs_per_night: int, sfreq: float,
                   seed: int) -> list[Path]:
    """``recordings/SNxxx.edf`` and ``SNxxx_sleepscoring.txt`` in the HMC formats."""
    rec = Path(root) / "recordings"
    written = []
    for i in range(1, n_nights + 1):
        night = f"SN{i:03d}"
        psg, txt = rec / f"{night}.edf", rec / f"{night}_sleepscoring.txt"
        if psg.exists() and txt.exists():
            continue
        rng = np.random.default_rng([seed, i])
        stages = hypnogram(rng, epochs_per_night)
        start = dt.datetime(2001, 1, 1, 23, 59, 30, tzinfo=dt.timezone.utc)
        _export_edf(psg, synth_night(rng, stages, sfreq, "hmc"), sfreq, HMC_LABELS, HMC_TYPES,
                    start)
        lines = ["Date, Time, Recording onset, Duration, Annotation, Linked channel"]
        for e, stage in enumerate(stages):
            when = start + dt.timedelta(seconds=e * EPOCH_SEC)
            lines.append(f"{when:%d.%m.%y}, {when:%H.%M.%S}, {e * EPOCH_SEC:g}, 30, "
                         f"{HMC_TEXT[stage]}, ")
            if e == 2:
                lines.append(f"{when:%d.%m.%y}, {when:%H.%M.%S}, {e * EPOCH_SEC + 3.43:g}, 0, "
                             "Lights off, EEG F4-M1")
        off = (len(stages) - 2) * EPOCH_SEC + 12.5
        lines.append(f"01.01.01, 00.00.00, {off:g}, 0, Lights on, EEG F4-M1")
        txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(psg)
    return written


def write_sleepedf_like(root: Path, n_nights: int, epochs_per_night: int, sfreq: float,
                        seed: int) -> list[Path]:
    """``sleep-cassette/SC4ssNE0-PSG.edf`` + ``-Hypnogram.edf`` with R&K labels and long wake
    periods before and after the night, plus ``SC-subjects.csv`` (age, sex)."""
    import mne

    root = Path(root)
    cassette = root / "sleep-cassette"
    rows, written = [], []
    rk = ("W", "1", "2", "3", "R")
    for i in range(n_nights):
        subject, night_no = i // 2, i % 2 + 1
        night = f"SC4{subject:02d}{night_no}"
        rng = np.random.default_rng([seed, i])
        rows.append({"subject": subject, "night": night_no,
                     "age": int(rng.integers(25, 95)), "sex (F=1)": int(rng.integers(1, 3))})
        psg = cassette / f"{night}E0-PSG.edf"
        hyp = cassette / f"{night}EC-Hypnogram.edf"
        if psg.exists() and hyp.exists():
            continue
        lead, tail = int(rng.integers(70, 90)), int(rng.integers(70, 90))
        core = hypnogram(rng, epochs_per_night, lead_wake=2)
        stages = np.concatenate([np.zeros(lead, np.int8), core, np.zeros(tail, np.int8)])
        start = dt.datetime(1989, 4, 24, 16, 13, tzinfo=dt.timezone.utc)
        _export_edf(psg, synth_night(rng, stages, sfreq, "sleepedf"), sfreq, SLEEPEDF_LABELS,
                    SLEEPEDF_TYPES, start)
        text = [f"Sleep stage {rk[s]}" for s in stages]
        for j in np.flatnonzero(stages == 3):
            if rng.random() < 0.5:
                text[j] = "Sleep stage 4"
        for j in rng.choice(np.arange(lead, lead + len(core)), 2, replace=False):
            text[j] = "Movement time"
        onsets, durations, descriptions = [], [], []
        for j, label in enumerate(text):
            if descriptions and descriptions[-1] == label:
                durations[-1] += EPOCH_SEC
            else:
                onsets.append(j * EPOCH_SEC)
                durations.append(EPOCH_SEC)
                descriptions.append(label)
        onsets.append(len(text) * EPOCH_SEC)
        durations.append(4 * EPOCH_SEC)
        descriptions.append("Sleep stage ?")
        annot = mne.Annotations(onsets, durations, descriptions, orig_time=start)
        n_hyp = int((len(text) + 6) * EPOCH_SEC)
        marker = (np.arange(n_hyp) % 2).astype(float)[None]  # EDF needs a non-constant signal
        _export_edf(hyp, marker, 1.0, ("Event marker",), ("misc",), start, annot)
        written.append(psg)
    import pandas as pd

    pd.DataFrame(rows).to_csv(root / "SC-subjects.csv", index=False)
    return written


class StubProcessor:
    """Same call pattern as ``universal_brain.load_processor(...)``: (path, starts, duration).

    Reads the FIF file, robust-scales each channel over the recording and cuts windows.
    """

    def __call__(self, path: str, starts: list[float], duration: float) -> dict[str, np.ndarray]:
        import mne

        raw = mne.io.read_raw_fif(path, preload=True, verbose="error")
        data = raw.get_data()
        median = np.median(data, axis=1, keepdims=True)
        iqr = np.subtract(*np.percentile(data, [75, 25], axis=1))[:, None]
        data = np.clip((data - median) / np.where(iqr > 0, iqr, 1.0), -20, 20)
        sfreq = raw.info["sfreq"]
        n = int(round(duration * sfreq))
        windows = []
        for s in starts:
            i0 = int(round(s * sfreq))
            if i0 < 0 or i0 + n > data.shape[1]:
                raise ValueError(f"window at {s:.2f} s is outside the recording")
            windows.append(data[:, i0:i0 + n])
        positions = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
        x = np.stack(windows).astype(np.float32)
        return {"x": x, "channel_positions": np.repeat(positions[None], len(x), axis=0)}


class StubEncoder:
    """Same call pattern as ``load_encoder(...)``: ``encoder(**inputs)`` -> tokens
    (windows, channels x patches, dim). Tokens are a fixed random projection of the log power
    spectrum of each 0.5-s patch, so they carry stage information like a real encoder would."""

    dim = 48

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.weights = rng.standard_normal((17, self.dim)) / 4.0

    def __call__(self, x: np.ndarray, channel_positions: np.ndarray | None = None
                 ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        n_win, n_ch, n_samp = x.shape
        patch = 100
        n_patch = n_samp // patch
        patches = x[:, :, :n_patch * patch].reshape(n_win, n_ch, n_patch, patch)
        power = np.abs(np.fft.rfft(patches, axis=-1))[..., 1:17] ** 2
        feats = np.concatenate([np.log(power + 1e-6), np.log(patches.var(axis=-1) + 1e-6)[
            ..., None]], axis=-1)
        tokens = np.tanh(feats @ self.weights / 4.0)
        return tokens.reshape(n_win, n_ch * n_patch, self.dim).astype(np.float32)
