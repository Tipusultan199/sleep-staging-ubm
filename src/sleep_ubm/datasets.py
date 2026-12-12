"""Datasets: where the recordings are, how they were scored and which epochs are evaluated.

* **HMC** (Haaglanden Medisch Centrum sleep staging database, PhysioNet v1.1): whole-night
  clinical polysomnography with 4 EEG (F4-M1, C4-M1, O2-M1, C3-M2), 2 EOG (E1-M2, E2-M2), chin
  EMG and ECG at 256 Hz, scored in 30-s epochs by sleep technicians (AASM rules). Evaluated
  between "Lights off" and "Lights on" (time in bed).
* **Sleep-EDF Expanded**, sleep-cassette part (PhysioNet): Fpz-Cz and Pz-Oz EEG at 100 Hz from
  healthy people aged 25-101, scored with the Rechtschaffen & Kales rules (stages 3 and 4 become
  N3). Evaluated from 30 min before the first to 30 min after the last sleep epoch, as is usual
  for these day-and-night recordings.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sleep_ubm.constants import EPOCH_SEC, UNKNOWN
from sleep_ubm.utils import save_npz

HMC_STAGES = {"sleep stage w": 0, "sleep stage n1": 1, "sleep stage n2": 2,
              "sleep stage n3": 3, "sleep stage r": 4}
SLEEPEDF_STAGES = {"sleep stage w": 0, "sleep stage 1": 1, "sleep stage 2": 2,
                   "sleep stage 3": 3, "sleep stage 4": 3, "sleep stage r": 4}


@dataclass(frozen=True)
class ChannelSpec:
    """A channel the analysis needs, found in the EDF file by a pattern on its label."""

    name: str  # canonical name: 10-20 label of the active electrode, or a role (E1, EMG)
    kind: str  # eeg | eog | emg
    pattern: str  # regular expression applied to the upper-cased EDF label
    required: bool = True


def _electrode(label: str) -> str:
    # The label as a whole token: "EEG C4-M1" matches C4, "EEG FPZ-CZ" does not match PZ.
    return rf"(?:^|[^A-Z0-9]){label}(?:[^A-Z0-9]|$)"


HMC_CHANNELS = (
    ChannelSpec("F4", "eeg", _electrode("F4")),
    ChannelSpec("C4", "eeg", _electrode("C4")),
    ChannelSpec("O2", "eeg", _electrode("O2")),
    ChannelSpec("C3", "eeg", _electrode("C3")),
    ChannelSpec("E1", "eog", _electrode("(?:E1|LOC)")),
    ChannelSpec("E2", "eog", _electrode("(?:E2|ROC)")),
    ChannelSpec("EMG", "emg", r"EMG|CHIN"),
)
SLEEPEDF_CHANNELS = (
    ChannelSpec("Fpz", "eeg", _electrode("FPZ")),
    ChannelSpec("Pz", "eeg", _electrode("PZ")),
    ChannelSpec("EOG", "eog", r"EOG", required=False),
    ChannelSpec("EMG", "emg", r"EMG", required=False),
)
_OTHER_KINDS = {"eeg": r"EOG|EMG|ECG|EKG", "eog": r"EMG|ECG|EKG", "emg": r"ECG|EKG"}


def match_channels(labels: Iterable[str], specs: Iterable[ChannelSpec]) -> dict[str, str]:
    """Map canonical channel names to EDF labels; raise if a required channel is missing."""
    labels = list(labels)
    upper = {lab: lab.upper() for lab in labels}
    found: dict[str, str] = {}
    missing = []
    for spec in specs:
        rx = re.compile(spec.pattern)
        cands = [lab for lab in labels if rx.search(upper[lab])
                 and not re.search(_OTHER_KINDS[spec.kind], upper[lab])
                 and lab not in found.values()]
        if not cands:
            if spec.required:
                missing.append(spec.name)
            continue
        prefix = spec.kind.upper()
        cands.sort(key=lambda lab: (not upper[lab].startswith(prefix), labels.index(lab)))
        found[spec.name] = cands[0]
    if missing:
        raise ValueError(f"Channel(s) {missing} not found. Channels in the file: {labels}")
    return found


@dataclass(frozen=True)
class Night:
    """One recording and its scoring file."""

    dataset: str  # "hmc" or "sleepedf"
    night_id: str
    subject: str
    psg: Path
    scoring: Path
    age: float | None = None
    sex: str | None = None


# HMC v1.1: SN001-SN154 without SN014, SN064 and SN135, which PhysioNet removed in v1.1.
HMC_IDS = tuple(f"SN{i:03d}" for i in range(1, 155) if i not in (14, 64, 135))


def neuralbench_split(ids: Iterable[str], test_ratio: float = 0.2, valid_ratio: float = 0.2,
                      seed: int = 33) -> dict[str, str]:
    """``{participant: "train" | "val" | "test"}`` as NeuralBench splits a dataset by
    participant (NeuralSet's ``SklearnSplit``): the string-sorted IDs go through scikit-learn's
    ``train_test_split`` with ``random_state`` ``seed``, first for the test share, then for the
    validation share of what remains. For the 151 HMC participants this gives 90 / 30 / 31."""
    from sklearn.model_selection import train_test_split

    groups = sorted({str(i) for i in ids})
    train_valid, test = train_test_split(groups, test_size=test_ratio, random_state=seed,
                                         shuffle=True)
    train, valid = train_test_split(train_valid, test_size=valid_ratio / (1.0 - test_ratio),
                                    random_state=seed, shuffle=True)
    return {**dict.fromkeys(train, "train"), **dict.fromkeys(valid, "val"),
            **dict.fromkeys(test, "test")}


def check_neuralbench_split() -> str:
    """Compare :func:`neuralbench_split` of HMC with NeuralSet's own ``SklearnSplit`` (installed
    with universal-brain); a one-line verdict for ``sleep-ubm check-ubm``."""
    try:
        from neuralset.events.transforms.splitting import SklearnSplit
    except Exception as exc:
        return f"not checked (NeuralSet not importable: {type(exc).__name__})"
    try:
        splitter = SklearnSplit(split_by="subject", valid_split_ratio=0.2, test_split_ratio=0.2,
                                valid_random_state=33, test_random_state=33)
        # One recording event per participant, with the columns NeuralSet checks in every
        # transform's output (type, start, duration, timeline).
        events = splitter(pd.DataFrame({
            "type": "Eeg", "start": 0.0, "duration": 1.0,
            "timeline": [f"hmc-{s}" for s in HMC_IDS], "subject": list(HMC_IDS)}))
        theirs = dict(zip(events["subject"], events["split"], strict=True))
    except Exception as exc:
        return f"not checked ({type(exc).__name__}: {exc})"
    ours = neuralbench_split(HMC_IDS)
    differ = sum(theirs.get(k) != v for k, v in ours.items())
    n_test = sum(v == "test" for v in ours.values())
    return (f"identical to NeuralSet's ({n_test} test nights)" if not differ
            else f"DIFFERENT from NeuralSet's for {differ} participants")


@dataclass
class Scoring:
    """Technician labels of a whole recording and the evaluated epoch range."""

    labels: np.ndarray  # (n_epochs,) int8; epoch e covers [30 e, 30 e + 30) s
    start: int
    stop: int  # one past the last evaluated epoch
    lights_off: float = float("nan")
    lights_on: float = float("nan")

    @property
    def window(self) -> np.ndarray:
        return self.labels[self.start:self.stop]

    @property
    def n_window(self) -> int:
        return self.stop - self.start


def list_hmc(root: Path, max_nights: int | None = None) -> list[Night]:
    """HMC nights with both a PSG file and a scoring file, sorted by ID."""
    rec = Path(root) / "recordings"
    nights = []
    for psg in sorted(rec.glob("SN[0-9][0-9][0-9].edf")):
        night_id = psg.stem
        txt = rec / f"{night_id}_sleepscoring.txt"
        edf = rec / f"{night_id}_sleepscoring.edf"
        scoring = txt if txt.exists() else edf
        if scoring.exists():
            nights.append(Night("hmc", night_id, night_id, psg, scoring))
    return nights[:max_nights] if max_nights else nights


def _sleepedf_demographics(root: Path) -> pd.DataFrame:
    for name in ("SC-subjects.xls", "SC-subjects.csv"):
        path = root / name
        if path.exists():
            frame = pd.read_excel(path) if path.suffix == ".xls" else pd.read_csv(path)
            break
    else:
        return pd.DataFrame(columns=["subject", "night", "age", "sex"])
    cols = {}
    for col in frame.columns:
        key = str(col).strip().lower()
        for want in ("subject", "night", "age", "sex"):
            if key.startswith(want) and want not in cols.values():
                cols[col] = want
    frame = frame.rename(columns=cols)[["subject", "night", "age", "sex"]]
    frame["sex"] = frame["sex"].map({1: "F", 2: "M", "1": "F", "2": "M", "F": "F", "M": "M"})
    return frame


def list_sleepedf(root: Path, max_nights: int | None = None) -> list[Night]:
    """Sleep-EDF sleep-cassette nights (SC4ssN: subject ss, night N) with their hypnogram."""
    root = Path(root)
    demo = _sleepedf_demographics(root)
    nights = []
    for psg in sorted((root / "sleep-cassette").glob("SC4*-PSG.edf")):
        night_id = psg.name[:6]
        hyp = sorted(psg.parent.glob(f"{night_id}*-Hypnogram.edf"))
        if not hyp:
            continue
        subject_no, night_no = int(night_id[3:5]), int(night_id[5])
        row = demo[(demo["subject"] == subject_no) & (demo["night"] == night_no)]
        age = float(row["age"].iloc[0]) if len(row) else None
        sex = row["sex"].iloc[0] if len(row) and isinstance(row["sex"].iloc[0], str) else None
        nights.append(Night("sleepedf", night_id, night_id[:5], psg, hyp[0], age, sex))
    return nights[:max_nights] if max_nights else nights


def labels_from_events(events: Iterable[tuple[float, float, str]],
                       stage_map: dict[str, int]) -> np.ndarray:
    """Expand (onset s, duration s, text) scoring events into one label per 30-s epoch."""
    labels: dict[int, int] = {}
    for onset, duration, text in events:
        key = text.strip().lower()
        if key in stage_map:
            stage = stage_map[key]
        elif key.startswith(("sleep stage", "movement")):
            stage = UNKNOWN
        else:
            continue
        first = int(round(onset / EPOCH_SEC))
        for epoch in range(first, first + max(1, int(round(duration / EPOCH_SEC)))):
            labels[epoch] = stage
    if not labels:
        raise ValueError("no sleep-stage annotations found")
    out = np.full(max(labels) + 1, UNKNOWN, dtype=np.int8)
    for epoch, stage in labels.items():
        if epoch >= 0:
            out[epoch] = stage
    return out


def parse_hmc_scoring(path: Path) -> tuple[np.ndarray, float, float]:
    """Labels and lights-off/on times (s) from an HMC ``*_sleepscoring.txt`` or ``.edf`` file."""
    path = Path(path)
    lights_off = lights_on = float("nan")
    events = []
    if path.suffix.lower() == ".txt":
        with open(path, encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle, skipinitialspace=True):
                if len(row) < 5:
                    continue
                try:
                    onset, duration = float(row[2]), float(row[3])
                except ValueError:
                    continue  # header line
                events.append((onset, duration, row[4]))
    else:
        import mne

        annot = mne.read_annotations(path)
        events = list(zip(annot.onset, annot.duration, annot.description, strict=True))
    for onset, _, text in events:
        key = text.strip().lower()
        if key.startswith("lights off"):
            lights_off = float(onset)
        elif key.startswith("lights on"):
            lights_on = float(onset)
    return labels_from_events(events, HMC_STAGES), lights_off, lights_on


def parse_sleepedf_hypnogram(path: Path) -> np.ndarray:
    import mne

    annot = mne.read_annotations(path)
    return labels_from_events(zip(annot.onset, annot.duration, annot.description, strict=True),
                              SLEEPEDF_STAGES)


def time_in_bed(n_epochs: int, lights_off: float, lights_on: float) -> tuple[int, int]:
    """Epochs from the one containing lights off to the one containing lights on."""
    start = int(np.floor(lights_off / EPOCH_SEC)) if np.isfinite(lights_off) else 0
    stop = int(np.ceil(lights_on / EPOCH_SEC)) if np.isfinite(lights_on) else n_epochs
    start, stop = min(max(start, 0), n_epochs), min(max(stop, 0), n_epochs)
    if stop - start < 20:  # missing or implausible markers: use the whole recording
        return 0, n_epochs
    return start, stop


def sleep_period(labels: np.ndarray, margin_epochs: int) -> tuple[int, int]:
    """From ``margin_epochs`` before the first to ``margin_epochs`` after the last sleep epoch."""
    sleep = np.flatnonzero(np.isin(labels, (1, 2, 3, 4)))
    if len(sleep) == 0:
        return 0, len(labels)
    return max(0, int(sleep[0]) - margin_epochs), min(len(labels),
                                                       int(sleep[-1]) + 1 + margin_epochs)


def edf_header(path: Path) -> tuple[list[str], float]:
    """Channel labels and duration (s) of an EDF file, without reading the signals."""
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    return list(raw.ch_names), raw.n_times / raw.info["sfreq"]


def score_night(night: Night, margin_min: float = 30.0) -> Scoring:
    """Read the technician labels and choose the evaluated epochs of one night."""
    _, duration = edf_header(night.psg)
    n_signal = int(duration // EPOCH_SEC)
    if night.dataset == "hmc":
        labels, lights_off, lights_on = parse_hmc_scoring(night.scoring)
        labels = labels[:n_signal]
        start, stop = time_in_bed(len(labels), lights_off, lights_on)
        return Scoring(labels, start, stop, lights_off, lights_on)
    labels = parse_sleepedf_hypnogram(night.scoring)[:n_signal]
    start, stop = sleep_period(labels, int(round(margin_min * 60 / EPOCH_SEC)))
    return Scoring(labels, start, stop)


def save_scoring(path: Path, scoring: Scoring) -> None:
    save_npz(path, labels=scoring.labels, start=scoring.start, stop=scoring.stop,
             lights_off=scoring.lights_off, lights_on=scoring.lights_on)


def load_scoring(path: Path) -> Scoring:
    with np.load(path) as data:
        return Scoring(data["labels"].astype(np.int8), int(data["start"]), int(data["stop"]),
                       float(data["lights_off"]), float(data["lights_on"]))
