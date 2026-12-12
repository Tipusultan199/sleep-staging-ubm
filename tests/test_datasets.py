from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from sleep_ubm.constants import UNKNOWN
from sleep_ubm.datasets import (
    HMC_CHANNELS,
    HMC_IDS,
    SLEEPEDF_CHANNELS,
    SLEEPEDF_STAGES,
    check_neuralbench_split,
    labels_from_events,
    match_channels,
    neuralbench_split,
    parse_hmc_scoring,
    sleep_period,
    time_in_bed,
)

HMC_TXT = """Date, Time, Recording onset, Duration, Annotation, Linked channel
01.01.01, 23.59.30, 0, 30, Sleep stage W,
02.01.01, 00.00.00, 30, 30, Sleep stage W,
02.01.01, 00.00.03.430, 33.43, 0, Lights off, EEG F4-A1
02.01.01, 00.00.30, 60, 30, Sleep stage N1,
02.01.01, 00.01.00, 90, 60, Sleep stage N2,
02.01.01, 00.02.00, 150, 30, Sleep stage N3,
02.01.01, 00.02.30, 180, 30, Sleep stage R,
02.01.01, 00.03.00, 210, 30, Sleep stage ?,
02.01.01, 00.03.30, 240, 30, Sleep stage W,
02.01.01, 00.03.45, 255.5, 0, Lights on, EEG Fpz-Cz
"""


def test_parse_hmc_scoring(tmp_path):
    path = tmp_path / "SN001_sleepscoring.txt"
    path.write_text(HMC_TXT, encoding="utf-8")
    labels, lights_off, lights_on = parse_hmc_scoring(path)
    assert labels.tolist() == [0, 0, 1, 2, 2, 3, 4, UNKNOWN, 0]  # 60-s N2 row -> 2 epochs
    assert lights_off == pytest.approx(33.43)
    assert lights_on == pytest.approx(255.5)


def test_time_in_bed_uses_epochs_containing_the_markers():
    assert time_in_bed(900, 33.43, 25618.7) == (1, 854)
    assert time_in_bed(900, float("nan"), float("nan")) == (0, 900)
    assert time_in_bed(900, 500.0, 600.0) == (0, 900)  # implausibly short: whole night


def test_sleepedf_labels_merge_stages_3_and_4():
    events = [(0, 90, "Sleep stage W"), (90, 30, "Sleep stage 1"), (120, 60, "Sleep stage 3"),
              (180, 30, "Sleep stage 4"), (210, 30, "Movement time"), (240, 30, "Sleep stage R"),
              (270, 60, "Sleep stage ?")]
    labels = labels_from_events(events, SLEEPEDF_STAGES)
    assert labels.tolist() == [0, 0, 0, 1, 3, 3, 3, UNKNOWN, 4, UNKNOWN, UNKNOWN]


def test_sleep_period_window():
    labels = np.array([0] * 100 + [2] * 10 + [0] * 100, dtype=np.int8)
    assert sleep_period(labels, 60) == (40, 170)
    assert sleep_period(np.zeros(10, dtype=np.int8), 60) == (0, 10)


def test_match_hmc_channels():
    labels = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EMG chin", "EOG E1-M2",
              "EOG E2-M2", "ECG"]
    mapping = match_channels(labels, HMC_CHANNELS)
    assert mapping == {"F4": "EEG F4-M1", "C4": "EEG C4-M1", "O2": "EEG O2-M1",
                       "C3": "EEG C3-M2", "E1": "EOG E1-M2", "E2": "EOG E2-M2",
                       "EMG": "EMG chin"}


def test_match_sleepedf_channels_does_not_confuse_fpz_and_pz():
    labels = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal", "Resp oro-nasal", "EMG submental",
              "Temp rectal", "Event marker"]
    mapping = match_channels(labels, SLEEPEDF_CHANNELS)
    assert mapping["Fpz"] == "EEG Fpz-Cz"
    assert mapping["Pz"] == "EEG Pz-Oz"


def test_missing_required_channel_lists_the_file_channels():
    with pytest.raises(ValueError, match="EEG C4-M1"):
        match_channels(["EEG C4-M1", "EMG chin"], HMC_CHANNELS)


def test_neuralbench_split_of_hmc_has_the_published_test_size():
    split = neuralbench_split(HMC_IDS)
    counts = pd.Series(split).value_counts().to_dict()
    assert len(HMC_IDS) == 151 and counts == {"train": 90, "val": 30, "test": 31}
    assert neuralbench_split(reversed(HMC_IDS)) == split  # input order does not matter


def test_neuralbench_split_follows_neuralset():
    """An independent copy of NeuralSet 0.5.0's ``SklearnSplit._run`` (split by subject) on
    events in shuffled order must assign every participant the same way."""
    rng = np.random.default_rng(1)
    events = pd.DataFrame({"subject": rng.permutation(list(HMC_IDS))})
    groups = events[["subject"]].dropna().drop_duplicates()
    groups = groups.sort_values(
        "subject", key=lambda c: c.astype(object).map(lambda v: (str(v), type(v).__name__)),
        kind="stable")
    inds_train_valid, inds_test = train_test_split(groups.index, test_size=0.2,
                                                   random_state=33, shuffle=True)
    inds_train, inds_valid = train_test_split(groups.loc[inds_train_valid].index,
                                              test_size=0.2 / (1.0 - 0.2), random_state=33,
                                              shuffle=True)
    expected = {**dict.fromkeys(events.loc[inds_train, "subject"], "train"),
                **dict.fromkeys(events.loc[inds_valid, "subject"], "val"),
                **dict.fromkeys(events.loc[inds_test, "subject"], "test")}
    assert neuralbench_split(HMC_IDS) == expected


def _stand_in_neuralset(monkeypatch, run):
    names = ["neuralset", "neuralset.events", "neuralset.events.transforms",
             "neuralset.events.transforms.splitting"]
    modules = {name: types.ModuleType(name) for name in names}

    class SklearnSplit:
        """Like NeuralSet 0.5.0: ``__call__`` runs ``_run``, whose output must have string
        types, start, duration and timeline (``standardize_events(..., auto_fill=False)``)."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __call__(self, events):
            return self._run(events)

        def _run(self, events):
            out = run(events)
            if "type" not in out or not all(isinstance(t, str) for t in out["type"].unique()):
                raise ValueError('events DataFrame must have a "type" column with strings')
            for col in ("start", "duration"):
                if col not in out or out[col].isna().any():
                    raise ValueError(f"Events DataFrame is missing required column '{col}'.")
            if out["timeline"].isna().any():
                raise ValueError("Events DataFrame contains row(s) with NaN timeline.")
            return out

    modules[names[-1]].SklearnSplit = SklearnSplit
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_split_check_against_neuralset_stand_ins(monkeypatch):
    split = neuralbench_split(HMC_IDS)
    _stand_in_neuralset(monkeypatch, lambda e: e.assign(split=e["subject"].map(split)))
    assert check_neuralbench_split() == "identical to NeuralSet's (31 test nights)"
    _stand_in_neuralset(monkeypatch, lambda e: e.assign(split="train"))
    assert check_neuralbench_split().startswith("DIFFERENT from NeuralSet's for 61")


def test_split_check_gives_neuralset_valid_events(monkeypatch):
    seen = {}

    def run(events):
        seen["columns"] = set(events.columns)
        return events.assign(split="train")

    _stand_in_neuralset(monkeypatch, run)
    assert not check_neuralbench_split().startswith("not checked")
    assert {"type", "start", "duration", "timeline", "subject"} <= seen["columns"]
    # A frame NeuralSet rejects is reported, not raised (as on the cluster before the fix).
    _stand_in_neuralset(monkeypatch, lambda e: e.drop(columns="type").assign(split="train"))
    assert check_neuralbench_split().startswith('not checked (ValueError: events DataFrame '
                                                'must have a "type" column')
