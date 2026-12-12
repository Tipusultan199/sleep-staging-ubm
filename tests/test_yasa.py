"""The YASA wrapper against stand-ins of both YASA interfaces (YASA itself is optional)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from sleep_ubm.datasets import HMC_CHANNELS, list_hmc, score_night
from sleep_ubm.synthetic import write_hmc_like
from sleep_ubm.yasa_baseline import stage_matrix, yasa_night, yasa_probabilities

OLD = ["W", "N1", "N2", "N3", "R"]  # YASA < 0.7
NEW = ["WAKE", "N1", "N2", "N3", "REM"]  # YASA >= 0.7 (yasa.Hypnogram.proba)


def _frame(columns: list[str], n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(5), size=n)
    return pd.DataFrame(p, columns=columns)


def _fake_yasa(columns: list[str], new_api: bool) -> types.ModuleType:
    module = types.ModuleType("yasa")

    class SleepStaging:
        def __init__(self, raw, eeg_name, *, eog_name=None, emg_name=None, metadata=None):
            assert {eeg_name, eog_name, emg_name} <= set(raw.ch_names)
            self.n = int(raw.n_times / raw.info["sfreq"] // 30)

        if new_api:
            def predict(self):
                return types.SimpleNamespace(proba=_frame(columns, self.n))
        else:
            def predict_proba(self):
                return _frame(columns, self.n)

    module.SleepStaging = SleepStaging
    return module


@pytest.mark.parametrize("columns", [OLD, NEW, ["REM", "N3", "N2", "N1", "WAKE"]])
def test_stage_matrix_orders_columns(columns):
    frame = _frame(columns, 7)
    proba = stage_matrix(frame)
    order = {"W": 0, "WAKE": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}
    assert proba.shape == (7, 5)
    for name in columns:
        np.testing.assert_allclose(proba[:, order[name]], frame[name])


def test_stage_matrix_rejects_unknown_columns():
    with pytest.raises(ValueError, match="unexpected YASA"):
        stage_matrix(_frame(["W", "N1", "N2", "N3", "ART"], 3))


@pytest.mark.parametrize("new_api", [False, True])
def test_yasa_night_with_either_interface(tmp_path, monkeypatch, new_api):
    write_hmc_like(tmp_path / "hmc", n_nights=1, epochs_per_night=40, sfreq=100.0, seed=0)
    night = list_hmc(tmp_path / "hmc")[0]
    scoring = score_night(night)
    columns = NEW if new_api else OLD
    monkeypatch.setitem(sys.modules, "yasa", _fake_yasa(columns, new_api))
    proba = yasa_night(night, scoring, HMC_CHANNELS)
    assert proba.shape == (scoring.n_window, 5)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_probabilities_prefer_the_old_method_when_present():
    staging = types.SimpleNamespace(predict_proba=lambda: "old", predict=lambda: None)
    assert yasa_probabilities(staging) == "old"
