"""Shared fixtures. Every test uses synthetic data; nothing is downloaded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sleep_ubm.config import load_config
from sleep_ubm.models import NightData

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def configs_dir() -> Path:
    return CONFIGS


@pytest.fixture
def fast_config(tmp_path):
    """The smoke configuration, shrunk so that the end-to-end test takes well under a minute."""
    cfg = load_config(CONFIGS / "smoke.yaml", [
        f"data.root={(tmp_path / 'data').as_posix()}",
        f"output_dir={(tmp_path / 'results').as_posix()}",
        "data.synthetic.n_nights=6", "data.synthetic.epochs_per_night=50",
        "data.synthetic.sfreq=100", "external.synthetic.n_nights=4",
        "external.synthetic.epochs_per_night=40", "cv.n_splits=2", "cv.hgb_max_iter=20",
        "cv.n_bootstrap=20", "label_efficiency.sizes=[1]", "label_efficiency.repeats=1",
        "robustness.n_nights=2", "external.n_splits=2", "n_jobs=1",
    ])
    return cfg


def make_nights(n_nights: int = 8, n_epochs: int = 80, seed: int = 0) -> list[NightData]:
    """Nights with separable features: each stage shifts the feature means."""
    rng = np.random.default_rng(seed)
    nights = []
    for i in range(n_nights):
        y = np.repeat(np.arange(5), n_epochs // 5).astype(np.int8)
        rng.shuffle(y)
        centres = np.eye(5)[y] * 3.0
        eeg = np.concatenate([centres + rng.normal(0, 1, (len(y), 5)),
                              rng.normal(0, 1, (len(y), 14))], axis=1)
        nights.append(NightData(f"N{i:02d}", f"S{i:02d}", y, {
            "eeg": eeg.astype(np.float32),
            "eog": rng.normal(0, 1, (len(y), 19)).astype(np.float32),
            "emg": rng.normal(0, 1, (len(y), 19)).astype(np.float32),
            "ubm": np.concatenate([centres, rng.normal(0, 1, (len(y), 27))],
                                  axis=1).astype(np.float32)}))
    return nights


@pytest.fixture
def nights() -> list[NightData]:
    return make_nights()
