"""End to end on synthetic recordings in the real HMC and Sleep-EDF file formats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleep_ubm.datasets import list_hmc, list_sleepedf, score_night
from sleep_ubm.download import LOCK_NAME
from sleep_ubm.pipeline import Context, run_pipeline
from sleep_ubm.reporting import END, START


def test_full_pipeline_on_synthetic_data(fast_config, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\nend\n", encoding="utf-8")
    run_pipeline(fast_config, readme=readme)
    run = fast_config.run_dir
    bench = pd.read_csv(run / "tables" / "benchmark.csv")
    assert set(fast_config.trained_models) <= set(bench["model"])
    assert bench["kappa"].between(-1, 1).all()
    assert (bench["n_nights"] == 6).all()
    for name in ("robustness.csv", "external.csv", "label_efficiency.csv",
                 "clinical_agreement.csv", "comparisons.csv", "replication.csv",
                 "external_comparisons.csv", "external_label_efficiency.csv"):
        assert len(pd.read_csv(run / "tables" / name)) > 0, name
    replication = pd.read_csv(run / "tables" / "replication.csv")
    split = pd.read_csv(run / "tables" / "neuralbench_split.csv")
    assert (replication["n_test_nights"] == (split["split"] == "test").sum()).all()
    external = pd.read_csv(run / "tables" / "external.csv")
    assert set(external["model"]) == set(fast_config.external.models)
    ext_comp = pd.read_csv(run / "tables" / "external_comparisons.csv")
    assert set(ext_comp["setting"]) == {"within", "transfer"}
    assert (ext_comp["n_subjects"] < 4).all()  # paired by participant, not by night
    results = (run / "RESULTS.md").read_text(encoding="utf-8")
    assert "Agreement with the technicians" in results
    assert "The published comparison, on the same nights" in results
    assert "Participants where A is better" in results
    assert "Sleep-EDF, which is not in the model's pretraining configuration" in results
    assert len(list((run / "figures").glob("*.png"))) >= 7
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text and "Cohen's κ" in text and text.endswith("end\n")
    assert "On Sleep-EDF, which is not in the model's pretraining configuration" in text
    # Re-running reuses every cache and gives identical results.
    run_pipeline(fast_config, stages=["benchmark"])
    again = pd.read_csv(run / "tables" / "benchmark.csv")
    assert np.allclose(bench["kappa"], again["kappa"])


def test_real_data_runs_wait_for_the_download(fast_config):
    fast_config.data.source = "hmc"
    root = Path(fast_config.data.root)
    root.mkdir(parents=True, exist_ok=True)
    (root / LOCK_NAME).write_text("process 1 on ml01, started 2026-12-11 20:00\n")
    with pytest.raises(RuntimeError, match="has not finished .*ml01"):
        _ = Context(fast_config, 1).primary
    (root / LOCK_NAME).unlink()
    with pytest.raises(FileNotFoundError, match="HMC nights"):
        _ = Context(fast_config, 1).primary


def test_synthetic_files_parse_like_the_real_ones(fast_config):
    run_pipeline(fast_config, stages=["features"])
    root = fast_config.data.root
    hmc = list_hmc(f"{root}/synthetic/hmc")
    edf = list_sleepedf(f"{root}/synthetic/sleepedf")
    assert len(hmc) == 6 and len(edf) == 4
    scoring = score_night(hmc[0])
    assert scoring.start == 2 and scoring.stop == 49  # lights off/on markers
    assert edf[0].age is not None and edf[0].sex in ("F", "M")
    sleep = score_night(edf[0], margin_min=30)
    assert sleep.start > 0 and (sleep.window >= 0).sum() > 0
