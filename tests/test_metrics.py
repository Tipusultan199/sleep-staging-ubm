from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from sleep_ubm.metrics import (
    agreement,
    bootstrap_ci,
    calibration,
    clinical_summary,
    confusion,
    from_confusion,
    holm,
    icc_a1,
    paired_comparison,
)


def test_confusion_metrics_match_scikit_learn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.integers(0, 5, 500))
    m = from_confusion(confusion(y, p))
    assert m["kappa"] == pytest.approx(cohen_kappa_score(y, p))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert m["accuracy"] == pytest.approx(np.mean(y == p))


def test_unscored_epochs_are_ignored():
    cm = confusion(np.array([0, -1, 2]), np.array([0, 3, 2]))
    assert cm.sum() == 2


def test_clinical_summary_aasm_definitions():
    # 2 epochs wake, then N1 N2 N2 W N3 REM REM W  (time in bed = 10 epochs = 5 min)
    hyp = np.array([0, 0, 1, 2, 2, 0, 3, 4, 4, 0])
    s = clinical_summary(hyp)
    assert s["tst_min"] == 3.0  # 6 sleep epochs
    assert s["sol_min"] == 1.0
    assert s["waso_min"] == pytest.approx(5.0 - 1.0 - 3.0)
    assert s["se_pct"] == pytest.approx(60.0)
    assert s["rem_latency_min"] == pytest.approx(2.5)  # onset epoch 2 -> first REM epoch 7
    assert s["n3_pct"] == pytest.approx(100 / 6)


def test_clinical_summary_without_sleep_or_rem():
    s = clinical_summary(np.zeros(20, dtype=int))
    assert s["tst_min"] == 0 and s["sol_min"] == 10.0 and np.isnan(s["rem_latency_min"])
    assert np.isnan(clinical_summary(np.array([0, 2, 2]))["rem_latency_min"])


def test_icc_and_agreement():
    rng = np.random.default_rng(1)
    t = rng.normal(400, 40, 50)
    assert icc_a1(t, t) == pytest.approx(1.0)
    shifted = agreement(t, t + 10)
    assert shifted["bias"] == pytest.approx(10.0)
    assert shifted["loa_low"] == pytest.approx(10.0) and shifted["icc"] < 1.0
    noisy = agreement(t, t + rng.normal(0, 40, 50))
    assert 0 < noisy["icc"] < 0.9


def test_bootstrap_ci_contains_the_estimate():
    rng = np.random.default_rng(2)
    cms = []
    for _ in range(20):
        y = rng.integers(0, 5, 100)
        p = np.where(rng.random(100) < 0.8, y, rng.integers(0, 5, 100))
        cms.append(confusion(y, p))
    cms = np.stack(cms)
    ci = bootstrap_ci(cms, 200, seed=0)
    estimate = from_confusion(cms.sum(axis=0))["kappa"]
    assert ci["kappa"][0] <= estimate <= ci["kappa"][1]


def test_holm_and_paired_comparison():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(holm([float("nan"), 0.01])[0])
    a = np.linspace(0.6, 0.8, 30)
    out = paired_comparison(a + 0.05, a)
    assert out["median_diff"] == pytest.approx(0.05) and out["share_a_better"] == 1.0
    assert out["p_value"] < 0.001


def test_calibration_of_a_perfectly_calibrated_model():
    y = np.array([0] * 80 + [1] * 20)
    proba = np.tile([0.8, 0.2, 0, 0, 0], (100, 1))
    out = calibration(proba, y)
    assert out["ece"] == pytest.approx(0.0, abs=1e-9)
    assert out["brier"] == pytest.approx(0.8 * 0.08 + 0.2 * 1.28)
