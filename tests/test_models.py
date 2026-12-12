from __future__ import annotations

import numpy as np
import pytest

from sleep_ubm.evaluation import chosen_C, external_C, fold_C, fold_indices, make_model
from sleep_ubm.hmm import fit_transitions, forward_backward
from sleep_ubm.metrics import confusion, from_confusion
from sleep_ubm.models import SleepModel
from sleep_ubm.specs import MODEL_SPECS


def test_transitions_skip_unscored_epochs():
    start, trans = fit_transitions([np.array([0, 0, -1, 2, 2])], pseudocount=0.0 + 1e-9)
    assert start.argmax() == 0
    assert trans[0, 0] == pytest.approx(1.0, abs=1e-6)  # 0->0 only; nothing across the gap
    assert trans[2, 2] == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(trans.sum(axis=1), 1.0)


def test_forward_backward_removes_an_isolated_flip():
    trans = np.full((5, 5), 0.01)
    np.fill_diagonal(trans, 0.96)
    lik = np.full((9, 5), 0.05)
    lik[:, 2] = 0.8
    lik[4] = [0.05, 0.05, 0.4, 0.05, 0.45]  # one ambiguous epoch says REM
    post = forward_backward(lik, np.full(5, 0.2), trans)
    assert np.allclose(post.sum(axis=1), 1.0)
    assert (post.argmax(axis=1) == 2).all()


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
def test_every_model_learns_separable_stages(nights, name):
    model = SleepModel(MODEL_SPECS[name], context=1, pca_components=8, hgb_max_iter=30)
    model.fit(nights[:6])
    cm = sum(confusion(n.y, model.predict_proba(n).argmax(1)) for n in nights[6:])
    proba = model.predict_proba(nights[6])
    assert proba.shape == (nights[6].n, 5)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    # Stages are shuffled, so the HMM prior hurts here; agreement must still be well above chance.
    assert from_confusion(cm)["kappa"] > 0.5


def test_missing_classes_in_training_give_zero_probability(nights):
    one = nights[0]
    keep = one.y != 4
    small = type(one)(one.night_id, one.subject, one.y[keep],
                      {k: v[keep] for k, v in one.blocks.items()})
    model = SleepModel(MODEL_SPECS["bp_lr"]).fit([small])
    proba = model.predict_proba(nights[1])
    assert proba.shape[1] == 5 and np.allclose(proba[:, 4], 0.0)


def test_boosting_handles_a_stage_with_a_single_epoch(nights):
    one = nights[0]
    y = one.y.copy()
    y[y == 1] = 2
    y[np.flatnonzero(one.y == 2)[0]] = 1  # exactly one N1 epoch
    rare = type(one)(one.night_id, one.subject, y, dict(one.blocks))
    model = SleepModel(MODEL_SPECS["bp_seq"], hgb_max_iter=20).fit([rare])
    assert model.predict_proba(nights[1]).shape == (nights[1].n, 5)


def test_folds_split_by_participant(nights):
    nights[1].subject = nights[0].subject  # two nights of the same person
    folds = fold_indices(nights, 3, seed=0)
    seen = []
    for train, test in folds:
        train_subjects = {nights[i].subject for i in train}
        assert not train_subjects & {nights[i].subject for i in test}
        seen += list(test)
    assert sorted(seen) == list(range(len(nights)))


def test_make_model_uses_config(fast_config):
    model = make_model(fast_config, "ubm_seq", 0.5)
    assert model.C == 0.5 and model.context == fast_config.features.context
    assert make_model(fast_config, "bp_lr", None).context == 0


def test_label_efficiency_uses_each_folds_own_C():
    selection = {"ubm_seq": [{"fold": 0, "C": 0.1}, {"fold": 1, "C": 1.0}, {"fold": 2, "C": 1.0}],
                 "bp_seq": [{"fold": 0, "C": None}]}
    assert fold_C(selection, "ubm_seq", 0) == 0.1
    assert chosen_C(selection, "ubm_seq") == 1.0
    assert fold_C(selection, "bp_seq", 0) is None


def test_external_models_reuse_the_c_chosen_on_hmc():
    selection = {"bp_lr": [{"fold": 0, "C": 0.01}, {"fold": 1, "C": 0.01}],
                 "ubm_lr": [{"fold": 0, "C": 1.0}], "bp_seq": [{"fold": 0, "C": None}]}
    assert external_C(selection, "bp_avg_lr") == 0.01  # from the per-channel model
    assert external_C(selection, "ubm_lr") == 1.0
    assert external_C(selection, "bp_avg_seq") is None  # boosting has no C
