from __future__ import annotations

import pytest

from sleep_ubm.config import apply_overrides, load_config


@pytest.mark.parametrize("name", ["smoke", "quick", "default"])
def test_shipped_configs_load(configs_dir, name):
    cfg = load_config(configs_dir / f"{name}.yaml")
    assert cfg.name == name
    assert cfg.trained_models


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\ncv:\n  n_split: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_config(path)


def test_overrides_are_parsed_as_yaml(configs_dir):
    cfg = load_config(configs_dir / "default.yaml", ["ubm.model=small", "cv.n_splits=3",
                                                     "cv.logistic_C=[0.5, 2]"])
    assert cfg.ubm.model == "small"
    assert cfg.cv.n_splits == 3
    assert cfg.cv.logistic_C == [0.5, 2.0]


def test_override_needs_equals_sign():
    with pytest.raises(ValueError, match="key=value"):
        apply_overrides({}, ["ubm.model"])


def test_ubm_models_need_embeddings(configs_dir):
    with pytest.raises(ValueError, match="ubm.enabled"):
        load_config(configs_dir / "default.yaml", ["ubm.enabled=false"])


def test_external_models_must_be_montage_independent(configs_dir):
    with pytest.raises(ValueError, match="montage-independent"):
        load_config(configs_dir / "default.yaml", ["external.models=[bp_seq]"])


def test_external_learning_curves_use_external_models(configs_dir):
    with pytest.raises(ValueError, match="external.label_efficiency_models"):
        load_config(configs_dir / "default.yaml", ["external.models=[bp_avg_seq]"])
    cfg = load_config(configs_dir / "default.yaml", ["external.models=[bp_avg_seq]",
                                                     "external.label_efficiency_models=[]"])
    assert cfg.external.label_efficiency_models == []
