from __future__ import annotations

import pytest

from sleep_ubm import download as dl
from sleep_ubm import embed
from sleep_ubm.cli import main


@pytest.mark.parametrize("status", [0, 1])
def test_prepare_weights_runs_the_model_check(configs_dir, monkeypatch, status):
    """`prepare --only weights` embeds synthetic windows (caching everything the model fetches
    on first use) and passes the check's exit status on."""
    seen = []

    def fake_check(cfg, n_threads=1):
        seen.append(cfg.model)
        return status

    monkeypatch.setattr(embed, "check_ubm", fake_check)
    args = ["prepare", "--config", str(configs_dir / "quick.yaml"), "--only", "weights"]
    assert main(args) == status
    assert seen == ["tiny"]


def test_prepare_holds_the_download_lock_while_downloading(configs_dir, monkeypatch, tmp_path):
    root = tmp_path / "data"
    seen = []

    def fake_download(name, dest, max_nights=None, workers=4):
        seen.append((name, (root / dl.LOCK_NAME).exists()))
        return {"verified": 0, "downloaded": 0}

    monkeypatch.setattr(dl, "download", fake_download)
    args = ["prepare", "--config", str(configs_dir / "quick.yaml"), "--only", "hmc",
            "sleepedf", "--set", f"data.root={root.as_posix()}"]
    assert main(args) == 0
    assert seen == [("hmc", True), ("sleepedf", True)]
    assert not (root / dl.LOCK_NAME).exists()


def test_prepare_skips_the_model_for_the_stub(configs_dir, monkeypatch):
    monkeypatch.setattr(embed, "check_ubm", lambda *a, **k: pytest.fail("model loaded"))
    args = ["prepare", "--config", str(configs_dir / "smoke.yaml"), "--only", "weights"]
    assert main(args) == 0
