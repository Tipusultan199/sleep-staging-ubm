from __future__ import annotations

import sys
import types

import numpy as np

from sleep_ubm.config import UBMConfig
from sleep_ubm.embed import Embedder, check_ubm, pretraining_mentions, window_offsets
from sleep_ubm.signals import write_model_input
from sleep_ubm.synthetic import StubEncoder, StubProcessor


def _fif(tmp_path, names=("F4", "C4", "O2", "C3"), seconds=40, sfreq=200.0):
    rng = np.random.default_rng(0)
    data = rng.normal(0, 20e-6, (len(names), int(seconds * sfreq)))
    return write_model_input(tmp_path / "x_raw.fif", data, sfreq, list(names), 0, seconds,
                             sfreq)


def test_windows_tile_the_epoch_without_crossing_it():
    offsets = window_offsets(UBMConfig())
    assert np.allclose(offsets, [0, 22 / 3, 44 / 3, 22])
    assert offsets[-1] + UBMConfig().window_sec == 30
    assert window_offsets(UBMConfig(windows_per_epoch=1)).tolist() == [11.0]


def test_model_input_has_electrode_positions(tmp_path):
    import mne

    raw = mne.io.read_raw_fif(_fif(tmp_path), verbose="error")
    assert raw.info["sfreq"] == 200.0
    positions = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    assert np.isfinite(positions).all() and (np.abs(positions).sum(axis=1) > 0).all()


def test_batching_does_not_change_embeddings(tmp_path):
    fif = _fif(tmp_path)
    starts = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0]
    whole = Embedder(StubProcessor(), StubEncoder(), batch_size=100, chunk=100)(fif, starts, 8.0)
    small = Embedder(StubProcessor(), StubEncoder(), batch_size=2, chunk=3)(fif, starts, 8.0)
    assert whole.shape == (7, StubEncoder.dim)
    assert np.allclose(whole, small, atol=1e-6)


def test_variable_channel_sets(tmp_path):
    fif = _fif(tmp_path, names=("Fpz", "Pz"))
    emb = Embedder(StubProcessor(), StubEncoder())(fif, [0.0, 8.0], 8.0)
    assert emb.shape == (2, StubEncoder.dim)


def test_check_ubm_with_the_stub(capsys):
    assert check_ubm(UBMConfig(backend="stub")) == 0
    assert "UBM check passed" in capsys.readouterr().out


def test_check_ubm_explains_a_failed_model_load(monkeypatch, capsys):
    def offline(*args, **kwargs):
        raise OSError("no internet")

    fake = types.ModuleType("universal_brain")
    fake.load_processor = fake.load_encoder = offline
    monkeypatch.setitem(sys.modules, "universal_brain", fake)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))  # loading fails first
    assert check_ubm(UBMConfig(model="tiny")) == 1
    out = capsys.readouterr().out
    assert "Cannot load the model: OSError('no internet')" in out and "huggingface.co" in out


class CachingProcessor(StubProcessor):
    """Like the real processor: keeps every recording it has read."""

    def __init__(self):
        self.cache = {}

    def __call__(self, path, starts, duration):
        self.cache[str(path)] = True
        return super().__call__(path, starts, duration)


def test_each_recording_gets_a_fresh_processor(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = _fif(tmp_path / "a"), _fif(tmp_path / "b")
    processor = CachingProcessor()
    embedder = Embedder(processor, StubEncoder(), fresh_processor=True)
    shared = Embedder(StubProcessor(), StubEncoder())
    for fif in (first, second):
        assert np.allclose(embedder(fif, [0.0, 8.0], 8.0), shared(fif, [0.0, 8.0], 8.0))
    assert processor.cache == {} and embedder.fresh_processor


def test_processor_that_cannot_be_copied_is_shared(tmp_path, caplog):
    class Uncopyable(CachingProcessor):
        def __deepcopy__(self, memo):
            raise TypeError("no copies")

    processor = Uncopyable()
    embedder = Embedder(processor, StubEncoder(), fresh_processor=True)
    assert embedder(_fif(tmp_path), [0.0], 8.0).shape == (1, StubEncoder.dim)
    assert not embedder.fresh_processor and len(processor.cache) == 1


def test_pretraining_config_check_ignores_comments(tmp_path, monkeypatch):
    package = tmp_path / "universal_brain"
    (package / "configs").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "configs" / "eeg.yaml").write_text(
        "names:\n  - Alvarez2022Haaglanden\n  # - Kemp2000Analysis (not used)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "universal_brain", raising=False)
    assert pretraining_mentions() == {"HMC": True, "Sleep-EDF": False}
