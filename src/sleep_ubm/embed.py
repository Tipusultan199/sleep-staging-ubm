"""Universal Brain Model embeddings: one vector per 8-s window, four windows per 30-s epoch.

The model is used exactly as its README shows::

    processor = load_processor("base", device="eeg")   # "device" = recording modality
    encoder = load_encoder("base", device="eeg")
    inputs = processor(path, starts=[0, 8, 16], duration=8)
    tokens = encoder(**inputs)        # (windows, channels x 16 patches, 768)
    embedding = tokens.mean(dim=1)    # one vector per window

Each 30-s epoch is covered by four 8-s windows starting at 0, 7.3, 14.7 and 22 s, so no window
crosses an epoch boundary. The encoder is frozen; nothing is fine-tuned.
"""

from __future__ import annotations

import copy
import gc
import inspect
import tempfile
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from sleep_ubm.config import UBMConfig
from sleep_ubm.constants import EPOCH_SEC
from sleep_ubm.datasets import ChannelSpec, Night, Scoring
from sleep_ubm.signals import apply_fault, fault_channel, read_channels, write_model_input
from sleep_ubm.utils import get_logger

MARGIN_SEC = 4.0  # extra signal on both sides of the evaluated epochs (filter edge effects)

# Studies of interest by their NeuralSet names, to check the pretraining configuration.
PRETRAINING_STUDIES = {"Alvarez2022Haaglanden": "HMC", "Kemp2000Analysis": "Sleep-EDF"}


def window_offsets(cfg: UBMConfig) -> np.ndarray:
    """Start of each window within its 30-s epoch, evenly spread from 0 to 30 - length."""
    if cfg.windows_per_epoch == 1:
        return np.array([(EPOCH_SEC - cfg.window_sec) / 2])
    return np.linspace(0.0, EPOCH_SEC - cfg.window_sec, cfg.windows_per_epoch)


def _leading_dim(inputs: Mapping[str, Any]) -> int:
    if "x" in inputs and hasattr(inputs["x"], "shape"):
        return int(inputs["x"].shape[0])
    for value in inputs.values():
        if hasattr(value, "shape") and len(value.shape) > 0:
            return int(value.shape[0])
    raise RuntimeError(f"cannot find the number of windows in processor output {list(inputs)}")


def _take(value: Any, i: int, j: int, n: int, device: Any) -> Any:
    """Rows i:j of every per-window entry; moved to the model's device if it is a tensor."""
    if hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == n:
        value = value[i:j]
    elif isinstance(value, (list, tuple)) and len(value) == n:
        value = value[i:j]
    if device is not None and hasattr(value, "to") and hasattr(value, "shape"):
        value = value.to(device)
    return value


def _as_tokens(output: Any) -> Any:
    if hasattr(output, "shape"):
        return output
    if isinstance(output, Mapping):
        return output.get("tokens", next(iter(output.values())))
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise RuntimeError(f"unexpected encoder output of type {type(output).__name__}")


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


class Embedder:
    """Turns (file, window starts) into pooled embeddings with a processor and an encoder.

    The Universal Brain Model's processor keeps every recording it has preprocessed in memory
    (``keep_in_ram``). Over hundreds of nights that would exhaust the job's RAM, so with
    ``fresh_processor`` each recording gets a copy of the untouched processor, dropped
    afterwards.
    """

    def __init__(self, processor: Any, encoder: Any, device: Any = None, batch_size: int = 256,
                 chunk: int = 2048, fresh_processor: bool = False) -> None:
        self.processor, self.encoder, self.device = processor, encoder, device
        self.batch_size, self.chunk = batch_size, chunk
        self.fresh_processor = fresh_processor

    def processor_for_recording(self) -> Any:
        """A processor with an empty cache (or the shared one if it cannot be copied)."""
        if not self.fresh_processor:
            return self.processor
        try:
            return copy.deepcopy(self.processor)
        except Exception as exc:
            get_logger().warning("Cannot copy the processor (%s: %s); one processor is shared, "
                                 "so memory grows with every night", type(exc).__name__, exc)
            self.fresh_processor = False
            return self.processor

    def _encode(self, inputs: Any, expected: int) -> np.ndarray:
        mapping = dict(inputs) if isinstance(inputs, Mapping) else dict(vars(inputs))
        n = _leading_dim(mapping)
        if n != expected:
            raise RuntimeError(f"the processor returned {n} windows for {expected} start times")
        try:
            import torch

            context = torch.inference_mode()
        except ImportError:
            context = nullcontext()
        pooled = []
        with context:
            for i in range(0, n, self.batch_size):
                j = min(n, i + self.batch_size)
                batch = {k: _take(v, i, j, n, self.device) for k, v in mapping.items()}
                tokens = _as_tokens(self.encoder(**batch))
                pooled.append(_to_numpy(tokens.mean(1)))  # mean over channels x patches
        return np.concatenate(pooled)

    def __call__(self, path: Path, starts: list[float], duration: float) -> np.ndarray:
        processor = self.processor_for_recording()
        out = []
        for i in range(0, len(starts), self.chunk):
            part = [float(s) for s in starts[i:i + self.chunk]]
            inputs = processor(str(path), starts=part, duration=float(duration))
            out.append(self._encode(inputs, len(part)))
        if processor is not self.processor:
            del processor
            gc.collect()  # the copy's cached recording
        return np.concatenate(out)


def load_embedder(cfg: UBMConfig, n_threads: int = 1) -> Embedder:
    """The Universal Brain Model (weights from Hugging Face on first use) or the stub."""
    if cfg.backend == "stub":
        from sleep_ubm.synthetic import StubEncoder, StubProcessor

        return Embedder(StubProcessor(), StubEncoder(), None, cfg.batch_size, cfg.processor_chunk)

    import torch
    from universal_brain import load_encoder, load_processor

    kwargs = {"revision": cfg.revision} if cfg.revision else {}
    processor = load_processor(cfg.model, device="eeg", **kwargs)
    if "progress" in inspect.signature(load_encoder).parameters:
        kwargs["progress"] = False  # no progress bar per batch in the job logs
    encoder = load_encoder(cfg.model, device="eeg", **kwargs)
    use_cuda = cfg.device == "cuda" or (cfg.device == "auto" and torch.cuda.is_available())
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ubm.device is 'cuda' but PyTorch sees no GPU on this node")
    device = torch.device("cuda" if use_cuda else "cpu")
    if not use_cuda:
        torch.set_num_threads(max(1, n_threads))
    if hasattr(encoder, "eval"):
        encoder.eval()
    if hasattr(encoder, "to"):
        moved = encoder.to(device)
        encoder = moved if moved is not None else encoder
    get_logger().info("Universal Brain Model '%s' on %s%s", cfg.model, device,
                      "" if use_cuda else f" ({max(1, n_threads)} threads)")
    listed = pretraining_mentions()
    if listed:
        get_logger().info("universal-brain's EEG pretraining configuration lists: %s",
                          ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in listed.items()))
    return Embedder(processor, encoder, device, cfg.batch_size, cfg.processor_chunk,
                    fresh_processor=True)


def pretraining_mentions() -> dict[str, bool] | None:
    """Whether the EEG pretraining configuration of the installed universal-brain package
    (``configs/eeg.yaml``) lists HMC and Sleep-EDF, outside comments. None if unavailable.

    Listed there does not prove the released checkpoint saw the data: its model card says it
    was trained on a subset of the pretraining studies (see docs/METHODS.md).
    """
    try:
        from importlib.resources import files

        text = (files("universal_brain") / "configs" / "eeg.yaml").read_text(encoding="utf-8")
    except Exception:
        return None
    code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    return {label: name in code for name, label in PRETRAINING_STUDIES.items()}


def embed_night(embedder: Embedder, night: Night, scoring: Scoring,
                channels: tuple[ChannelSpec, ...], cfg: UBMConfig, condition: str = "clean",
                seed: int = 0, noise_scale: float = 3.0, tmp_dir: Path | None = None
                ) -> tuple[np.ndarray, str]:
    """Embeddings (n_epochs, windows_per_epoch, dim) of the evaluated epochs of one night.

    ``condition`` is ``clean`` or a simulated fault (``flat``, ``noise``, ``drop``) on one EEG
    channel. Returns the embeddings and the name of the faulted channel ("" when clean).
    """
    eeg_specs = tuple(s for s in channels if s.kind == "eeg")
    data, sfreq, found = read_channels(night.psg, eeg_specs)
    names = [s.name for s in found]
    faulted = ""
    if condition != "clean":
        ch = fault_channel(night.night_id, len(names), seed)
        data, keep = apply_fault(data, condition, ch, night.night_id, seed, noise_scale)
        faulted = names[ch]
        data, names = data[keep], [n for n, k in zip(names, keep, strict=True) if k]
    duration = data.shape[1] / sfreq
    t0 = max(0.0, scoring.start * EPOCH_SEC - MARGIN_SEC)
    t1 = min(duration, scoring.stop * EPOCH_SEC + MARGIN_SEC)
    offsets = window_offsets(cfg)
    starts = [e * EPOCH_SEC + o - t0 for e in range(scoring.start, scoring.stop) for o in offsets]
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        fif = write_model_input(Path(tmp) / f"{night.night_id}_{condition}_raw.fif", data, sfreq,
                                names, t0, t1, cfg.sfreq)
        emb = embedder(fif, starts, cfg.window_sec)
    return emb.reshape(scoring.n_window, len(offsets), -1), faulted


def check_ubm(cfg: UBMConfig, n_threads: int = 1) -> int:
    """Load the model and embed a few synthetic windows; print what the API returns."""
    print(f"Backend: {cfg.backend}   model: {cfg.model}   device: {cfg.device}")
    if cfg.backend == "universal_brain":
        try:
            import universal_brain
        except Exception as exc:
            print(f"Cannot import universal_brain: {exc!r}")
            print("Install it in the environment: pip install -e '.[ubm]' (Python >= 3.12).")
            return 1
        for name in ("load_processor", "load_encoder"):
            try:
                signature = str(inspect.signature(getattr(universal_brain, name)))
            except Exception as exc:  # missing name or a callable without a signature
                signature = f": {exc!r}"
            print(f"universal_brain.{name}{signature}")
    started = time.perf_counter()
    try:
        embedder = load_embedder(cfg, n_threads)
    except Exception as exc:
        print(f"Cannot load the model: {exc!r}")
        print("The first load downloads the weights from huggingface.co: run it on a node with"
              " internet (a login node, or ml01 in OnDemand). Later loads use .hf_cache.")
        return 1
    print(f"Model loaded in {time.perf_counter() - started:.1f} s")
    rng = np.random.default_rng(0)
    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        for names in (["F4", "C4", "O2", "C3"], ["Fpz", "Pz"]):
            seconds, sfreq = 64, cfg.sfreq
            t = np.arange(int(seconds * sfreq)) / sfreq
            data = np.stack([20e-6 * np.sin(2 * np.pi * 10 * t + i) + 5e-6 *
                             rng.standard_normal(len(t)) for i in range(len(names))])
            fif = write_model_input(Path(tmp) / f"check_{len(names)}ch_raw.fif", data, sfreq,
                                    names, 0, seconds, sfreq)
            print(f"\n{len(names)} channels {names}:")
            try:
                inputs = embedder.processor_for_recording()(
                    str(fif), starts=[0.0, 8.0, 16.0], duration=cfg.window_sec)
                mapping = dict(inputs) if isinstance(inputs, Mapping) else dict(vars(inputs))
                for key, value in mapping.items():
                    shape = tuple(value.shape) if hasattr(value, "shape") else type(value).__name__
                    print(f"  processor output {key!r}: {shape}")
                started = time.perf_counter()
                emb = embedder(fif, [0.0, 8.0, 16.0, 24.0], cfg.window_sec)
                elapsed = time.perf_counter() - started
                print(f"  pooled embeddings: {emb.shape}, finite: {bool(np.isfinite(emb).all())},"
                      f" {elapsed / len(emb) * 1000:.0f} ms per window")
            except Exception as exc:
                status = 1
                print(f"  FAILED: {exc!r}")
    if cfg.backend == "universal_brain":
        print(f"\nFresh processor per recording (keeps memory flat): "
              f"{'yes' if embedder.fresh_processor else 'NO, memory will grow per night'}")
        listed = pretraining_mentions()
        if listed is not None:
            print("Listed in universal-brain's EEG pretraining configuration: "
                  + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in listed.items()))
        from sleep_ubm.datasets import check_neuralbench_split

        print(f"NeuralBench split of HMC rebuilt here: {check_neuralbench_split()}")
    print("\nUBM check passed." if status == 0 else "\nUBM check FAILED: paste this output.")
    return status
