"""Typed run configuration, loaded from a YAML file.

Every run is fully described by one YAML file in ``configs/`` plus optional ``--set key=value``
overrides on the command line. Unknown keys are rejected so that a typo cannot silently fall
back to a default value.
"""

from __future__ import annotations

import copy
import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sleep_ubm.specs import MODEL_SPECS, YASA

STAGES = ("features", "embed", "yasa", "benchmark", "replication", "label_efficiency",
          "robustness", "external", "report")
VALID_SOURCES = ("hmc", "synthetic")
VALID_EXTERNAL = ("sleepedf", "synthetic")
VALID_BACKENDS = ("universal_brain", "stub")
VALID_DEVICES = ("auto", "cpu", "cuda")
VALID_FAULTS = ("flat", "noise", "drop")


@dataclass
class SyntheticConfig:
    """Synthetic recordings written in the real file formats (smoke tests and CI)."""

    n_nights: int = 12
    epochs_per_night: int = 120
    sfreq: float = 128.0
    seed: int = 0


@dataclass
class DataConfig:
    """Main dataset (HMC) and where downloads and caches live."""

    source: str = "hmc"
    root: str = "data"
    max_nights: int | None = None
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class UBMConfig:
    """The Universal Brain Model (or a stand-in with the same interface for tests)."""

    enabled: bool = True
    backend: str = "universal_brain"
    model: str = "base"
    revision: str | None = None
    device: str = "auto"
    sfreq: float = 200.0
    window_sec: float = 8.0
    windows_per_epoch: int = 4
    batch_size: int = 256
    processor_chunk: int = 2048


@dataclass
class FeatureConfig:
    """Band-power features and the temporal context given to sequence models."""

    sfreq: float = 100.0
    per_night_norm: bool = True
    context: int = 2


@dataclass
class CVConfig:
    """Outer cross-validation over nights and the inner hold-out for hyper-parameters."""

    n_splits: int = 5
    inner_holdout: float = 0.2
    logistic_C: list[float] = field(default_factory=lambda: [0.01, 0.1, 1.0])
    pca_components: int = 128
    hgb_max_iter: int = 300
    n_bootstrap: int = 2000


@dataclass
class YasaConfig:
    """YASA, an established open-source sleep stager, used as a reference without re-training."""

    enabled: bool = True


@dataclass
class ReplicationConfig:
    """The published comparison on its own nights: NeuralBench's split of the HMC participants
    (by participant ID; 20 % test, 20 % validation, random state 33), whose 31 test nights are
    those on which the Universal Brain Model's authors report sleep staging."""

    enabled: bool = True
    test_ratio: float = 0.2
    valid_ratio: float = 0.2
    seed: int = 33


@dataclass
class LabelEfficiencyConfig:
    """Performance as a function of the number of labelled training nights."""

    enabled: bool = True
    sizes: list[int] = field(default_factory=lambda: [1, 2, 5, 10, 20, 50])
    repeats: int = 3
    models: list[str] = field(default_factory=lambda: ["bp_seq", "ubm_seq"])


@dataclass
class RobustnessConfig:
    """Simulated electrode faults on one EEG channel of held-out nights."""

    enabled: bool = True
    n_nights: int = 40
    faults: list[str] = field(default_factory=lambda: list(VALID_FAULTS))
    noise_scale: float = 3.0
    models: list[str] = field(default_factory=lambda: ["bp_lr", "ubm_lr", "bp_seq", "ubm_seq"])


@dataclass
class ExternalConfig:
    """External validation on Sleep-EDF (different hospital, montage, era and age range)."""

    enabled: bool = True
    source: str = "sleepedf"
    max_nights: int | None = None
    margin_min: float = 30.0
    n_splits: int = 5
    models: list[str] = field(default_factory=lambda: ["bp_avg_lr", "ubm_lr", "bp_avg_seq",
                                                       "ubm_seq"])
    # Learning curves within Sleep-EDF (sizes and repeats from label_efficiency); [] = skip.
    label_efficiency_models: list[str] = field(default_factory=lambda: ["bp_avg_seq",
                                                                        "ubm_seq"])
    synthetic: SyntheticConfig = field(default_factory=lambda: SyntheticConfig(
        n_nights=8, epochs_per_night=100, sfreq=100.0, seed=1))


@dataclass
class RunConfig:
    """Complete description of one run."""

    name: str = "default"
    seed: int = 42
    n_jobs: int = -1
    output_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    ubm: UBMConfig = field(default_factory=UBMConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    models: list[str] = field(default_factory=lambda: [
        "bp_lr", "ubm_lr", "bp_seq", "ubm_seq", "bp_psg_seq", "ubm_psg_seq", YASA])
    yasa: YasaConfig = field(default_factory=YasaConfig)
    replication: ReplicationConfig = field(default_factory=ReplicationConfig)
    label_efficiency: LabelEfficiencyConfig = field(default_factory=LabelEfficiencyConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    external: ExternalConfig = field(default_factory=ExternalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    @property
    def trained_models(self) -> list[str]:
        return [m for m in self.models if m in MODEL_SPECS]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, values: dict[str, Any] | None, where: str) -> Any:
    """Instantiate a (nested) dataclass from a dict, rejecting unknown keys."""
    values = dict(values or {})
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{where}': {', '.join(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in values:
            continue
        value = values[f.name]
        if dataclasses.is_dataclass(hints[f.name]):
            value = _build(hints[f.name], value, f"{where}.{f.name}")
        kwargs[f.name] = value
    return cls(**kwargs)


def _check_subset(values: list[str], allowed: typing.Iterable[str], where: str,
                  allow_empty: bool = False) -> None:
    allowed = list(allowed)
    if not values and not allow_empty:
        raise ValueError(f"'{where}' must not be empty")
    bad = [v for v in values if v not in allowed]
    if bad:
        raise ValueError(f"Invalid value(s) in '{where}': {bad}; allowed: {allowed}")
    if len(set(values)) != len(values):
        raise ValueError(f"'{where}' contains duplicates")


def validate(cfg: RunConfig) -> RunConfig:
    """Check values and coerce numbers (PyYAML reads ``1e-2`` as a string)."""
    if cfg.data.source not in VALID_SOURCES:
        raise ValueError(f"data.source must be one of {VALID_SOURCES}, got {cfg.data.source!r}")
    if cfg.data.max_nights is not None and int(cfg.data.max_nights) < 4:
        raise ValueError("data.max_nights must be at least 4 (or null for all nights)")
    ubm = cfg.ubm
    if ubm.backend not in VALID_BACKENDS:
        raise ValueError(f"ubm.backend must be one of {VALID_BACKENDS}")
    if ubm.device not in VALID_DEVICES:
        raise ValueError(f"ubm.device must be one of {VALID_DEVICES}")
    ubm.window_sec = float(ubm.window_sec)
    ubm.sfreq = float(ubm.sfreq)
    if not 0 < ubm.window_sec <= 30 or ubm.windows_per_epoch < 1:
        raise ValueError("ubm.window_sec must be in (0, 30] and ubm.windows_per_epoch >= 1")
    if ubm.batch_size < 1 or ubm.processor_chunk < 1:
        raise ValueError("ubm.batch_size and ubm.processor_chunk must be >= 1")

    _check_subset(cfg.models, [*MODEL_SPECS, YASA], "models")
    ubm_models = [m for m in cfg.models if MODEL_SPECS.get(m) and MODEL_SPECS[m].family == "ubm"]
    if ubm_models and not ubm.enabled:
        raise ValueError(f"ubm.enabled is false but models {ubm_models} need the embeddings")
    if not cfg.trained_models:
        raise ValueError("'models' must contain at least one trained model")
    if cfg.features.context < 0:
        raise ValueError("features.context must be >= 0")
    cfg.features.sfreq = float(cfg.features.sfreq)
    if cfg.features.sfreq < 90:
        raise ValueError("features.sfreq must be >= 90 Hz (bands go up to 45 Hz)")

    cv = cfg.cv
    if cv.n_splits < 2:
        raise ValueError("cv.n_splits must be >= 2")
    cv.inner_holdout = float(cv.inner_holdout)
    if not 0 < cv.inner_holdout < 1:
        raise ValueError("cv.inner_holdout must be between 0 and 1")
    cv.logistic_C = [float(c) for c in cv.logistic_C]
    if not cv.logistic_C or min(cv.logistic_C) <= 0:
        raise ValueError("cv.logistic_C must be a non-empty list of positive numbers")
    if cv.pca_components < 2 or cv.hgb_max_iter < 10 or cv.n_bootstrap < 10:
        raise ValueError("cv.pca_components >= 2, cv.hgb_max_iter >= 10, cv.n_bootstrap >= 10")

    rep = cfg.replication
    rep.test_ratio, rep.valid_ratio = float(rep.test_ratio), float(rep.valid_ratio)
    if not (0 < rep.test_ratio < 1 and 0 < rep.valid_ratio < 1
            and rep.test_ratio + rep.valid_ratio < 1):
        raise ValueError("replication.test_ratio and valid_ratio must be in (0, 1), sum < 1")

    le = cfg.label_efficiency
    _check_subset(le.models, cfg.trained_models, "label_efficiency.models", allow_empty=True)
    le.sizes = sorted({int(s) for s in le.sizes})
    if (le.sizes and le.sizes[0] < 1) or le.repeats < 1:
        raise ValueError("label_efficiency.sizes must be >= 1 and repeats >= 1")

    rob = cfg.robustness
    _check_subset(rob.models, cfg.trained_models, "robustness.models", allow_empty=True)
    _check_subset(rob.faults, VALID_FAULTS, "robustness.faults", allow_empty=True)
    rob.noise_scale = float(rob.noise_scale)
    if rob.n_nights < 1 or rob.noise_scale <= 0:
        raise ValueError("robustness.n_nights must be >= 1 and noise_scale > 0")

    ext = cfg.external
    if ext.source not in VALID_EXTERNAL:
        raise ValueError(f"external.source must be one of {VALID_EXTERNAL}")
    _check_subset(ext.models, list(MODEL_SPECS), "external.models", allow_empty=True)
    bad = [m for m in ext.models if MODEL_SPECS[m].blocks != ("eeg_avg",)
           and MODEL_SPECS[m].blocks != ("ubm",)]
    if bad:
        raise ValueError(f"external.models must read only montage-independent EEG features "
                         f"(eeg_avg or ubm); not {bad}")
    if not ubm.enabled and any(MODEL_SPECS[m].family == "ubm" for m in ext.models):
        raise ValueError("external.models contains UBM models but ubm.enabled is false")
    _check_subset(ext.label_efficiency_models, ext.models, "external.label_efficiency_models",
                  allow_empty=True)
    ext.margin_min = float(ext.margin_min)
    if ext.n_splits < 2:
        raise ValueError("external.n_splits must be >= 2")
    return cfg


def apply_overrides(raw: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides (values are parsed as YAML)."""
    raw = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ValueError(f"--set has an empty key: {item!r}")
        node = raw
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"--set {key}: '{part}' is not a section")
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> RunConfig:
    """Read and validate a YAML configuration file."""
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the top level of the config must be a mapping")
    return validate(_build(RunConfig, apply_overrides(raw, overrides), "config"))
