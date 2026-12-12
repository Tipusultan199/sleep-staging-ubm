"""The compared models: which features each one reads and how it classifies them.

Feature blocks:

* ``eeg``, ``eog``, ``emg``: 19 spectral and time-domain features per channel and 30-s epoch.
* ``eeg_avg``: the ``eeg`` features averaged over EEG channels (montage-independent).
* ``ubm``: the Universal Brain Model embedding of the epoch (mean of its tokens).

``context`` models also see the two epochs before and after (the UBM block is reduced to 128
principal components first), and ``hmm`` models smooth the sequence of predictions with a
hidden Markov model of stage transitions learned from the training hypnograms.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    blocks: tuple[str, ...]
    classifier: str  # "lr" (multinomial logistic regression) or "hgb" (gradient boosting)
    context: bool
    hmm: bool
    family: str  # "ubm" or "bp" (band powers)
    inputs: str


MODEL_SPECS: dict[str, ModelSpec] = {spec.name: spec for spec in (
    ModelSpec("bp_lr", "Band powers · linear", ("eeg",), "lr", False, False, "bp", "EEG"),
    ModelSpec("ubm_lr", "UBM · linear probe", ("ubm",), "lr", False, False, "ubm", "EEG"),
    ModelSpec("bp_seq", "Band powers · context + HMM", ("eeg",), "hgb", True, True, "bp", "EEG"),
    ModelSpec("ubm_seq", "UBM · context + HMM", ("ubm",), "lr", True, True, "ubm", "EEG"),
    ModelSpec("bp_psg_seq", "Band powers + EOG/EMG · context + HMM", ("eeg", "eog", "emg"),
              "hgb", True, True, "bp", "EEG + EOG + EMG"),
    ModelSpec("ubm_psg_seq", "UBM + EOG/EMG · context + HMM", ("ubm", "eog", "emg"),
              "lr", True, True, "ubm", "EEG + EOG + EMG"),
    ModelSpec("bp_avg_lr", "Band powers (channel mean) · linear", ("eeg_avg",), "lr", False,
              False, "bp", "EEG"),
    ModelSpec("bp_avg_seq", "Band powers (channel mean) · context + HMM", ("eeg_avg",), "hgb",
              True, True, "bp", "EEG"),
)}

YASA = "yasa"
YASA_LABEL = "YASA · pre-trained, not re-trained"
YASA_INPUTS = "EEG + EOG + EMG"

# Planned paired comparisons (per-night Cohen's kappa), Holm-corrected together.
COMPARISONS = (
    ("ubm_lr", "bp_lr"),
    ("ubm_seq", "bp_seq"),
    ("ubm_psg_seq", "bp_psg_seq"),
    ("ubm_psg_seq", "ubm_seq"),
    ("ubm_psg_seq", YASA),
)

# The same question on Sleep-EDF, which the model's pretraining configuration does not list:
# UBM vs band powers with the same read-out (Holm-corrected together).
EXTERNAL_COMPARISONS = (
    ("ubm_lr", "bp_avg_lr"),
    ("ubm_seq", "bp_avg_seq"),
)


def selection_source(name: str) -> str:
    """The benchmark model whose chosen C an external model reuses: the channel-mean
    band-power models take the C chosen for their per-channel counterparts on HMC."""
    return name.replace("bp_avg_", "bp_", 1) if name.startswith("bp_avg_") else name


def is_trainable(name: str) -> bool:
    return name in MODEL_SPECS


def model_label(name: str) -> str:
    if name.endswith("_nohmm") and name[:-6] in MODEL_SPECS:
        return MODEL_SPECS[name[:-6]].label.replace(" + HMM", "") + " (no HMM)"
    if name == YASA:
        return YASA_LABEL
    return MODEL_SPECS[name].label if name in MODEL_SPECS else name


def model_inputs(name: str) -> str:
    base = name[:-6] if name.endswith("_nohmm") else name
    if base == YASA:
        return YASA_INPUTS
    return MODEL_SPECS[base].inputs if base in MODEL_SPECS else ""


def model_family(name: str) -> str:
    base = name[:-6] if name.endswith("_nohmm") else name
    if base == YASA:
        return "yasa"
    return MODEL_SPECS[base].family if base in MODEL_SPECS else ""
