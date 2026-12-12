"""Sleep-staging models: feature assembly, classifier and optional sequence smoothing."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sleep_ubm.constants import N_STAGES
from sleep_ubm.features import channel_mean, robust_standardize, stack_context
from sleep_ubm.hmm import fit_transitions, forward_backward
from sleep_ubm.specs import ModelSpec


@dataclass
class NightData:
    """Everything the models need about one night (evaluated epochs only)."""

    night_id: str
    subject: str
    y: np.ndarray  # (n,) int8, -1 = not scored
    blocks: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.y)

    def block(self, name: str) -> np.ndarray:
        if name in self.blocks:
            return self.blocks[name]
        if name == "eeg_avg" and "eeg" in self.blocks:
            return channel_mean(self.blocks["eeg"])
        raise KeyError(f"night {self.night_id} has no '{name}' features")


class SleepModel:
    """One configurable pipeline: per-night normalisation -> scaling (and PCA for the UBM
    block of context models) -> +/- k neighbouring epochs -> classifier -> optional HMM."""

    def __init__(self, spec: ModelSpec, *, context: int = 2, per_night_norm: bool = True,
                 pca_components: int = 128, C: float = 0.1, hgb_max_iter: int = 300,
                 seed: int = 0) -> None:
        self.spec = spec
        self.context = context if spec.context else 0
        self.per_night_norm = per_night_norm
        self.pca_components = pca_components
        self.C = C
        self.hgb_max_iter = hgb_max_iter
        self.seed = seed

    def _blocks(self, night: NightData) -> list[np.ndarray]:
        out = []
        for name in self.spec.blocks:
            x = np.asarray(night.block(name), dtype=np.float32)
            out.append(robust_standardize(x) if self.per_night_norm else x)
        return out

    def _assemble(self, blocks: list[np.ndarray]) -> np.ndarray:
        parts = [t.transform(b).astype(np.float32) for t, b in zip(self.transforms_, blocks,
                                                                     strict=True)]
        return stack_context(np.concatenate(parts, axis=1), self.context)

    def _classifier(self, y: np.ndarray):
        if self.spec.classifier == "lr":
            return LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        # Early stopping holds out a stratified 10 % of the epochs, which needs a few epochs
        # of every stage; very small training sets (e.g. one-night label-efficiency fits)
        # train for the fixed number of iterations instead.
        counts = np.bincount(y)
        early = bool(counts[counts > 0].min() >= 20)
        return HistGradientBoostingClassifier(
            max_iter=self.hgb_max_iter, learning_rate=0.1, max_leaf_nodes=31,
            l2_regularization=1.0, class_weight="balanced", early_stopping=early,
            validation_fraction=0.1, n_iter_no_change=20, random_state=self.seed)

    def fit(self, nights: list[NightData]) -> SleepModel:
        prepared = [self._blocks(n) for n in nights]
        self.transforms_ = []
        for i, name in enumerate(self.spec.blocks):
            stacked = np.concatenate([p[i] for p in prepared])
            steps = [StandardScaler()]
            if name == "ubm" and self.spec.context and stacked.shape[1] > self.pca_components:
                steps.append(PCA(n_components=self.pca_components, random_state=self.seed))
            self.transforms_.append(make_pipeline(*steps).fit(stacked))
        x = np.concatenate([self._assemble(p)[n.y >= 0] for p, n in zip(prepared, nights,
                                                                          strict=True)])
        y = np.concatenate([n.y[n.y >= 0] for n in nights]).astype(np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.clf_ = self._classifier(y).fit(x, y)
        self.start_, self.trans_ = fit_transitions([n.y for n in nights])
        return self

    def predict_proba(self, night: NightData, smooth: bool = True) -> np.ndarray:
        """Stage probabilities (n_epochs, 5); HMM-smoothed if the model uses the HMM."""
        x = self._assemble(self._blocks(night))
        proba = np.zeros((len(x), N_STAGES))
        proba[:, self.clf_.classes_] = self.clf_.predict_proba(x)
        if self.spec.hmm and smooth:
            # Class-balanced training makes the probabilities proportional to the likelihoods.
            proba = forward_backward(proba + 1e-6, self.start_, self.trans_)
        return proba
