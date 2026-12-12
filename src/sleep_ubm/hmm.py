"""Hidden Markov model smoothing of per-epoch stage probabilities.

Sleep stages follow each other in typical ways (W -> N1 -> N2 -> N3, N2 <-> REM ...). The
transition matrix and the first-epoch distribution are estimated from the training hypnograms
(with add-one smoothing); the classifier's class-balanced probabilities act as emission
likelihoods, and the forward-backward algorithm gives smoothed posterior probabilities.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from sleep_ubm.constants import N_STAGES


def fit_transitions(sequences: Iterable[np.ndarray], n_states: int = N_STAGES,
                    pseudocount: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Initial-state distribution and row-stochastic transition matrix from label sequences.

    Unscored epochs (negative labels) interrupt the sequence: no transition is counted across.
    """
    start = np.full(n_states, pseudocount, dtype=np.float64)
    trans = np.full((n_states, n_states), pseudocount, dtype=np.float64)
    for seq in sequences:
        y = np.asarray(seq, dtype=np.int64)
        scored = y[y >= 0]
        if len(scored):
            start[scored[0]] += 1
        a, b = y[:-1], y[1:]
        ok = (a >= 0) & (b >= 0)
        np.add.at(trans, (a[ok], b[ok]), 1.0)
    return start / start.sum(), trans / trans.sum(axis=1, keepdims=True)


def forward_backward(likelihood: np.ndarray, start: np.ndarray,
                     trans: np.ndarray) -> np.ndarray:
    """Posterior state probabilities (T, S) given emission likelihoods (T, S)."""
    lik = np.clip(np.asarray(likelihood, dtype=np.float64), 1e-8, None)
    n, s = lik.shape
    alpha = np.empty((n, s))
    scale = np.empty(n)
    a = start * lik[0]
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ trans) * lik[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    beta = np.ones((n, s))
    for t in range(n - 2, -1, -1):
        beta[t] = trans @ (lik[t + 1] * beta[t + 1]) / scale[t + 1]
    post = alpha * beta
    return post / post.sum(axis=1, keepdims=True)
