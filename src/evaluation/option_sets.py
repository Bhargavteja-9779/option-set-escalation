"""Evaluation-time option-set (decision-space) sampling shared by all methods."""
from __future__ import annotations

import numpy as np

from src.utils import EVAL_SAMPLING_SEED


def sample_option_sets(y: np.ndarray, n_labels: int, K: int, regime: str = "random",
                       label_sim: np.ndarray | None = None, seed: int = EVAL_SAMPLING_SEED) -> np.ndarray:
    """Return an (n, K) int array of option indices. Column order is shuffled.

    y: gold index per item, -1 for out-of-scope (no gold in the set).
    regime: 'random' (uniform distractors) or 'hard' (K-1 most similar labels to the gold one).
    """
    K = min(K, n_labels)
    rng = np.random.default_rng([seed, K, 0 if regime == "random" else 1])
    n = len(y)
    sets = np.empty((n, K), dtype=np.int64)
    for i in range(n):
        g = y[i]
        if g < 0:
            opts = rng.choice(n_labels, size=K, replace=False)
        elif regime == "random":
            others = rng.choice(n_labels - 1, size=K - 1, replace=False)
            others = others + (others >= g)  # skip gold
            opts = np.concatenate([[g], others])
        elif regime == "hard":
            assert label_sim is not None
            order = np.argsort(-label_sim[g])
            order = order[order != g][: K - 1]
            opts = np.concatenate([[g], order])
        else:
            raise ValueError(regime)
        rng.shuffle(opts)
        sets[i] = opts
    return sets


def restrict(scores: np.ndarray, sets: np.ndarray) -> np.ndarray:
    """Gather per-item scores for the option set: (n, N) -> (n, K)."""
    return np.take_along_axis(scores, sets, axis=1)
