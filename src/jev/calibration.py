"""Post-hoc calibration maps for Choice (softmax) and Noul (sigmoid) acceptance scores.

- temperature_scaling: single T fitted by NLL on in-scope validation items at the full set (Guo et al., 2017).
- k_aware_temperature: T(K) = exp(a + b log K), fitted by NLL on validation option sets
  sampled at several K. This is the strongest Choice-side remedy we consider for decision-space
  size shift; it is a baseline for the Noul-acceptance hypothesis, not a claimed contribution.
- platt: sigmoid(a * t + b) on the selected option's Noul logit, fitted at the full set.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.evaluation.option_sets import restrict, sample_option_sets


def _nll_softmax(logits, gold_pos, T):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    return float(np.mean(lse - z[np.arange(len(z)), gold_pos]))


def temperature_scaling(S_val, y_val) -> float:
    m = y_val >= 0
    S, g = S_val[m], y_val[m]
    res = minimize(lambda lt: _nll_softmax(S, g, np.exp(lt[0])), x0=[0.0], method="Nelder-Mead")
    return float(np.exp(res.x[0]))


def k_aware_temperature(S_val, y_val, K_grid, seed=777):
    m = y_val >= 0
    S, y = S_val[m], y_val[m]
    N = S.shape[1]
    packs = []
    for K in K_grid:
        sets = sample_option_sets(y, N, K, "random", seed=seed)
        sub = restrict(S, sets)
        gold = (sets == y[:, None]).argmax(1)
        packs.append((min(K, N), sub, gold))

    def f(p):
        a, b = p
        return float(np.mean([_nll_softmax(sub, gold, np.exp(a + b * np.log(K))) for K, sub, gold in packs]))

    res = minimize(f, x0=[0.0, 0.0], method="Nelder-Mead")
    a, b = res.x
    return float(a), float(b)


def T_of_K(ab, K):
    a, b = ab
    return float(np.exp(a + b * np.log(K)))


def platt(t_sel, correct):
    """Fit q = sigmoid(a t + b) by logistic NLL (1-D logistic regression)."""
    y = correct.astype(float)

    def f(p):
        z = p[0] * t_sel + p[1]
        return float(np.mean(np.logaddexp(0, z) - y * z))

    res = minimize(f, x0=[1.0, 0.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])
