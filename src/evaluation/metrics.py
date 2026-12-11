"""Decision-quality, calibration and selective-prediction metrics.

Conventions: `correct` is a boolean per item; for an OOS item, ANY accepted option is incorrect.
`conf` is the acceptance score of the selected option (higher = more willing to accept).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def softmax(z: np.ndarray, T: float | np.ndarray = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width bins (Guo et al., 2017)."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def brier_top(conf, correct) -> float:
    return float(np.mean((conf - correct.astype(float)) ** 2))


def aurc(conf, correct) -> float:
    """Area under the risk-coverage curve (Geifman et al., 2019); lower is better."""
    order = np.argsort(-conf, kind="stable")
    err = 1.0 - correct[order].astype(float)
    risks = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(risks.mean())


def selective(conf, correct, tau: float) -> dict:
    acc = conf >= tau
    cov = float(acc.mean())
    risk = float((~correct[acc]).mean()) if acc.any() else float("nan")  # undefined when all escalated
    return {"coverage": cov, "risk": risk, "n_accepted": int(acc.sum())}


def fit_threshold(conf, correct, eps: float) -> float:
    """Smallest tau (max coverage) such that selective risk on this (validation) data <= eps.

    Returns +inf if no non-empty accepted set reaches the target (everything escalated).
    """
    order = np.argsort(-conf, kind="stable")
    c = conf[order]
    err = 1.0 - correct[order].astype(float)
    risks = np.cumsum(err) / np.arange(1, len(err) + 1)
    # only cut between distinct confidence values
    valid = np.r_[c[1:] < c[:-1], True]
    ok = np.where((risks <= eps) & valid)[0]
    if len(ok) == 0:
        return float("inf")
    return float(c[ok.max()])


def oos_auroc(conf, is_oos) -> float:
    """AUROC of the acceptance score for separating in-scope (positive) from OOS inputs."""
    if is_oos.sum() == 0 or (~is_oos).sum() == 0:
        return float("nan")
    return float(roc_auc_score((~is_oos).astype(int), conf))


def decision_metrics(pred, conf, y, n_bins=15) -> dict:
    """pred: selected label index; y: gold (-1 = OOS)."""
    is_oos = y < 0
    correct = (pred == y) & ~is_oos
    ins = ~is_oos
    out = {
        "acc_in_scope": float(correct[ins].mean()) if ins.any() else float("nan"),
        "macro_f1_in_scope": float(f1_score(y[ins], pred[ins], average="macro")) if ins.any() else float("nan"),
        "ece": ece(conf, correct, n_bins),
        "ece_in_scope": ece(conf[ins], correct[ins], n_bins),
        "brier": brier_top(conf, correct),
        "aurc": aurc(conf, correct),
        "mean_conf": float(conf.mean()),
        "mean_conf_oos": float(conf[is_oos].mean()) if is_oos.any() else float("nan"),
        "oos_auroc": oos_auroc(conf, is_oos),
    }
    return out
