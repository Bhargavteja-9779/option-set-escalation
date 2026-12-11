"""Statistical tests used in the paper."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    m, sd = x.mean(), x.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf((1 + conf) / 2, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return float(m), float(sd), float(m - h), float(m + h)


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    """CI for mean(a) - mean(b) over paired items (e.g. per-item correctness)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mcnemar_exact(correct_a, correct_b):
    """Exact (binomial) McNemar test on paired binary outcomes."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(n01, n, 0.5).pvalue)
    return {"a_only": n01, "b_only": n10, "p": p}


def wilcoxon(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    if np.allclose(d, 0):
        return {"stat": 0.0, "p": 1.0, "n": len(d)}
    r = stats.wilcoxon(x, y, zero_method="wilcox")
    return {"stat": float(r.statistic), "p": float(r.pvalue), "n": int(len(d))}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    adj, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
    return adj


def cliffs_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))
