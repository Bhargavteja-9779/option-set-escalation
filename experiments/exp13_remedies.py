"""Experiment 13 (not pre-registered): do standard remedies repair threshold transfer
under decision-space-size shift?

Threshold rules (all fitted on the VALIDATION split only, risk target eps = 0.05):
  emp@N    empirical threshold fitted at the full set K_cal = N          (the paper's main protocol)
  emp@4    empirical threshold fitted at K_cal = 4                      (the paper's upward protocol)
  ltt@N    distribution-free risk-controlled threshold at K_cal = N    (Learn-then-Test: Clopper-Pearson
           p-values over a grid of 100 candidate thresholds, Bonferroni, delta = 0.10)
  ltt@4    as ltt@N, fitted at K_cal = 4
  emp@K    K-matched empirical threshold: fitted on validation option sets of the SAME size as deployment
  ltt@K    K-matched risk-controlled threshold
The K-matched rules exploit the fact that K is known at request time; a deployment stores one threshold per
K (or per K bin).

Data use (so that the LTT guarantee is valid): the validation split is divided once, unstratified, at random
(seed 13), into half A and half B. Calibrators (temperature, K-aware temperature, Platt) and the LTT candidate
grid are fitted on half A only; every threshold (empirical and LTT) is fitted on half B only. Test data are never
used. Output: results/remedies.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation.metrics import fit_threshold, selective  # noqa: E402
from src.evaluation.option_sets import restrict  # noqa: E402
from src.utils import RESULTS, get_logger  # noqa: E402

EPS, DELTA, GRID = 0.05, 0.10, 100
SIGNALS = ("choice_ts", "choice_kts", "maxlogit", "noul_platt")


def ltt_threshold(conf, correct, eps=EPS, delta=DELTA, m=GRID, cands=None):
    """Smallest candidate threshold whose exact binomial-tail p-value for H0: risk >= eps is <= delta/m.

    `cands` must not depend on (conf, correct); by default (unit tests only) they are quantiles of conf.
    Bonferroni over the m candidates makes the family-wise error <= delta, so with probability >= 1 - delta
    the selected threshold has true selective risk <= eps on data exchangeable with the calibration data
    (Angelopoulos et al., Learn then Test). If no candidate rejects, +inf is returned (abstain on everything).
    """
    if cands is None:
        cands = np.unique(np.quantile(conf, np.linspace(0.0, 0.99, m)))
    best = float("inf")
    for tau in cands:
        acc = conf >= tau
        n = int(acc.sum())
        if n == 0:
            continue
        e = int((~correct[acc]).sum())
        p = binom.cdf(e, n, eps)  # P(X <= e | risk = eps): small => risk < eps
        if p <= delta / m:
            best = min(best, float(tau))
    return best


def val_signals(b, key, N, K, cal):
    yv = b["y_val"]
    sets = ks.option_sets(key, yv, N, K, "random")
    S = restrict(b["S_val"], sets)
    T = restrict(b["T_val"], sets) if "T_val" in b else None
    pred, sig = ks.signals_for(b, S, T, sets, K, cal)
    return sig, (pred == yv) & (yv >= 0)


def split_val(b, seed=13):
    n = len(b["y_val"])
    perm = np.random.default_rng(seed).permutation(n)
    halves = []
    for idx in (np.sort(perm[: n // 2]), np.sort(perm[n // 2:])):
        h = dict(b)
        for k in ("S_val", "T_val", "y_val"):
            if k in b:
                h[k] = b[k][idx]
        halves.append(h)
    return halves


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    q = "_quick" if common.MODE["quick"] else ""
    log = get_logger("exp13")
    rows = []
    for d in ["clinc150", "banking77", "hwu64", "metatool"]:
        ds, F, L = get_data(d)
        y = ds["splits"]["test"]["y"]
        pools = {"all": None}
        if (y < 0).any():
            yv0 = ds["splits"]["val"]["y"]
            pools = {"matched": matched_mask(y, int(round((yv0 < 0).mean() / (1 - (yv0 < 0).mean()) * (y >= 0).sum()))),
                     "oos_heavy": None}
        for m in ["bpdl", "feat_lr"]:
            for s in seeds_for(m):
                b = load_bundle(m, d, s)
                N = b["S_test"].shape[1]
                grid = sorted({min(k, N) for k in K_GRIDS[d]})
                bA, bB = split_val(b)
                cal = ks.fit_calibrators(bA, grid)  # calibrators: half A only
                taus = {}
                for Kc in grid:
                    sigA, _ = val_signals(bA, f"{d}_valA", N, Kc, cal)
                    sig, corr = val_signals(bB, f"{d}_valB", N, Kc, cal)
                    for name in SIGNALS:
                        if name in sig:
                            cands = np.unique(np.quantile(sigA[name], np.linspace(0.0, 0.99, GRID)))  # grid: half A
                            taus[("emp", Kc, name)] = fit_threshold(sig[name], corr, EPS)
                            taus[("ltt", Kc, name)] = ltt_threshold(sig[name], corr, cands=cands)
                for pool, mask in pools.items():
                    msk = np.ones(len(y), bool) if mask is None else mask
                    for K in grid:
                        sets = ks.option_sets(f"{d}_test_random", y, N, K, "random")[msk]
                        yy = y[msk]
                        S = restrict(b["S_test"][msk], sets)
                        T = restrict(b["T_test"][msk], sets) if "T_test" in b else None
                        pred, sig = ks.signals_for(b, S, T, sets, K, cal)
                        corr = (pred == yy) & (yy >= 0)
                        for name in SIGNALS:
                            if name not in sig:
                                continue
                            for rule, key in [("emp@N", ("emp", N)), ("emp@4", ("emp", 4)), ("ltt@N", ("ltt", N)),
                                              ("ltt@4", ("ltt", 4)), ("emp@K", ("emp", K)), ("ltt@K", ("ltt", K))]:
                                tau = taus[(key[0], key[1], name)]
                                sel = selective(sig[name], corr, tau)
                                rows.append({"dataset": d, "method": m, "seed": s, "pool": pool, "K": K, "signal": name,
                                             "rule": rule, "tau": tau, **sel,
                                             "violation": 0.0 if np.isnan(sel["risk"]) else max(0.0, sel["risk"] - EPS)})
                log.info(f"{d} {m} seed {s} done")
    pd.DataFrame(rows).to_csv(RESULTS / f"remedies{q}.csv", index=False)
    log.info("written")
