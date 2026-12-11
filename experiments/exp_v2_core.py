"""Revision protocol v2 -- core decision analysis on models retrained with a clean calibration split.

Data use (fixed before running):
  train           -> model fitting
  validation  A   -> early stopping, hyperparameters, calibrators (TS, K-aware TS, Platt), LTT candidate grid
  validation  B   -> ("cal") threshold fitting only; never seen by training, model selection or calibrators
  test            -> evaluation only
Validation A/B is a stratified 50/50 split by label (OOS is its own stratum), seed 13 (common.split_validation).

For every dataset, method, seed, test pool, deployment K and acceptance signal, the script evaluates these
threshold rules (risk target eps = 0.05 unless stated):
  emp@N, emp@4, emp@K           empirical threshold fitted on B at K_cal = N, 4 or the deployment K
  ltt@N, ltt@4, ltt@K           Learn-then-Test with FIXED-SEQUENCE testing (delta = 0.10): candidates are
                                quantiles of the half-A score, tested on B from strict to lenient with an exact
                                binomial tail p-value for H0: risk >= eps; stop at the first non-rejection
  lttbonf@K                     as ltt@K but Bonferroni over the same candidates (sensitivity analysis)
  cost@N, cost@K (per rho)      threshold minimising rho * P(accept & wrong) + P(escalate) on B
  ltteps@K (per rho)            K-matched fixed-sequence LTT with the cost-consistent target eps = 1/rho
Per cell it records counts needed for the human-review analysis (escalated decisions that the model had right,
escalated out-of-scope requests, accepted out-of-scope requests) and 300 item-bootstrap draws of realised risk,
coverage and per-request cost (multinomial resampling of test items).
Outputs: results/core_v2.csv, results/core_v2_boot.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask, method_opts  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation.metrics import fit_threshold  # noqa: E402
from src.evaluation.option_sets import restrict  # noqa: E402
from src.utils import RESULTS, SEEDS, get_logger  # noqa: E402

EPS, DELTA, NBOOT = 0.05, 0.10, 300
RHOS = [2, 5, 10, 20, 50, 100]
SIGNALS = ("choice_ts", "choice_kts", "maxlogit", "noul_platt")
METHODS = {"bpdl": SEEDS, "feat_lr": [0], "feat_ovr": [0], "tfidf_lr": [0]}


def candidates(scoreA, n_cal, min_accept=60):
    """Fixed candidate list (strict -> lenient) from half-A quantiles; the strictest candidate is expected
    to accept about `min_accept` calibration items, so the first test has power. Independent of B labels."""
    top = max(0.0, 1.0 - min_accept / max(n_cal, 1))
    levels = np.linspace(min(top, 0.99), 0.0, 100)
    return np.unique(np.quantile(scoreA, levels))[::-1]


def binom_p(conf, correct, tau, eps):
    acc = conf >= tau
    n = int(acc.sum())
    if n == 0:
        return 1.0
    e = int((~correct[acc]).sum())
    return float(binom.cdf(e, n, eps))


def ltt_fixed_sequence(conf, correct, cands, eps=EPS, delta=DELTA):
    best = float("inf")
    for tau in cands:  # strict -> lenient
        if binom_p(conf, correct, tau, eps) <= delta:
            best = float(tau)
        else:
            break
    return best


def ltt_bonferroni(conf, correct, cands, eps=EPS, delta=DELTA):
    ok = [float(t) for t in cands if binom_p(conf, correct, t, eps) <= delta / len(cands)]
    return min(ok) if ok else float("inf")


def cost_threshold(conf, correct, rho):
    order = np.argsort(-conf, kind="stable")
    c = conf[order]
    wrong = np.cumsum(~correct[order])
    n = len(c)
    k = np.arange(1, n + 1)
    tot = rho * wrong + (n - k)
    valid = np.r_[c[1:] < c[:-1], True]
    tot = np.where(valid, tot, np.inf)
    best = int(np.argmin(tot))
    return float(c[best]) if tot[best] < n else float("inf")


def split_signals(b, split, key, N, K, cal):
    y = b[f"y_{split}"]
    sets = ks.option_sets(key, y, N, K, "random")
    S = restrict(b[f"S_{split}"], sets)
    T = restrict(b[f"T_{split}"], sets) if f"T_{split}" in b else None
    pred, sig = ks.signals_for(b, S, T, sets, K, cal)
    return sig, (pred == y) & (y >= 0)


def cell(conf, correct, is_oos, tau, rng, rho=None):
    acc = conf >= tau
    n = len(conf)
    aw = acc & ~correct
    ar = acc & correct
    es = ~acc
    res = {"n": n, "n_acc": int(acc.sum()), "n_acc_wrong": int(aw.sum()),
           "n_esc": int(es.sum()), "n_esc_model_correct": int((es & correct).sum()),
           "n_esc_oos": int((es & is_oos).sum()), "n_acc_oos": int((acc & is_oos).sum()), "n_oos": int(is_oos.sum())}
    res["coverage"] = res["n_acc"] / n
    res["risk"] = res["n_acc_wrong"] / res["n_acc"] if res["n_acc"] else np.nan
    # multinomial item bootstrap over (accepted wrong, accepted right, escalated)
    p = np.array([aw.sum(), ar.sum(), es.sum()]) / n
    draws = rng.multinomial(n, p, size=NBOOT)
    with np.errstate(invalid="ignore", divide="ignore"):
        brisk = draws[:, 0] / (draws[:, 0] + draws[:, 1])
    bcov = (draws[:, 0] + draws[:, 1]) / n
    bcost = (rho * draws[:, 0] + draws[:, 2]) / n if rho is not None else None
    return res, brisk.astype(np.float32), bcov.astype(np.float32), (None if bcost is None else bcost.astype(np.float32))


if __name__ == "__main__":
    common.MODE["calsplit"] = True
    log = get_logger("exp_v2_core")
    rows, boot = [], {"risk": [], "cov": [], "cost": []}
    rng = np.random.default_rng(2027)
    import os
    SUFFIX = os.environ.get("V2_SUFFIX", "")  # optional output suffix for partial runs
    for d in os.environ.get("V2_DATASETS", "clinc150,banking77,hwu64,metatool").split(","):
        ds, F, L = get_data(d)
        y = ds["splits"]["test"]["y"]
        pools = {"all": None}
        if (y < 0).any():
            yv = ds["splits"]["cal"]["y"]
            n_keep = int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y >= 0).sum()))
            pools = {"matched": matched_mask(y, n_keep), "oos_heavy": None}
        for m, seeds in METHODS.items():
            for s in seeds:
                try:
                    b = load_bundle(m, d, s)
                except FileNotFoundError:
                    log.info(f"missing {m} {d} {s}")
                    continue
                N = b["S_test"].shape[1]
                grid = sorted({min(k, N) for k in K_GRIDS[d]})
                opts = method_opts(m)
                cal = ks.fit_calibrators(b, grid, opts["rank"], opts["has_choice"])  # half A
                n_cal = len(b["y_cal"])
                taus = {}
                for Kc in grid:
                    sA, _ = split_signals(b, "val", f"{d}_val", N, Kc, cal)
                    sB, cB = split_signals(b, "cal", f"{d}_cal", N, Kc, cal)
                    for name in SIGNALS:
                        if name not in sB:
                            continue
                        cands = candidates(sA[name], n_cal)
                        taus[("emp", Kc, name)] = fit_threshold(sB[name], cB, EPS)
                        taus[("ltt", Kc, name)] = ltt_fixed_sequence(sB[name], cB, cands)
                        taus[("lttbonf", Kc, name)] = ltt_bonferroni(sB[name], cB, cands)
                        for rho in RHOS:
                            taus[("cost", Kc, name, rho)] = cost_threshold(sB[name], cB, rho)
                            taus[("ltteps", Kc, name, rho)] = ltt_fixed_sequence(sB[name], cB, cands, eps=1.0 / rho)
                for pool, mask in pools.items():
                    msk = np.ones(len(y), bool) if mask is None else mask
                    yy = y[msk]
                    for K in grid:
                        sets = ks.option_sets(f"{d}_test_random", y, N, K, "random")[msk]
                        S = restrict(b["S_test"][msk], sets)
                        T = restrict(b["T_test"][msk], sets) if "T_test" in b else None
                        pred, sig = ks.signals_for(b, S, T, sets, K, cal)
                        corr = (pred == yy) & (yy >= 0)
                        oos = yy < 0
                        for name in SIGNALS:
                            if name not in sig:
                                continue
                            specs = [("emp@N", ("emp", N, name), None), ("emp@4", ("emp", 4, name), None),
                                     ("emp@K", ("emp", K, name), None), ("ltt@N", ("ltt", N, name), None),
                                     ("ltt@4", ("ltt", 4, name), None), ("ltt@K", ("ltt", K, name), None),
                                     ("lttbonf@K", ("lttbonf", K, name), None)]
                            for rho in RHOS:
                                specs += [("cost@N", ("cost", N, name, rho), rho), ("cost@K", ("cost", K, name, rho), rho),
                                          ("ltteps@K", ("ltteps", K, name, rho), rho)]
                            for rule, key, rho in specs:
                                tau = taus[key]
                                res, br, bc, bk = cell(sig[name], corr, oos, tau, rng, rho)
                                rows.append({"dataset": d, "method": m, "seed": s, "pool": pool, "K": K, "N": N,
                                             "signal": name, "rule": rule, "rho": rho if rho is not None else np.nan,
                                             "tau": tau, "acc_in_scope": float(corr[~oos].mean()), **res,
                                             "cost": (rho * res["n_acc_wrong"] + res["n_esc"]) / res["n"] if rho else np.nan,
                                             "violation": 0.0 if np.isnan(res["risk"]) else max(0.0, res["risk"] - EPS)})
                                boot["risk"].append(br); boot["cov"].append(bc)
                                boot["cost"].append(bk if bk is not None else np.full(NBOOT, np.nan, np.float32))
                log.info(f"{d} {m} seed {s} done")
    pd.DataFrame(rows).to_csv(RESULTS / f"core_v2{SUFFIX}.csv", index=False)
    np.savez_compressed(RESULTS / f"core_v2_boot{SUFFIX}.npz", **{k: np.stack(v) for k, v in boot.items()})
    log.info(f"written {len(rows)} rows")
