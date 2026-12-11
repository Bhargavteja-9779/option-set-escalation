"""Experiment 15 (added in revision 4): cost-driven threshold selection.

Instead of a fixed risk target, the threshold minimises the expected cost per request on calibration data,
    cost(tau) = rho * P(accept and wrong) + P(escalate),
for a given ratio rho = cost of an accepted error / cost of an escalation (Chow, 1970). Thresholds are fitted on
validation half B (same split and calibrators as exp13) either once at K = N ("cost@N") or per K ("cost@K"),
and evaluated by their realised test cost. Output: results/cost_rules.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask  # noqa: E402
from exp13_remedies import GRID, ltt_threshold, split_val, val_signals
from src.evaluation.metrics import fit_threshold  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation.option_sets import restrict  # noqa: E402
from src.utils import RESULTS, get_logger  # noqa: E402

RHOS = np.unique(np.r_[np.round(np.logspace(np.log10(2), 2, 13), 2), [2, 5, 10, 20, 50, 100]])
SIGNALS = ("choice_ts", "noul_platt")


def cost_threshold(conf, correct, rho):
    """Threshold minimising rho * #(accepted & wrong) + #(escalated) on calibration data."""
    order = np.argsort(-conf, kind="stable")
    c = conf[order]
    wrong = np.cumsum(~correct[order])
    n = len(c)
    k = np.arange(1, n + 1)
    tot = rho * wrong + (n - k)
    valid = np.r_[c[1:] < c[:-1], True]
    tot = np.where(valid, tot, np.inf)
    best = int(np.argmin(tot))
    return float(c[best]) if tot[best] < n else float("inf")  # escalate all if nothing beats it


if __name__ == "__main__":
    log = get_logger("exp15")
    rows = []
    for d in ["clinc150", "banking77", "hwu64", "metatool"]:
        ds, F, L = get_data(d)
        y = ds["splits"]["test"]["y"]
        pools = {"all": None}
        if (y < 0).any():
            yv0 = ds["splits"]["val"]["y"]
            pools = {"matched": matched_mask(y, int(round((yv0 < 0).mean() / (1 - (yv0 < 0).mean()) * (y >= 0).sum()))),
                     "oos_heavy": None}
        for s in seeds_for("bpdl"):
            b = load_bundle("bpdl", d, s)
            N = b["S_test"].shape[1]
            grid = sorted({min(k, N) for k in K_GRIDS[d]})
            bA, bB = split_val(b)
            cal = ks.fit_calibrators(bA, grid)
            taus = {}
            for Kc in grid:
                sigA, _ = val_signals(bA, f"{d}_valA", N, Kc, cal)
                sig, corr = val_signals(bB, f"{d}_valB", N, Kc, cal)
                for name in SIGNALS:
                    cands = np.unique(np.quantile(sigA[name], np.linspace(0.0, 0.99, GRID)))
                    for rho in RHOS:
                        taus[(Kc, name, rho)] = cost_threshold(sig[name], corr, rho)
                        # fixed-target rules with the cost-consistent target eps = 1/rho (Chow's break-even)
                        taus[("emp", Kc, name, rho)] = fit_threshold(sig[name], corr, 1.0 / rho)
                        taus[("ltt", Kc, name, rho)] = ltt_threshold(sig[name], corr, eps=1.0 / rho, cands=cands)
            for pool, mask in pools.items():
                msk = np.ones(len(y), bool) if mask is None else mask
                for K in grid:
                    sets = ks.option_sets(f"{d}_test_random", y, N, K, "random")[msk]
                    yy = y[msk]
                    pred, sig = ks.signals_for(b, restrict(b["S_test"][msk], sets), restrict(b["T_test"][msk], sets),
                                               sets, K, cal)
                    corr = (pred == yy) & (yy >= 0)
                    for name in SIGNALS:
                        for rho in RHOS:
                            for rule, key in [("cost@N", (N, name, rho)), ("cost@K", (K, name, rho)),
                                              ("emp1/rho@K", ("emp", K, name, rho)), ("ltt1/rho@K", ("ltt", K, name, rho)),
                                              ("ltt1/rho@N", ("ltt", N, name, rho))]:
                                acc = sig[name] >= taus[key]
                                rows.append({"dataset": d, "seed": s, "pool": pool, "K": K, "signal": name, "rule": rule,
                                             "rho": rho, "coverage": acc.mean(), "err_acc": (acc & ~corr).mean(),
                                             "cost": rho * (acc & ~corr).mean() + (1 - acc.mean())})
            log.info(f"{d} seed {s}")
    pd.DataFrame(rows).to_csv(RESULTS / "cost_rules.csv", index=False)
    log.info("written")
