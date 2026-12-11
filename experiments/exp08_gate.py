"""Experiment 8b (POST-HOC, exploratory; not pre-registered): K-indexed Choice threshold + Noul guard.

Motivation (from the pre-registered results of exp07): Choice-normalised confidence adapts to K for
in-scope inputs but is floored at 1/K for out-of-scope inputs; per-option (Noul / max-logit) scores
reject OOS inputs regardless of K but are blind to the K-dependence of accuracy.

Hypothesis H6 (stated before running this script): accepting iff
    p_{k*}(T) >= tau_c(K)   [Choice confidence with TS, threshold indexed by K]
and q_{k*}  >= tau_n       [Noul guard]
keeps realised selective risk at or below epsilon (within sampling error) across K in BOTH directions
of decision-space shift and under the OOS-heavy prior shift, where single-threshold Choice or Noul rules fail.

Fixed design (decided before running):
  guard tau_n : 2nd percentile of the guard score among validation items that are in scope and decided
                correctly at the full option set (guard budget beta = 0.02)
  tau_c(K)    : largest-coverage threshold with validation risk <= eps among guard-passing items, fitted
                on validation option sets of size K
  'gate_perK'   : tau_c fitted at every grid K
  'gate_interp' : tau_c fitted only at K in {2, 8, 32, N}; linear interpolation in log K; evaluated
                  ONLY at held-out K (not used for fitting)
Ablations: 'perK_noguard' (tau_c(K) without guard), 'guard_singleK' (guard + tau_c fitted once at K=N),
and the single-threshold baselines choice_ts@N and noul_platt@N (from exp07's protocol).
Methods: BPDL (5 seeds, guard = Noul); one-vs-rest head (guard = its sigmoid, DOC-style);
LR / MLP heads (guard = max logit, since they have no Noul output).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import K_GRIDS, label_similarity, matched_mask  # noqa: E402

from src.evaluation.kscaling import option_sets  # noqa: E402
from src.evaluation.metrics import fit_threshold, selective, sigmoid, softmax  # noqa: E402
from src.jev.calibration import temperature_scaling  # noqa: E402
from src.utils import RESULTS, get_logger  # noqa: E402

BETA = 0.02
GUARD = {"bpdl": "T", "feat_ovr": "T", "feat_lr": "maxlogit", "mlp": "maxlogit"}


def decide(b, split, sets, T):
    S = np.take_along_axis(b[f"S_{split}"], sets, 1)
    j = S.argmax(1)
    pred = sets[np.arange(len(j)), j]
    pc = softmax(S, T).max(1)
    g = np.take_along_axis(b[f"T_{split}"], sets, 1)[np.arange(len(j)), j] if f"T_{split}" in b else S[np.arange(len(j)), j]
    return pred, pc, g


def run_bundle(b, d, method, seed, grid, masks, sim, eps_list=(0.05, 0.10)):
    N = b["S_test"].shape[1]
    grid = sorted({min(k, N) for k in grid})
    T = temperature_scaling(b["S_val"], b["y_val"])
    yv, yt = b["y_val"], b["y_test"]
    # guard threshold at full set
    sets = option_sets(f"{d}_val", yv, N, N, "random")
    pred, pc, g = decide(b, "val", sets, T)
    ok = (pred == yv) & (yv >= 0)
    tau_n = float(np.quantile(g[ok], BETA))
    fit_K = sorted({2, 8, 32, N})
    rows = []
    for eps in eps_list:
        tc, tc_ng, t_single = {}, {}, {}
        for K in grid:
            sets = option_sets(f"{d}_val", yv, N, K, "random")
            pred, pc, g = decide(b, "val", sets, T)
            corr = (pred == yv) & (yv >= 0)
            gv = g >= tau_n  # items failing the guard are never accepted
            tc[K] = fit_threshold(pc[gv], corr[gv], eps)
            tc_ng[K] = fit_threshold(pc, corr, eps)
            if K == N:
                t_single["choice_ts"] = tc_ng[K]
                t_single["guard_singleK"] = tc[K]
                qn = sigmoid(g) if GUARD[method] == "T" else g
                t_single["setinv"] = fit_threshold(qn, corr, eps)

        def interp(K):
            xs = np.log([k for k in fit_K])
            ys = np.array([tc[k] for k in fit_K], float)
            ys = np.where(np.isinf(ys), 1.0 + 1e-9, ys)
            return float(np.interp(np.log(K), xs, ys))

        for pool, mask in masks.items():
            for regime in ["random", "hard"]:
                if pool == "oos_heavy" and regime == "hard":
                    continue
                for K in grid:
                    sets = option_sets(f"{d}_test_{regime}", yt, N, K, regime, sim)
                    m = np.ones(len(yt), bool) if mask is None else mask
                    pred, pc, g = decide(b, "test", sets, T)
                    pred, pc, g, y = pred[m], pc[m], g[m], yt[m]
                    corr = (pred == y) & (y >= 0)
                    guard = g >= tau_n
                    qn = sigmoid(g) if GUARD[method] == "T" else g
                    rules = {
                        "gate_perK": guard & (pc >= tc[K]),
                        "perK_noguard": pc >= tc_ng[K],
                        "guard_singleK": guard & (pc >= t_single["guard_singleK"]),
                        "choice_ts_single": pc >= t_single["choice_ts"],
                        "setinv_single": qn >= t_single["setinv"],
                    }
                    if K not in fit_K:
                        rules["gate_interp_heldoutK"] = guard & (pc >= interp(K))
                    for r, acc in rules.items():
                        sel = selective(acc.astype(float), corr, 0.5)
                        rows.append({"dataset": d, "method": method, "seed": seed, "pool": pool, "regime": regime,
                                     "K": K, "eps": eps, "rule": r, "guard_signal": GUARD[method], **sel,
                                     "risk_violation": 0.0 if np.isnan(sel["risk"]) else max(0.0, sel["risk"] - eps),
                                     "oos_accept_rate": float(acc[y < 0].mean()) if (y < 0).any() else np.nan,
                                     "tau_n": tau_n})
    return rows


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    q = "_quick" if common.MODE["quick"] else ""
    log = get_logger("exp08_gate")
    rows = []
    for d in ["clinc150", "banking77", "hwu64", "metatool"]:
        ds, F, L = get_data(d)
        sim = label_similarity(L)
        y = ds["splits"]["test"]["y"]
        masks = {"all": None}
        if (y < 0).any():
            yv = ds["splits"]["val"]["y"]
            masks = {"matched": matched_mask(y, int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y >= 0).sum()))),
                     "oos_heavy": None}
        for m in ["bpdl", "feat_ovr", "feat_lr", "mlp"]:
            for s in seeds_for(m):
                try:
                    b = load_bundle(m, d, s)
                except FileNotFoundError:
                    continue
                rows += run_bundle(b, d, m, s, K_GRIDS[d], masks, sim)
                log.info(f"gate {m} {d} {s}")
    pd.DataFrame(rows).to_csv(RESULTS / f"gate_results{q}.csv", index=False)
