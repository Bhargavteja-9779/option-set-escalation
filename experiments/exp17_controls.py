"""Experiment 17 (not pre-registered; control analyses). Three controls on the saved BPDL scores:

(a) difficulty-matched upward transfer: is the upward failure only a difficulty shift? Thresholds are fitted on
    validation at K = 4 with HARD distractors (the 3 most similar labels), where accuracy is close to the full-set
    level, and deployed at the full set (random = all options). Reported with the validation accuracies.
(b) prior-matched calibration for the CLINC150 OOS-heavy pool: the validation split is resampled to the test OOS
    rate (all 100 validation OOS items + a random subset of in-scope items; seed 2024), so the K effect is
    separated from the OOS-prior shift. Thresholds fitted at K = N or K-matched, deployed on the OOS-heavy pool.
(c) retrieved shortlists: instead of sampled distractors, each request's option set is the top-K labels of an
    independent retriever (the TF-IDF LR model's scores), as in retrieve-then-decide tool routing. The gold option
    can be missing from the shortlist; such requests have no correct option. Thresholds are fitted either at
    K = N (random) or K-matched on retrieved validation shortlists.
Output: results/controls.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import K_GRIDS, label_similarity, matched_mask  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation.metrics import fit_threshold, selective  # noqa: E402
from src.evaluation.option_sets import restrict, sample_option_sets  # noqa: E402
from src.utils import RESULTS, get_logger  # noqa: E402

EPS = 0.05
SIGNALS = ("choice_ts", "noul_platt")


def sig_at(b, split, sets, K, cal, idx=None):
    S, T, y = b[f"S_{split}"], b[f"T_{split}"], b[f"y_{split}"]
    if idx is not None:
        S, T, y = S[idx], T[idx], y[idx]
    pred, sig = ks.signals_for(b, restrict(S, sets), restrict(T, sets), sets, K, cal)
    return sig, (pred == y) & (y >= 0), y


def topk_sets(R, K):
    return np.argsort(-R, axis=1)[:, :K]


CS = "val"

if __name__ == "__main__":
    if "--calsplit" in sys.argv:
        common.MODE["calsplit"] = True
        CS = "cal"  # thresholds on the untouched calibration half (revision protocol v2)
    log = get_logger("exp17")
    rows = []
    for d in ["clinc150", "banking77", "hwu64", "metatool"]:
        ds, F, L = get_data(d)
        sim = label_similarity(L)
        yv, yt = ds["splits"][CS]["y"], ds["splits"]["test"]["y"]
        N = len(ds["labels"])
        grid = sorted({min(k, N) for k in K_GRIDS[d]})
        main_mask = None
        if (yt < 0).any():
            main_mask = matched_mask(yt, int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (yt >= 0).sum())))
        ret = load_bundle("tfidf_lr", d, 0)
        for s in seeds_for("bpdl"):
            b = load_bundle("bpdl", d, s)
            cal = ks.fit_calibrators(b, grid)
            # ---- (a) difficulty-matched upward transfer
            full_sets = np.tile(np.arange(N), (len(yt), 1))
            sigT, corrT, _ = sig_at(b, "test", full_sets, N, cal)
            msk = np.ones(len(yt), bool) if main_mask is None else main_mask
            for Kc, reg in [(4, "random"), (4, "hard"), (8, "hard"), (N, "random")]:
                vs = sample_option_sets(yv, N, Kc, reg, sim)
                sigV, corrV, _ = sig_at(b, CS, vs, Kc, cal)
                for name in SIGNALS:
                    tau = fit_threshold(sigV[name], corrV, EPS)
                    sel = selective(sigT[name][msk], corrT[msk], tau)
                    rows.append({"control": "difficulty", "dataset": d, "seed": s, "signal": name,
                                 "fit": f"K={Kc if Kc < N else 'N'} {reg}", "val_acc_fit": float(corrV[yv >= 0].mean()),
                                 "K": N, **sel})
            # ---- (b) prior-matched calibration for the OOS-heavy pool (CLINC150 only)
            if d == "clinc150":
                rate = float((yt < 0).mean())
                rng = np.random.default_rng(2024)
                oos_i = np.where(yv < 0)[0]
                ins_i = np.where(yv >= 0)[0]
                n_in = int(round(len(oos_i) * (1 - rate) / rate))
                idx = np.sort(np.r_[oos_i, rng.choice(ins_i, n_in, replace=False)])
                yv2 = yv[idx]
                for K in grid:
                    ts = ks.option_sets(f"{d}_test_random", yt, N, K, "random")
                    sigT2, corrT2, _ = sig_at(b, "test", ts, K, cal)
                    for fitK in ["N", "K"]:
                        Kc = N if fitK == "N" else K
                        vs = sample_option_sets(yv2, N, Kc, "random", seed=77)
                        sigV, corrV, _ = sig_at(b, CS, vs, Kc, cal, idx=idx)
                        for name in SIGNALS:
                            tau = fit_threshold(sigV[name], corrV, EPS)
                            sel = selective(sigT2[name], corrT2, tau)
                            rows.append({"control": "prior_matched_val", "dataset": d, "seed": s, "signal": name,
                                         "fit": f"K={fitK}, val OOS {rate:.2f}", "K": K, **sel,
                                         "oos_accept": float((sigT2[name][yt < 0] >= tau).mean())})
            # ---- (c) retrieved shortlists
            for K in grid:
                ts = topk_sets(ret["S_test"], K)
                vs = topk_sets(ret[f"S_{CS}"], K)
                sigT3, corrT3, _ = sig_at(b, "test", ts, K, cal)
                gold_in = np.array([(yt[i] >= 0) and (yt[i] in ts[i]) for i in range(len(yt))])
                sigV3, corrV3, _ = sig_at(b, CS, vs, K, cal)
                vsN = sample_option_sets(yv, N, N, "random")
                sigVN, corrVN, _ = sig_at(b, CS, vsN, N, cal)
                for name in SIGNALS:
                    for fit, tau in [("K=N random", fit_threshold(sigVN[name], corrVN, EPS)),
                                     ("K-matched retrieved", fit_threshold(sigV3[name], corrV3, EPS))]:
                        sel = selective(sigT3[name][msk], corrT3[msk], tau)
                        rows.append({"control": "retrieved", "dataset": d, "seed": s, "signal": name, "fit": fit, "K": K,
                                     **sel, "gold_in_shortlist": float(gold_in[msk & (yt >= 0)].mean()),
                                     "no_correct_option": float((~gold_in[msk]).mean())})
            log.info(f"{d} seed {s}")
    pd.DataFrame(rows).to_csv(RESULTS / ("controls_v2.csv" if CS == "cal" else "controls.csv"), index=False)
    log.info("written")
