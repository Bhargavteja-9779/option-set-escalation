"""Experiment 4: robustness.

(a) Input corruption at test time (models trained on clean data):
    char5  - character noise, each character independently corrupted with p=0.05 (insert/delete/substitute/swap)
    char10 - same with p=0.10
    drop25 - word dropout: each word removed with p=0.25 (missing information)
    Evaluated for BPDL (5 seeds, saved models), feat_lr and mlp (retrained with the selected
    hyper-parameters, fixed seeds). The thresholds fitted on CLEAN validation data at K_cal=N
    are applied to corrupted test data at each K, so corruption and decision-space shift act together.
(b) Reduced training data: 10% and 30% of training items (fixed subsets per seed), BPDL vs mlp vs feat_lr.
(c) Hard distractors are evaluated in exp07 (regime='hard').
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bpdl_model, run_bpdl, score_with_model, seeds_for, standardizer  # noqa: E402
from exp07_kscaling import K_GRIDS, label_similarity, matched_mask  # noqa: E402

from src.evaluation.kscaling import evaluate_bundle  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.models.backbone import featurize  # noqa: E402
from src.utils import RESULTS, get_logger, load_json  # noqa: E402

ALPH = "abcdefghijklmnopqrstuvwxyz"


def char_noise(t, p, rng):
    out, i = [], 0
    s = list(t)
    while i < len(s):
        c = s[i]
        if c.isalpha() and rng.random() < p:
            op = rng.integers(4)
            if op == 0:  # substitute
                out.append(ALPH[rng.integers(26)])
            elif op == 1:  # delete
                pass
            elif op == 2:  # insert
                out += [c, ALPH[rng.integers(26)]]
            else:  # swap with next
                if i + 1 < len(s):
                    out += [s[i + 1], c]
                    i += 1
                else:
                    out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


def word_drop(t, p, rng):
    w = t.split()
    keep = [x for x in w if rng.random() >= p]
    return " ".join(keep) if keep else w[rng.integers(len(w))]


PERTURB = {"char5": lambda t, r: char_noise(t, 0.05, r), "char10": lambda t, r: char_noise(t, 0.10, r),
           "drop25": lambda t, r: word_drop(t, 0.25, r)}


def perturbed_texts(texts, kind, seed=31):
    rng = np.random.default_rng([seed, list(PERTURB).index(kind)])
    return [PERTURB[kind](t, rng) for t in texts]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="clinc150,banking77")
    ap.add_argument("--part", default="corrupt,lowdata")
    a = ap.parse_args()
    common.MODE["quick"] = a.quick
    log = get_logger("exp04")
    rows = []
    q = "_quick" if a.quick else ""
    for d in a.datasets.split(","):
        ds, F, L = get_data(d)
        mu, sd = standardizer(d)
        sp = ds["splits"]
        y = {s: sp[s]["y"] for s in sp}
        N = len(ds["labels"])
        sim = label_similarity(L)
        mask = None
        if (y["test"] < 0).any():
            yv = y["val"]
            mask = matched_mask(y["test"], int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y["test"] >= 0).sum())))
        grid = K_GRIDS[d]
        if "corrupt" in a.part:
            Xc = {k: ((featurize(perturbed_texts(sp["test"]["text"], k)) - mu) / sd).astype(np.float32) for k in PERTURB}
            for kind, X in Xc.items():
                # BPDL (saved models)
                for s in seeds_for("bpdl"):
                    m = load_bpdl_model(d, s)
                    Sv, Tv = score_with_model(m, F["val"], L)
                    St, Tt = score_with_model(m, X, L)
                    b = {"S_val": Sv, "T_val": Tv, "y_val": y["val"], "S_test": St, "T_test": Tt, "y_test": y["test"]}
                    r, _ = evaluate_bundle(b, d, "bpdl", s, grid, ("random",), sim, test_mask=mask,
                                           extra={"perturb": kind}, K_cals=[N])
                    rows += r
                # feat_lr with the C selected in exp01
                C = load_json(common.bundle_path("feat_lr", d, 0).with_suffix(".json"))["C"]
                B.GRID_C_SAVE = B.GRID_C
                B.GRID_C = [C]
                S, _ = B.feat_lr(F["train"], y["train"], F["val"], y["val"], {"test": X}, N)
                B.GRID_C = B.GRID_C_SAVE
                b = {"S_val": S["val"], "y_val": y["val"], "S_test": S["test"], "y_test": y["test"]}
                r, _ = evaluate_bundle(b, d, "feat_lr", 0, grid, ("random",), sim, test_mask=mask,
                                       extra={"perturb": kind}, K_cals=[N])
                rows += r
                for s in seeds_for("mlp"):
                    S, _ = B.mlp_head(F["train"], y["train"], F["val"], y["val"], {"test": X}, N, s,
                                      epochs=3 if a.quick else 30)
                    b = {"S_val": S["val"], "y_val": y["val"], "S_test": S["test"], "y_test": y["test"]}
                    r, _ = evaluate_bundle(b, d, "mlp", s, grid, ("random",), sim, test_mask=mask,
                                           extra={"perturb": kind}, K_cals=[N])
                    rows += r
                log.info(f"{d} corruption {kind} done")
                pd.DataFrame(rows).to_csv(RESULTS / f"robustness{q}.csv", index=False)
        if "lowdata" in a.part:
            for frac in [0.1, 0.3]:
                for s in seeds_for("bpdl"):
                    b = run_bpdl("bpdl", d, s, tag=f"_frac{frac}", train_frac=frac)
                    r, _ = evaluate_bundle(b, d, "bpdl", s, grid, ("random",), sim, test_mask=mask,
                                           extra={"perturb": f"train{int(frac*100)}"}, K_cals=[N])
                    rows += r
                    rng = np.random.default_rng(s)
                    idx = np.sort(rng.choice(len(y["train"]), int(frac * len(y["train"])), replace=False))
                    S, _ = B.mlp_head(F["train"][idx], y["train"][idx], F["val"], y["val"], {"test": F["test"]}, N, s,
                                      epochs=3 if a.quick else 30)
                    bm = {"S_val": S["val"], "y_val": y["val"], "S_test": S["test"], "y_test": y["test"]}
                    r, _ = evaluate_bundle(bm, d, "mlp", s, grid, ("random",), sim, test_mask=mask,
                                           extra={"perturb": f"train{int(frac*100)}"}, K_cals=[N])
                    rows += r
                log.info(f"{d} lowdata {frac} done")
                pd.DataFrame(rows).to_csv(RESULTS / f"robustness{q}.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / f"robustness{q}.csv", index=False)
