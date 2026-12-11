"""Experiments 1, 3, 7, 8 (evaluation): decision-space scaling, calibration and threshold transfer.

For every available bundle (method x dataset x seed) evaluate all acceptance signals at every K
of the pre-registered grid, in the random and hard distractor regimes, and write long-format rows
to results/raw_results.csv (plus the per-bundle calibration parameters).

CLINC150 note: validation has 100 OOS / 3100 items (3.2%) and test has 1000 / 5500 (18%). To keep
decision-space shift separate from label-prior shift, the primary test pool keeps all in-scope
items plus a fixed random 149 OOS items (the validation proportion; 'matched' pool). The full
OOS-heavy pool is reported separately as a prior-shift stress test ('oos_heavy').
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402

from src.evaluation.kscaling import evaluate_bundle  # noqa: E402
from src.utils import RESULTS, get_logger, save_json  # noqa: E402

K_GRIDS = {"clinc150": [2, 4, 8, 16, 32, 64, 150], "banking77": [2, 4, 8, 16, 32, 77], "hwu64": [2, 4, 8, 16, 32, 65],
           "metatool": [2, 4, 8, 16, 32, 64, 199]}
METHODS = ["bpdl", "feat_lr", "feat_ovr", "mlp", "tfidf_lr", "knn", "prototype",
           "bpdl_fullset", "bpdl_no_noul", "bpdl_no_choice", "bpdl_no_oos", "bpdl_dot", "bpdl_learned"]


def label_similarity(L):
    Z = L / np.linalg.norm(L, axis=1, keepdims=True)
    return Z @ Z.T


def matched_mask(y, n_oos_keep, seed=2024):
    rng = np.random.default_rng(seed)
    oos = np.where(y < 0)[0]
    keep = np.ones(len(y), bool)
    if len(oos) > n_oos_keep:
        drop = rng.choice(oos, len(oos) - n_oos_keep, replace=False)
        keep[drop] = False
    return keep


def method_opts(method):
    if method == "feat_ovr":
        return {"rank": "S", "has_choice": True}
    if method == "bpdl_no_choice":
        return {"rank": "T", "has_choice": False}
    return {"rank": "S", "has_choice": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--datasets", default="clinc150,banking77,hwu64,metatool")
    ap.add_argument("--out", default="raw_results.csv")
    ap.add_argument("--calsplit", action="store_true", help="revision protocol v2 (thresholds on the calibration half)")
    a = ap.parse_args()
    common.MODE["quick"] = a.quick
    common.MODE["calsplit"] = a.calsplit
    log = get_logger("exp07")
    rows, cals = [], {}
    for d in a.datasets.split(","):
        ds, F, L = get_data(d)
        sim = label_similarity(L)
        y = ds["splits"]["test"]["y"]
        pools = {"all": None}
        if (y < 0).any():
            yv = ds["splits"]["val"]["y"]
            n_keep = int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y >= 0).sum()))
            pools = {"matched": matched_mask(y, n_keep), "oos_heavy": None}
        for m in a.methods.split(","):
            for s in seeds_for(m):
                try:
                    b = load_bundle(m, d, s)
                except FileNotFoundError:
                    continue
                for pool, mask in pools.items():
                    regimes = ("random", "hard") if pool != "oos_heavy" else ("random",)
                    r, cal = evaluate_bundle(b, d, m, s, K_GRIDS[d], regimes, sim, test_mask=mask,
                                             extra={"pool": pool}, **method_opts(m))
                    rows += r
                    cals[f"{m}|{d}|{s}"] = {k: v for k, v in cal.items() if k != "rank"}
                log.info(f"evaluated {m} {d} seed {s}")
    df = pd.DataFrame(rows)
    q = ("_quick" if a.quick else "") + ("_v2" if a.calsplit else "")
    df.to_csv(RESULTS / a.out.replace(".csv", f"{q}.csv"), index=False)
    save_json(cals, RESULTS / f"calibrators{q}.json")
    log.info(f"wrote {len(df)} rows")
