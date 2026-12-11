"""Experiment 5: generalisation to decision spaces never seen in training.

(a) held-out intents: 30 of the 150 CLINC150 intents (chosen with seed 99 before training) are
    removed from training and validation. The BPDL is trained on the other 120 intents
    (+ OOS training items). At test time the options are
      - 'unseen-only': only the 30 held-out intents (K up to 30), and
      - 'mixed'      : all 150 intents; items come from the held-out intents only.
    It is compared with the training-free prototype baseline. Standard classification heads
    (feat_lr, mlp, bpdl_learned) cannot score unseen options, so they are not applicable.
(b) cross-dataset: the main BPDL models (5 seeds) trained on dataset A are applied zero-shot to
    dataset B's test set with B's option texts, for all ordered pairs of datasets. Because the
    CLINC150 label set contains banking / home-assistant intents, source-target label-name
    overlap is audited: a target label counts as 'near-duplicate' if its token Jaccard with any
    source label is >= 0.5. Accuracy is reported for all target items and for items whose gold
    label is NOT a near-duplicate.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bpdl_model, score_with_model, seeds_for, standardizer  # noqa: E402

from src.evaluation.metrics import decision_metrics, sigmoid, softmax  # noqa: E402
from src.evaluation.option_sets import restrict, sample_option_sets  # noqa: E402
from src.jev.bpdl import BPDLConfig, predict_full, train_bpdl  # noqa: E402
from src.models.backbone import featurize  # noqa: E402
from src.models.baselines import prototype_zero_shot  # noqa: E402
from src.preprocessing.text import humanize_label, token_jaccard  # noqa: E402
from src.utils import RESULTS, get_logger, save_json, set_seed  # noqa: E402

HOLDOUT_SEED = 99
N_HOLDOUT = 30


def eval_sets(S, T, y, K_list, tag, extra):
    rows = []
    N = S.shape[1]
    for K in K_list:
        K = min(K, N)
        sets = sample_option_sets(y, N, K, "random")
        Ss = restrict(S, sets)
        j = Ss.argmax(1)
        pred = sets[np.arange(len(j)), j]
        conf = softmax(Ss).max(1) if T is None else sigmoid(restrict(T, sets)[np.arange(len(j)), j])
        m = decision_metrics(pred, conf, y)
        rows.append({**extra, "setting": tag, "K": K, **m})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", default="holdout,cross")
    a = ap.parse_args()
    common.MODE["quick"] = a.quick
    log = get_logger("exp05")
    q = "_quick" if a.quick else ""
    rows = []
    if "holdout" in a.part:
        ds, F, L = get_data("clinc150")
        N = len(ds["labels"])
        rng = np.random.default_rng(HOLDOUT_SEED)
        held = np.sort(rng.choice(N, N_HOLDOUT, replace=False))
        seen = np.setdiff1d(np.arange(N), held)
        save_json({"held_out_labels": [ds["labels"][i] for i in held]}, RESULTS / f"holdout_labels{q}.json")
        remap = -np.ones(N, int)
        remap[seen] = np.arange(len(seen))
        sp = ds["splits"]

        def keep_seen(y):
            return (y < 0) | np.isin(y, seen)

        ytr, yva = sp["train"]["y"], sp["val"]["y"]
        mtr, mva = keep_seen(ytr), keep_seen(yva)
        ytr_s = np.where(ytr[mtr] >= 0, remap[np.clip(ytr[mtr], 0, None)], -1)
        yva_s = np.where(yva[mva] >= 0, remap[np.clip(yva[mva], 0, None)], -1)
        yte = sp["test"]["y"]
        te_held = np.isin(yte, held)
        for s in seeds_for("bpdl"):
            set_seed(s)
            cfg = BPDLConfig(max_epochs=3 if a.quick else 30)
            model, _ = train_bpdl(F["train"][mtr], ytr_s, F["val"][mva], yva_s, L[seen], cfg, s)
            S, T = predict_full(model, F["test"][te_held], L)  # scored against ALL 150 options
            y_h = yte[te_held]
            # unseen-only option sets: re-index to the 30 held-out labels
            hmap = {g: i for i, g in enumerate(held)}
            y_u = np.array([hmap[g] for g in y_h])
            rows += eval_sets(S[:, held], T[:, held], y_u, [2, 4, 8, 16, 30], "holdout_unseen_only",
                              {"method": "bpdl", "seed": s, "source": "clinc150-120", "target": "clinc150-30"})
            rows += eval_sets(S, T, y_h, [2, 4, 8, 16, 32, 64, 150], "holdout_mixed",
                              {"method": "bpdl", "seed": s, "source": "clinc150-120", "target": "clinc150-30"})
            log.info(f"holdout seed {s} done")
        P = prototype_zero_shot({"t": F["test"][te_held]}, L)["t"]
        y_h = yte[te_held]
        hmap = {g: i for i, g in enumerate(held)}
        y_u = np.array([hmap[g] for g in y_h])
        rows += eval_sets(P[:, held] * 20, None, y_u, [2, 4, 8, 16, 30], "holdout_unseen_only",
                          {"method": "prototype", "seed": 0, "source": "none", "target": "clinc150-30"})
        rows += eval_sets(P * 20, None, y_h, [2, 4, 8, 16, 32, 64, 150], "holdout_mixed",
                          {"method": "prototype", "seed": 0, "source": "none", "target": "clinc150-30"})
        pd.DataFrame(rows).to_csv(RESULTS / f"generalization{q}.csv", index=False)
    if "cross" in a.part:
        names = ["clinc150", "banking77", "hwu64"]
        data = {n: get_data(n)[0] for n in names}
        for src_name in names:
            mu, sd = standardizer(src_name)
            for tgt in names:
                if tgt == src_name:
                    continue
                tds = data[tgt]
                X = ((featurize(tds["splits"]["test"]["text"]) - mu) / sd).astype(np.float32)
                tl = [humanize_label(l) for l in tds["labels"]]
                Lt = ((featurize(tl) - mu) / sd).astype(np.float32)
                src_labels = [humanize_label(l) for l in data[src_name]["labels"]]
                near = np.array([max(token_jaccard(t, s_) for s_ in src_labels) >= 0.5 for t in tl])
                y = tds["splits"]["test"]["y"]
                ok = y >= 0
                y, X = y[ok], X[ok]
                novel = ~near[y]
                N = len(tl)
                grid = sorted({2, 4, 8, 16, 32, N})
                for s in seeds_for("bpdl"):
                    m = load_bpdl_model(src_name, s)
                    S, T = score_with_model(m, X, Lt)
                    ex = {"method": "bpdl", "seed": s, "source": src_name, "target": tgt,
                          "n_near_dup_labels": int(near.sum()), "n_labels": N}
                    rows += eval_sets(S, T, y, grid, "cross_all", ex)
                    rows += eval_sets(S[novel], T[novel], y[novel], grid, "cross_novel_labels", ex)
                # training-free prototype in the target space (independent of source)
                Xp = featurize(tds["splits"]["test"]["text"])[ok]
                Lp = featurize(tl)
                P = prototype_zero_shot({"t": Xp}, Lp)["t"] * 20
                ex = {"method": "prototype", "seed": 0, "source": "none", "target": tgt,
                      "n_near_dup_labels": int(near.sum()), "n_labels": N}
                rows += eval_sets(P, None, y, grid, "cross_all", {**ex, "source": src_name})
                rows += eval_sets(P[novel], None, y[novel], grid, "cross_novel_labels", {**ex, "source": src_name})
                log.info(f"cross {src_name}->{tgt} done (near-dup target labels: {int(near.sum())}/{N})")
                pd.DataFrame(rows).to_csv(RESULTS / f"generalization{q}.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / f"generalization{q}.csv", index=False)
