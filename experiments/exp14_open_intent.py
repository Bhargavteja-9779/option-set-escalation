"""Experiment 14 (added in revision 4): out-of-scope replication on BANKING77 and HWU64 with the standard
open-intent protocol (Shu et al., 2017; Lin & Xu, 2019; Zhang et al., 2021).

For each known-intent ratio r in {0.75, 0.50} and each seed s in {11, 22, 33, 44, 55}, a random subset of
round(r * N) intents is drawn with numpy default_rng([s, round(100 r)]). Only utterances of known intents are
used for training and validation; at test time, utterances of the remaining intents are out-of-scope (y = -1)
because no option in any set is correct for them. Features are re-standardised with statistics of the
known-intent training utterances only. Validation therefore contains no OOS inputs, which is the realistic
open-world situation and a stronger prior shift than CLINC150 (3% validation vs 18% test OOS).

Methods: BPDL (unchanged configuration), the LR head (Choice only) and the DOC-style one-vs-rest head (Noul).
Evaluation: the exp07 threshold-transfer protocol (thresholds fitted on validation at K = N_known and K = 4)
plus the exp13 rules (K-matched Learn-then-Test). Outputs: results/open_intent.csv, results/open_intent_ltt.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import SCORES, option_texts  # noqa: E402
from exp13_remedies import EPS, GRID, ltt_threshold, split_val, val_signals  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.data.datasets import load_dataset  # noqa: E402
from src.evaluation.metrics import fit_threshold, selective  # noqa: E402
from src.evaluation.option_sets import restrict  # noqa: E402
from src.jev.bpdl import BPDLConfig, predict_full, train_bpdl  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.models.backbone import featurize  # noqa: E402
from src.utils import RESULTS, SEEDS, get_logger, save_json, set_seed  # noqa: E402

RATIOS = [0.75, 0.50]
DATASETS = ["banking77", "hwu64"]
SIGNALS = ("choice_ts", "choice_kts", "maxlogit", "noul_platt")


def k_grid(n):
    return sorted({k for k in [2, 4, 8, 16, 32] if k < n} | {n})


def make_split(d, ratio, seed):
    ds = load_dataset(d)
    N = len(ds["labels"])
    rng = np.random.default_rng([seed, int(round(100 * ratio))])
    known = np.sort(rng.choice(N, int(round(ratio * N)), replace=False))
    remap = -np.ones(N, int)
    remap[known] = np.arange(len(known))
    raw = {s: featurize(v["text"]) for s, v in ds["splits"].items()}
    lab = featurize(option_texts(ds))[known]
    y = {s: remap[v["y"]] for s, v in ds["splits"].items()}
    ktr = y["train"] >= 0
    mu, sd = raw["train"][ktr].mean(0), raw["train"][ktr].std(0) + 1e-6
    F = {s: ((f - mu) / sd).astype(np.float32) for s, f in raw.items()}
    L = ((lab - mu) / sd).astype(np.float32)
    kva = y["val"] >= 0
    return {"Xtr": F["train"][ktr], "ytr": y["train"][ktr], "Xva": F["val"][kva], "yva": y["val"][kva],
            "Xte": F["test"], "yte": y["test"], "L": L, "known": known, "N": len(known)}


def bundles(d, ratio, seed, log):
    tag = f"_open{int(round(100 * ratio))}"
    paths = {m: SCORES / f"{m}__{d}__s{seed}{tag}.npz" for m in ["bpdl", "feat_lr", "feat_ovr"]}
    if all(p.exists() for p in paths.values()):
        return {m: dict(np.load(p)) for m, p in paths.items()}
    sp = make_split(d, ratio, seed)
    out = {}
    set_seed(seed)
    cfg = BPDLConfig()
    model, hist = train_bpdl(sp["Xtr"], sp["ytr"], sp["Xva"], sp["yva"], sp["L"], cfg, seed, log)
    b = {"y_val": sp["yva"], "y_test": sp["yte"]}
    for s, X in [("val", sp["Xva"]), ("test", sp["Xte"])]:
        b[f"S_{s}"], b[f"T_{s}"] = predict_full(model, X, sp["L"])
    out["bpdl"] = b
    save_json({"hist": hist, "known": sp["known"].tolist()}, paths["bpdl"].with_suffix(".json"))
    S, meta = B.feat_lr(sp["Xtr"], sp["ytr"], sp["Xva"], sp["yva"], {"test": sp["Xte"]}, sp["N"])
    out["feat_lr"] = {"S_val": S["val"], "S_test": S["test"], "y_val": sp["yva"], "y_test": sp["yte"]}
    T, _ = B.feat_ovr(sp["Xtr"], sp["ytr"], sp["Xva"], sp["yva"], {"test": sp["Xte"]}, sp["N"], C=meta["C"])
    out["feat_ovr"] = {"S_val": T["val"], "S_test": T["test"], "T_val": T["val"], "T_test": T["test"],
                       "y_val": sp["yva"], "y_test": sp["yte"]}
    for m, p in paths.items():
        np.savez_compressed(p, **out[m])
    return out


def ltt_rows(b, key, method, seed, extra):
    N = b["S_test"].shape[1]
    grid = k_grid(N)
    bA, bB = split_val(b)
    cal = ks.fit_calibrators(bA, grid)
    taus = {}
    for Kc in grid:
        sigA, _ = val_signals(bA, f"{key}_valA", N, Kc, cal)
        sig, corr = val_signals(bB, f"{key}_valB", N, Kc, cal)
        for name in SIGNALS:
            if name in sig:
                cands = np.unique(np.quantile(sigA[name], np.linspace(0.0, 0.99, GRID)))
                taus[("emp", Kc, name)] = fit_threshold(sig[name], corr, EPS)
                taus[("ltt", Kc, name)] = ltt_threshold(sig[name], corr, cands=cands)
    rows = []
    y = b["y_test"]
    for K in grid:
        sets = ks.option_sets(f"{key}_test_random", y, N, K, "random")
        S = restrict(b["S_test"], sets)
        T = restrict(b["T_test"], sets) if "T_test" in b else None
        pred, sig = ks.signals_for(b, S, T, sets, K, cal)
        corr = (pred == y) & (y >= 0)
        for name in SIGNALS:
            if name not in sig:
                continue
            for rule, (kind, Kc) in [("emp@N", ("emp", N)), ("emp@4", ("emp", 4)), ("ltt@N", ("ltt", N)),
                                     ("ltt@4", ("ltt", 4)), ("emp@K", ("emp", K)), ("ltt@K", ("ltt", K))]:
                sel = selective(sig[name], corr, taus[(kind, Kc, name)])
                oos = y < 0
                rows.append({**extra, "method": method, "seed": seed, "K": K, "signal": name, "rule": rule, **sel,
                             "oos_accept_rate": float((sig[name][oos] >= taus[(kind, Kc, name)]).mean()),
                             "violation": 0.0 if np.isnan(sel["risk"]) else max(0.0, sel["risk"] - EPS)})
    return rows


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    q = "_quick" if common.MODE["quick"] else ""
    log = get_logger("exp14")
    seeds = SEEDS[:1] if common.MODE["quick"] else SEEDS
    rows, lrows = [], []
    for d in DATASETS:
        for ratio in RATIOS:
            for s in seeds:
                bs = bundles(d, ratio, s, log)
                key = f"{d}_open{int(round(100 * ratio))}_s{s}"  # known set differs per seed -> own option sets
                extra = {"dataset": d, "known_ratio": ratio, "oos_rate_test": float((bs["bpdl"]["y_test"] < 0).mean())}
                for m, b in bs.items():
                    N = b["S_test"].shape[1]
                    r, _ = ks.evaluate_bundle(b, key, m, s, k_grid(N), ("random",), eps_list=(0.05,),
                                              K_cals=[N, 4], extra=extra)
                    rows += r
                    lrows += ltt_rows(b, key, m, s, extra)
                log.info(f"{d} ratio {ratio} seed {s} done")
    pd.DataFrame(rows).to_csv(RESULTS / f"open_intent{q}.csv", index=False)
    pd.DataFrame(lrows).to_csv(RESULTS / f"open_intent_ltt{q}.csv", index=False)
    log.info("written")
