"""Shared experiment plumbing: data+features loading and cached per-method score matrices.

A "score bundle" for (method, dataset, seed) is an .npz with, for split in {val, test}:
  S_<split>: (n, N) Choice logits;  T_<split>: (n, N) independent Noul logits (if available)
plus y_<split>. Every evaluation (K-scaling, thresholds, robustness...) consumes these bundles,
so all methods are evaluated on exactly the same items and option sets.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import load_dataset, subsample  # noqa: E402
from src.jev.bpdl import BPDLConfig, n_params, predict_full, train_bpdl  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.models.backbone import featurize  # noqa: E402
from src.preprocessing.text import humanize_label  # noqa: E402
from src.utils import RESULTS, SEEDS, get_logger, save_json, set_seed  # noqa: E402

SCORES = RESULTS / "scores"
MODE = {"quick": False, "calsplit": False}
CAL_SPLIT_SEED = 13


def split_validation(ds, seed=CAL_SPLIT_SEED):
    """Revision protocol (v2): divide the validation split once, stratified by label (OOS = -1 is its own
    stratum), into half A ("val": early stopping, hyperparameters, calibrators, candidate thresholds) and
    half B ("cal": threshold fitting only; never seen by training, model selection or calibrator fitting)."""
    v = ds["splits"]["val"]
    y = np.asarray(v["y"])
    rng = np.random.default_rng(seed)
    a_idx, b_idx = [], []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        rng.shuffle(idx)
        h = len(idx) // 2
        a_idx += list(idx[:h]); b_idx += list(idx[h:])
    a_idx, b_idx = np.sort(a_idx), np.sort(b_idx)
    pick = lambda d, ii: {k: ([d[k][i] for i in ii] if isinstance(d[k], list) else np.asarray(d[k])[ii]) for k in d}
    ds = dict(ds)
    ds["splits"] = {**ds["splits"], "val": pick(v, a_idx), "cal": pick(v, b_idx)}
    return ds

BPDL_VARIANTS = {
    "bpdl": {},
    "bpdl_fullset": {"episodic": False},
    "bpdl_no_noul": {"lambda_noul": 0.0},
    "bpdl_no_choice": {"lambda_choice": 0.0},
    "bpdl_no_oos": {"use_oos_train": False},
    "bpdl_dot": {"interaction": "dot"},
    "bpdl_learned": {"option_mode": "learned"},
}


def option_texts(ds):
    """Option text shown to option-aware models: label name (humanised) or, if provided, a description."""
    return ds.get("option_text") or [humanize_label(l) for l in ds["labels"]]


def get_data(name, backbone="smollm2"):
    ds = load_dataset(name)
    if MODE["quick"]:
        ds = subsample(ds, {"train": 1500, "val": 400, "test": 600})
    if MODE["calsplit"]:
        ds = split_validation(ds)
    feats = {s: featurize(d["text"], backbone) for s, d in ds["splits"].items()}
    lab = featurize(option_texts(ds), backbone)
    # Decoder LMs have a few "massive activation" dimensions (|x| up to ~2.5e4 here); all
    # features are z-scored with statistics of the TRAINING utterances only (no test leakage).
    mu, sd = feats["train"].mean(0), feats["train"].std(0) + 1e-6
    feats = {s: ((f - mu) / sd).astype(np.float32) for s, f in feats.items()}
    lab = ((lab - mu) / sd).astype(np.float32)
    return ds, feats, lab


def bundle_path(method, dname, seed, tag=""):
    q = "_quick" if MODE["quick"] else ""
    v2 = "_v2" if MODE["calsplit"] else ""
    return SCORES / f"{method}__{dname}__s{seed}{tag}{v2}{q}.npz"


def run_bpdl(variant, dname, seed, backbone="smollm2", tag="", train_frac=1.0, cfg_over=None):
    p = bundle_path(variant, dname, seed, tag)
    if p.exists():
        return dict(np.load(p))
    log = get_logger(f"train_{variant}_{dname}{tag}")
    ds, F, L = get_data(dname, backbone)
    cfg = BPDLConfig(**{**BPDL_VARIANTS[variant], **(cfg_over or {})})
    if MODE["quick"]:
        cfg.max_epochs = 3
    set_seed(seed)
    ytr = ds["splits"]["train"]["y"]
    Xtr = F["train"]
    if train_frac < 1.0:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(ytr), int(train_frac * len(ytr)), replace=False))
        Xtr, ytr = Xtr[idx], ytr[idx]
    t0 = time.time()
    model, hist = train_bpdl(Xtr, ytr, F["val"], ds["splits"]["val"]["y"], L, cfg, seed, log)
    train_s = time.time() - t0
    out = {}
    for s in [k for k in ["val", "cal", "test"] if k in F]:
        S, T = predict_full(model, F[s], L)
        out[f"S_{s}"], out[f"T_{s}"], out[f"y_{s}"] = S, T, ds["splits"][s]["y"]
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    save_json({"hist": hist, "train_seconds": train_s, "n_params": n_params(model), "cfg": cfg.__dict__},
              p.with_suffix(".json"))
    if variant == "bpdl" and not tag:
        import torch

        torch.save(model.state_dict(), p.with_suffix(".pt"))
    return out


def run_baselines(dname, backbone="smollm2"):
    """Deterministic baselines (1 run) + MLP head (5 seeds). Returns nothing; writes bundles."""
    log = get_logger(f"baselines_{dname}")
    ds, F, L = get_data(dname, backbone)
    sp = ds["splits"]
    N = len(ds["labels"])
    ys = {s: sp[s]["y"] for s in sp}

    def save(method, seed, S, T=None, meta=None):
        p = bundle_path(method, dname, seed)
        out = {}
        for s in [k for k in ["val", "cal", "test"] if k in S]:
            out[f"S_{s}"], out[f"y_{s}"] = S[s], ys[s]
            if T is not None:
                out[f"T_{s}"] = T[s]
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **out)
        save_json(meta or {}, p.with_suffix(".json"))

    if not bundle_path("tfidf_lr", dname, 0).exists():
        t0 = time.time()
        # MetaTool: word min_df=2 so the 199-class model fits in 8 GB RAM (DEVIATIONS.md item 9)
        S, meta = B.tfidf_lr(sp["train"]["text"], ys["train"], sp["val"]["text"], ys["val"], {k: sp[k]["text"] for k in ("test", "cal") if k in sp}, N,
                             word_min_df=2 if dname == "metatool" else 1)
        meta["train_seconds"] = time.time() - t0
        save("tfidf_lr", 0, S, meta=meta)
        log.info(f"tfidf_lr {meta}")
    if not bundle_path("feat_lr", dname, 0).exists():
        t0 = time.time()
        S, meta = B.feat_lr(F["train"], ys["train"], F["val"], ys["val"], {k: F[k] for k in ("test", "cal") if k in F}, N)
        meta["train_seconds"] = time.time() - t0
        save("feat_lr", 0, S, meta=meta)
        log.info(f"feat_lr {meta}")
        t0 = time.time()
        T, meta2 = B.feat_ovr(F["train"], ys["train"], F["val"], ys["val"], {k: F[k] for k in ("test", "cal") if k in F}, N, C=meta["C"])
        meta2["train_seconds"] = time.time() - t0
        save("feat_ovr", 0, T, T=T, meta=meta2)  # Choice = argmax of OvR logits; Noul = OvR sigmoid
        log.info(f"feat_ovr {meta2}")
    if not bundle_path("knn", dname, 0).exists():
        S, meta = B.knn(F["train"], ys["train"], F["val"], ys["val"], {k: F[k] for k in ("test", "cal") if k in F}, N)
        save("knn", 0, S, meta=meta)
        log.info(f"knn {meta}")
    if not bundle_path("prototype", dname, 0).exists():
        S = B.prototype_zero_shot({k: F[k] for k in ("val", "test", "cal") if k in F}, L)
        save("prototype", 0, S, T=S)
    for seed in (SEEDS if not MODE["quick"] else SEEDS[:1]):
        if not bundle_path("mlp", dname, seed).exists():
            set_seed(seed)
            t0 = time.time()
            S, meta = B.mlp_head(F["train"], ys["train"], F["val"], ys["val"], {k: F[k] for k in ("test", "cal") if k in F}, N, seed,
                                 epochs=3 if MODE["quick"] else 30)
            meta["train_seconds"] = time.time() - t0
            save("mlp", seed, S, meta=meta)
            log.info(f"mlp seed {seed} {meta}")


def load_bundle(method, dname, seed, tag=""):
    return dict(np.load(bundle_path(method, dname, seed, tag)))


METHOD_SEEDS = {"tfidf_lr": [0], "feat_lr": [0], "feat_ovr": [0], "knn": [0], "prototype": [0]}


def seeds_for(method):
    if MODE["quick"]:
        return METHOD_SEEDS.get(method, SEEDS[:1])
    return METHOD_SEEDS.get(method, SEEDS)


def standardizer(dname, backbone="smollm2"):
    """(mu, sd) of the source dataset's TRAINING features (the statistics the model was trained with)."""
    ds = load_dataset(dname)
    if MODE["quick"]:
        ds = subsample(ds, {"train": 1500, "val": 400, "test": 600})
    Xtr = featurize(ds["splits"]["train"]["text"], backbone)
    return Xtr.mean(0), Xtr.std(0) + 1e-6


def load_bpdl_model(dname, seed, variant="bpdl", cfg_over=None):
    """Re-instantiate a trained main BPDL model from its saved state dict."""
    import torch

    from src.jev.bpdl import BPDL

    p = bundle_path(variant, dname, seed).with_suffix(".pt")
    state = torch.load(p, map_location="cpu")
    cfg = BPDLConfig(**{**BPDL_VARIANTS[variant], **(cfg_over or {})})
    D = state["enc_x.0.weight"].shape[1]
    n_lab = state["label_emb.weight"].shape[0] if "label_emb.weight" in state else 1
    m = BPDL(D, n_lab, cfg)
    m.load_state_dict(state)
    m.eval()
    return m


def score_with_model(model, X_std, L_std):
    return predict_full(model, X_std, L_std)
