"""Dataset loaders for CLINC150 (with out-of-scope), BANKING77 and HWU64.

Every loader returns a dict:
  {"name", "labels": [str], "splits": {"train"|"val"|"test": {"text": [...], "y": np.ndarray}}}
where y is an index into labels, or -1 for out-of-scope (OOS) inputs (CLINC150 only).

Raw files are fetched by scripts/download_data.py from the authors' public GitHub repositories.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.text import normalize
from src.utils import DATA_RAW

SPLIT_SEED = 0  # fixed seed for the splits we have to create ourselves (BANKING77 val, HWU64)


def _pack(texts, labels, label_list):
    idx = {l: i for i, l in enumerate(label_list)}
    y = np.array([idx[l] if l is not None else -1 for l in labels], dtype=np.int64)
    return {"text": list(texts), "y": y}


def load_clinc150():
    d = json.load(open(DATA_RAW / "clinc150_data_full.json"))
    labels = sorted({lab for _, lab in d["train"]})
    splits = {}
    for s in ["train", "val", "test"]:
        items = d[s] + d[f"oos_{s}"]
        texts = [t for t, _ in items]
        labs = [lab if lab != "oos" else None for _, lab in items]
        splits[s] = _pack(texts, labs, labels)
    return {"name": "clinc150", "labels": labels, "splits": splits}


def load_banking77():
    tr = pd.read_csv(DATA_RAW / "banking77_train.csv")
    te = pd.read_csv(DATA_RAW / "banking77_test.csv")
    labels = sorted(tr["category"].unique())
    tr_df, va_df = train_test_split(tr, test_size=0.1, random_state=SPLIT_SEED, stratify=tr["category"])
    splits = {
        "train": _pack(tr_df["text"], tr_df["category"], labels),
        "val": _pack(va_df["text"], va_df["category"], labels),
        "test": _pack(te["text"], te["category"], labels),
    }
    return {"name": "banking77", "labels": labels, "splits": splits}


def load_hwu64():
    """HWU64 from the raw annotated CSV (Liu et al., 2019).

    Items flagged irrelevant (status IRR / IRR_XL) are removed. Texts are de-duplicated after
    normalisation *before* splitting, and texts that appear with conflicting labels are dropped,
    so no normalised text can occur in more than one split. The split is stratified 70/10/20
    with a fixed seed.
    """
    df = pd.read_csv(DATA_RAW / "hwu64_raw.csv", sep=";")
    df = df[~df["status"].isin(["IRR", "IRR_XL"])].copy()
    df = df.dropna(subset=["answer"])
    df["label"] = df["scenario"].str.strip() + "_" + df["intent"].str.strip()
    df["norm"] = df["answer"].astype(str).map(normalize)
    conflict = df.groupby("norm")["label"].nunique()
    df = df[df["norm"].map(conflict) == 1]
    df = df.drop_duplicates("norm")
    counts = df["label"].value_counts()
    df = df[df["label"].map(counts) >= 25]  # remove extremely rare labels (cannot be stratified)
    labels = sorted(df["label"].unique())
    tr, te = train_test_split(df, test_size=0.2, random_state=SPLIT_SEED, stratify=df["label"])
    tr, va = train_test_split(tr, test_size=0.125, random_state=SPLIT_SEED, stratify=tr["label"])
    splits = {s: _pack(x["answer"].astype(str), x["label"], labels) for s, x in [("train", tr), ("val", va), ("test", te)]}
    return {"name": "hwu64", "labels": labels, "splits": splits}


def load_metatool():
    """MetaTool ToolE single-tool queries (Huang et al., 2024; MIT licence): LLM-agent tool selection.

    Options are the tools' natural-language descriptions ("<name>: <description>"). Exact duplicate
    queries are removed before splitting (conflicting-label duplicates dropped entirely); stratified
    70/10/20 split with a fixed seed. There are no out-of-scope queries.
    """
    import json as _json

    df = pd.read_csv(DATA_RAW / "metatool_all_clean_data.csv").dropna()
    des = _json.load(open(DATA_RAW / "metatool_plugin_des.json"))
    df["norm"] = df["Query"].astype(str).map(normalize)
    conflict = df.groupby("norm")["Tool"].nunique()
    df = df[df["norm"].map(conflict) == 1].drop_duplicates("norm")
    labels = sorted(df["Tool"].unique())
    tr, te = train_test_split(df, test_size=0.2, random_state=SPLIT_SEED, stratify=df["Tool"])
    tr, va = train_test_split(tr, test_size=0.125, random_state=SPLIT_SEED, stratify=tr["Tool"])
    splits = {s: _pack(x["Query"].astype(str), x["Tool"], labels) for s, x in [("train", tr), ("val", va), ("test", te)]}
    option_text = [f"{l}: {des[l]}" for l in labels]
    return {"name": "metatool", "labels": labels, "splits": splits, "option_text": option_text}


LOADERS = {"clinc150": load_clinc150, "banking77": load_banking77, "hwu64": load_hwu64, "metatool": load_metatool}


def load_dataset(name: str):
    return LOADERS[name]()


def subsample(ds, n_per_split: dict, seed: int = 0):
    """Stratification-free random subsample (used only by --mode quick)."""
    rng = np.random.default_rng(seed)
    out = {"name": ds["name"], "labels": ds["labels"], "splits": {}}
    if "option_text" in ds:
        out["option_text"] = ds["option_text"]
    for s, d in ds["splits"].items():
        n = min(n_per_split.get(s, len(d["y"])), len(d["y"]))
        idx = np.sort(rng.choice(len(d["y"]), size=n, replace=False))
        out["splits"][s] = {"text": [d["text"][i] for i in idx], "y": d["y"][idx]}
    return out
