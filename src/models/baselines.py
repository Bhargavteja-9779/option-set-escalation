"""Discriminative baselines. Each returns an (n, N) matrix of Choice logits over the full label
set (restricted to any option set at evaluation), and, where the model has one, an (n, N)
matrix of independent per-label (Noul-like) logits.

Hyper-parameters for B1-B5 are selected on the validation split (in-scope accuracy at the full
set) from small, pre-declared grids, so the baselines are tuned, not weakened.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

GRID_C = [0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
GRID_K = [3, 5, 10, 25]


def _val_acc(S, y):
    m = y >= 0
    return float((S[m].argmax(1) == y[m]).mean())


def tfidf_lr(tr_text, ytr, va_text, yva, te_texts: dict, N, word_min_df: int = 1):
    """B1: word 1-2gram + char 2-4gram TF-IDF, multinomial logistic regression."""
    from scipy.sparse import hstack

    m = ytr >= 0
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=word_min_df)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2)
    tr = [t for t, k in zip(tr_text, m) if k]
    Xtr = hstack([wv.fit_transform(tr), cv.fit_transform(tr)]).tocsr()
    tf = lambda t: hstack([wv.transform(t), cv.transform(t)]).tocsr()  # noqa: E731
    Xva = tf(va_text)
    best = None
    for C in GRID_C:
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(Xtr, ytr[m])
        a = _val_acc(_full(clf.decision_function(Xva), clf.classes_, N), yva)
        if best is None or a > best[0]:
            best = (a, C, clf)
    clf = best[2]
    out = {k: _full(clf.decision_function(tf(v)), clf.classes_, N) for k, v in te_texts.items()}
    out["val"] = _full(clf.decision_function(Xva), clf.classes_, N)
    return out, {"C": best[1], "val_acc": best[0]}


def _full(dec, classes, N):
    S = np.full((dec.shape[0], N), -1e4, np.float32)
    S[:, classes] = dec
    return S


def feat_lr(Xtr, ytr, Xva, yva, Xte: dict, N):
    """B2: conventional linear classification head on frozen backbone features."""
    m = ytr >= 0
    sc = StandardScaler().fit(Xtr[m])
    best = None
    for C in GRID_C:
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(sc.transform(Xtr[m]), ytr[m])
        a = _val_acc(_full(clf.decision_function(sc.transform(Xva)), clf.classes_, N), yva)
        if best is None or a > best[0]:
            best = (a, C, clf)
    clf = best[2]
    out = {k: _full(clf.decision_function(sc.transform(v)), clf.classes_, N) for k, v in Xte.items()}
    out["val"] = _full(clf.decision_function(sc.transform(Xva)), clf.classes_, N)
    return out, {"C": best[1], "val_acc": best[0]}


def feat_ovr(Xtr, ytr, Xva, yva, Xte: dict, N, C: float):
    """B3: one-vs-rest sigmoid classifiers (DOC-style open classification, Shu et al., 2017).
    OOS training items (if any) are negatives for every label. Returns per-label logits."""
    sc = StandardScaler().fit(Xtr)
    Y = np.zeros((len(ytr), N), int)
    Y[ytr >= 0, ytr[ytr >= 0]] = 1
    clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000), n_jobs=1)
    clf.fit(sc.transform(Xtr), Y)
    out = {k: clf.decision_function(sc.transform(v)).astype(np.float32) for k, v in Xte.items()}
    out["val"] = clf.decision_function(sc.transform(Xva)).astype(np.float32)
    return out, {"C": C}


def knn(Xtr, ytr, Xva, yva, Xte: dict, N):
    """B5: cosine k-nearest-neighbour vote (logits = log of smoothed vote shares)."""
    m = ytr >= 0
    A = Xtr[m] / np.linalg.norm(Xtr[m], axis=1, keepdims=True)
    ya = ytr[m]

    def scores(X, k):
        B = X / np.linalg.norm(X, axis=1, keepdims=True)
        out = np.zeros((len(X), N), np.float32)
        for s in range(0, len(X), 512):
            sim = B[s : s + 512] @ A.T
            nn_idx = np.argpartition(-sim, k, axis=1)[:, :k]
            for i, row in enumerate(nn_idx):
                np.add.at(out[s + i], ya[row], sim[i, row])
        return np.log(out / k + 1e-3)

    best = None
    for k in GRID_K:
        a = _val_acc(scores(Xva, k), yva)
        if best is None or a > best[0]:
            best = (a, k)
    k = best[1]
    out = {kk: scores(v, k) for kk, v in Xte.items()}
    out["val"] = scores(Xva, k)
    return out, {"k": k, "val_acc": best[0]}


def prototype_zero_shot(X: dict, label_feat):
    """B6: training-free option-text prototype matching (cosine to the option-text embedding),
    i.e. an embedding 'semantic router'. Works for unseen option sets."""
    L = label_feat - label_feat.mean(0)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    out = {}
    for k, v in X.items():
        Z = v - label_feat.mean(0)
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        out[k] = (Z @ L.T).astype(np.float32)
    return out


class _MLP(nn.Module):
    def __init__(self, D, H, N, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, 256), nn.LayerNorm(256),
                                 nn.GELU(), nn.Linear(256, N))

    def forward(self, x):
        return self.net(x)


def mlp_head(Xtr, ytr, Xva, yva, Xte: dict, N, seed, epochs=30, patience=5, lr=1e-3, batch=128):
    """B4: 2-hidden-layer softmax MLP head on frozen features (same widths/optimiser as BPDL)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ytr >= 0
    X, y = torch.tensor(Xtr[m]), torch.tensor(ytr[m])
    model = _MLP(X.shape[1], 512, N, 0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(y))
        for s in range(0, len(perm), batch):
            b = perm[s : s + batch]
            loss = F.cross_entropy(model(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            a = _val_acc(model(torch.tensor(Xva)).numpy(), yva)
        if a > best + 1e-6:
            best, state, bad = a, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        out = {k: model(torch.tensor(v)).numpy() for k, v in Xte.items()}
        out["val"] = model(torch.tensor(Xva)).numpy()
    return out, {"val_acc": best, "n_params": sum(p.numel() for p in model.parameters())}
