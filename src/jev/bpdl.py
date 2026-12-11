"""Bounded Parallel Decision Layer (BPDL): an open, reproducible Jev-paradigm decision layer.

Given a state x and a caller-supplied option set O = {o_1..o_K} (options given as TEXT at request
time), BPDL scores every (x, o_k) pair independently and in parallel with a shared scorer
network, and exposes two primitives that mirror Jev's typed outputs:

  Choice : p_k = softmax_k(s(x, o_k) / T)      (jointly normalised over the option set)
  Noul   : q_k = sigmoid(t(x, o_k))            (independent Bernoulli "x is an instance of o_k")

Decision rule (hybrid, default): select k* = argmax_k s(x, o_k); accept iff q_{k*} >= tau,
otherwise escalate (to a generator / human).

Key structural property (Prop. 1 in the paper): s(x,o_k) and t(x,o_k) depend only on the pair,
so q_{k*} is invariant to the size and composition of O once k* is fixed, whereas p_{k*} is not:
p_{k*} = 1 / (1 + sum_{j != k*} exp((s_j - s_{k*})/T)) decreases whenever a distractor is added,
and is always >= 1/K.

Training: episodic, K-randomised. Every mini-batch samples K ~ logUniform{2..N}; each example
sees its gold option plus K-1 random distractors (OOS examples: K random options, no gold).
Loss = CE_choice (in-scope only) + lambda * [BCE(t_gold, 1) + mean_j BCE(t_j, 0)].

Ablation switches (all default to the full model):
  episodic=False       -> always train on the full option set (standard classifier regime)
  lambda_noul=0        -> no Noul head training (acceptance must use Choice confidence)
  lambda_choice=0      -> no Choice loss (ranking by Noul logit)
  use_oos_train=False  -> drop OOS training examples
  interaction='dot'    -> bi-encoder dot product instead of the pairwise interaction MLP
  option_mode='learned'-> learned per-label embeddings instead of option-text encoding
                          (= a conventional classification head; cannot take unseen options)
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BPDLConfig:
    d: int = 256
    hidden: int = 512
    scorer_hidden: int = 256
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 128
    max_epochs: int = 60
    patience: int = 10
    lambda_noul: float = 1.0
    lambda_choice: float = 1.0
    episodic: bool = True
    use_oos_train: bool = True
    interaction: str = "mlp"  # 'mlp' | 'dot'
    option_mode: str = "text"  # 'text' | 'learned'
    K_min: int = 2
    p_full: float = 0.0  # probability that an episode uses the full option set
    cosine_lr: bool = True


def _tower(D, H, d, p):
    return nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, d), nn.LayerNorm(d))


class BPDL(nn.Module):
    def __init__(self, D_in: int, n_train_labels: int, cfg: BPDLConfig):
        super().__init__()
        self.cfg = cfg
        self.enc_x = _tower(D_in, cfg.hidden, cfg.d, cfg.dropout)
        if cfg.option_mode == "text":
            self.enc_o = _tower(D_in, cfg.hidden, cfg.d, cfg.dropout)
        else:
            self.label_emb = nn.Embedding(n_train_labels, cfg.d)
        if cfg.interaction == "mlp":
            # Pairwise interaction MLP over [u, v, u*v, |u-v|]; the first layer is written in
            # factorised form (mathematically identical to one Linear on the concatenation) so the
            # u- and v-only terms are computed once per input / once per option.
            Hs = cfg.scorer_hidden
            self.W_u = nn.Linear(cfg.d, Hs)
            self.W_v = nn.Linear(cfg.d, Hs, bias=False)
            self.W_m = nn.Linear(cfg.d, Hs, bias=False)
            self.W_a = nn.Linear(cfg.d, Hs, bias=False)
            self.head = nn.Sequential(nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(Hs, 2))
        else:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
            self.noul_ab = nn.Parameter(torch.tensor([10.0, -5.0]))

    def encode_options(self, o_feat=None, o_ids=None):
        if self.cfg.option_mode == "text":
            return self.enc_o(o_feat)
        return self.label_emb(o_ids)

    def pair_scores(self, u, v):
        """u: (B, d); v: (B, K, d) or (K, d) shared -> (s, t) each (B, K)."""
        if self.cfg.interaction == "mlp":
            hv = self.W_v(v)  # (K, Hs) or (B, K, Hs)
            if v.dim() == 2:
                v = v.unsqueeze(0).expand(u.shape[0], -1, -1)
                hv = hv.unsqueeze(0)
            uu = u.unsqueeze(1).expand_as(v)
            h = self.W_u(u).unsqueeze(1) + hv + self.W_m(uu * v) + self.W_a((uu - v).abs())
            out = self.head(h)
            return out[..., 0], out[..., 1]
        if v.dim() == 2:
            v = v.unsqueeze(0).expand(u.shape[0], -1, -1)
        uu = u.unsqueeze(1).expand_as(v)
        cos = F.cosine_similarity(uu, v, dim=-1)
        return self.logit_scale.exp() * cos, self.noul_ab[0] * cos + self.noul_ab[1]


def _t(x):
    return torch.as_tensor(x, dtype=torch.float32)


def train_bpdl(Xtr, ytr, Xva, yva, label_feat, cfg: BPDLConfig, seed: int, log=None):
    """Train on cached backbone features. y = label index or -1 (OOS). Returns (model, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = label_feat.shape[0]
    model = BPDL(Xtr.shape[1], N, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    keep = np.ones(len(ytr), bool) if cfg.use_oos_train else ytr >= 0
    Xtr_t, ytr_n = _t(Xtr[keep]), ytr[keep]
    L_t = _t(label_feat)
    ids_all = torch.arange(N)
    steps_per_ep = math.ceil(len(ytr_n) / cfg.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs * steps_per_ep) if cfg.cosine_lr else None
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(cfg.max_epochs):
        model.train()
        perm = rng.permutation(len(ytr_n))
        tot = 0.0
        for s in range(0, len(perm), cfg.batch):
            b = perm[s : s + cfg.batch]
            yb = ytr_n[b]
            B = len(b)
            if cfg.episodic and rng.random() >= cfg.p_full:
                K = int(round(math.exp(rng.uniform(math.log(cfg.K_min), math.log(N)))))
                K = max(cfg.K_min, min(K, N))
            else:
                K = N
            if K == N:
                sets = np.tile(np.arange(N), (B, 1))
            else:
                # vectorised: random keys, gold forced to the front (OOS rows: no gold)
                r = rng.random((B, N))
                ins_rows = np.where(yb >= 0)[0]
                r[ins_rows, yb[ins_rows]] = -1.0
                sets = np.argsort(r, axis=1)[:, :K]
            sets_t = torch.as_tensor(sets)
            V_all = model.encode_options(L_t, ids_all)  # (N, d)
            v = V_all[sets_t]  # (B, K, d)
            u = model.enc_x(Xtr_t[b])
            sc, tn = model.pair_scores(u, v)
            pos = torch.as_tensor(sets == yb[:, None])  # (B, K)
            ins = torch.as_tensor(yb >= 0)
            loss = torch.zeros(())
            if cfg.lambda_choice > 0 and ins.any():
                tgt = pos[ins].float().argmax(1)
                loss = loss + cfg.lambda_choice * F.cross_entropy(sc[ins], tgt)
            if cfg.lambda_noul > 0:
                posf = pos.float()
                bce = F.binary_cross_entropy_with_logits(tn, posf, reduction="none")
                pos_term = (bce * posf).sum(1)  # 0 for OOS rows
                neg_term = (bce * (1 - posf)).sum(1) / (1 - posf).sum(1).clamp(min=1)
                loss = loss + cfg.lambda_noul * (pos_term + neg_term).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot += float(loss.detach()) * B
        S_va, T_va = predict_full(model, Xva, label_feat)
        rank = S_va if cfg.lambda_choice > 0 else T_va
        m = yva >= 0
        acc = float((rank[m].argmax(1) == yva[m]).mean())
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_acc_fullset": acc})
        if log:
            log.info(f"seed={seed} ep={ep} loss={tot/len(perm):.4f} val_acc={acc:.4f}")
        if acc > best + 1e-6:
            best, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


@torch.no_grad()
def predict_full(model: BPDL, X, label_feat, chunk: int = 256):
    """Score every item against every option (n, N). Because pair scores are independent of the
    other options, any option set's scores are an exact column subset of these matrices."""
    model.eval()
    N = label_feat.shape[0]
    V = model.encode_options(_t(label_feat), torch.arange(N))
    S = np.zeros((len(X), N), np.float32)
    T = np.zeros((len(X), N), np.float32)
    for s in range(0, len(X), chunk):
        u = model.enc_x(_t(X[s : s + chunk]))
        sc, tn = model.pair_scores(u, V)
        S[s : s + chunk], T[s : s + chunk] = sc.numpy(), tn.numpy()
    return S, T


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def config_dict(cfg: BPDLConfig) -> dict:
    return asdict(cfg)
