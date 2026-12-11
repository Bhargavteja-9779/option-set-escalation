"""Filtered supplementary tables (tables/supp_*.csv) from full result tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import RESULTS, TABLES  # noqa: E402

t = pd.read_csv(TABLES / "table10_gate_exploratory.csv")
t[(t.eps == 0.05)].drop(columns=["eps"]).to_csv(TABLES / "supp_S10_gate.csv", index=False)

t = pd.read_csv(TABLES / "statistics_threshold_transfer.csv")
cols = ["dataset", "eps", "test", "comparison", "mean_violation_other", "mean_violation_noul_platt", "n_pairs", "wilcoxon_p", "holm_p"]
t = t[[c for c in cols if c in t.columns]].copy()
for c in ["mean_violation_other", "mean_violation_noul_platt"]:
    t[c] = t[c].map(lambda v: f"{v:.3f}")
for c in ["wilcoxon_p", "holm_p"]:
    t[c] = t[c].map(lambda v: f"{v:.2g}")
SHORT = {"pre-registered H1/H2: downward transfer, prior-matched pool, risk violation": "PR: down, violation",
         "downward, coverage": "PH: down, coverage", "upward (tau at K=4), risk violation": "PH: up, violation",
         "downward, OOS-heavy pool, risk violation": "PH: down OOS-heavy, violation"}
t["test"] = t["test"].map(lambda v: SHORT.get(v, v))
t["comparison"] = t["comparison"].str.replace(" vs noul_platt", "")
t = t[t.eps == 0.05]
t.rename(columns={"mean_violation_other": "mean (first signal)", "mean_violation_noul_platt": "mean (Noul+Platt)",
                  "comparison": "signal vs Noul+Platt"}).to_csv(
    TABLES / "supp_S4_transfer_stats.csv", index=False)

for name, out, fmt in [("statistics_main_accuracy", "supp_S3_main_stats", 3), ("statistics_llm", "supp_S6_llm_stats", 3),
                       ("statistics_ablation", "supp_S7_ablation_stats", 3), ("statistics_gate_exploratory", "supp_S15_gate_stats", 3)]:
    p = TABLES / f"{name}.csv"
    if not p.exists():
        continue
    t = pd.read_csv(p)
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda v: f"{v:.2g}" if ("p" in c.split("_") or c.endswith("_p") or "holm" in c) else f"{v:.{fmt}f}")
    t.to_csv(TABLES / f"{out}.csv", index=False)

ss = pd.read_csv(RESULTS / "sampling_sensitivity.csv")
ss = ss[ss.method == "bpdl"]
N = {"clinc150": 150, "banking77": 77, "hwu64": 65, "metatool": 199}
rows = []
for (d, pool), z in ss.groupby(["dataset", "pool"]):
    for K, Kc in [(2, N[d]), (N[d], 4)]:
        for sig in ["choice_ts", "noul_platt"]:
            w = z[(z.K == K) & (z.K_cal == Kc) & (z.signal == sig)].groupby("sampling_seed").risk.mean()
            rows.append({"dataset": d, "pool": pool, "K (deploy)": K, "K_cal": Kc, "signal": sig,
                         **{f"risk, sampling seed {k}": f"{v:.3f}" for k, v in w.items()}})
pd.DataFrame(rows).to_csv(TABLES / "supp_S14_sampling.csv", index=False)
print("supplementary tables written")

# S2b long-format threshold transfer (all signals, main methods)
rr = pd.read_csv(RESULTS / "raw_results.csv")
POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}
rows = []
for d in N:
    for m, sigs in [("bpdl", ["choice_msp", "choice_ts", "choice_kts", "maxlogit", "energy", "noul", "noul_platt"]),
                    ("feat_lr", ["choice_ts", "maxlogit"]), ("mlp", ["choice_ts", "maxlogit"]), ("feat_ovr", ["noul_platt"])]:
        for sig in sigs:
            b = rr[(rr.dataset == d) & (rr.method == m) & (rr.signal == sig) & (rr.pool == POOL[d]) & (rr.regime == "random") & (rr.eps == 0.05)]
            if b.empty:
                continue
            f = lambda K, Kc, col: f"{b[(b.K == K) & (b.K_cal == Kc)][col].mean():.3f}"
            rows.append({"dataset": d, "method": m, "signal": sig, "risk K=2 (τ@N)": f(2, N[d], "risk"),
                         "coverage K=2 (τ@N)": f(2, N[d], "coverage"), "risk K=8 (τ@N)": f(8, N[d], "risk"),
                         "risk K=N (τ@N)": f(N[d], N[d], "risk"), "risk K=N (τ@4)": f(N[d], 4, "risk"),
                         "coverage K=N (τ@4)": f(N[d], 4, "coverage")})
pd.DataFrame(rows).to_csv(TABLES / "supp_S2b_transfer_long.csv", index=False)
print("S2b written")

ss2 = pd.read_csv(TABLES / "seed_summary_fullK.csv")
ss2 = ss2[(ss2.signal == "choice_ts") & (~ss2.method.str.startswith("bpdl_"))]
pd.DataFrame({
    "dataset": ss2.dataset, "method": ss2.method, "seeds": ss2.n_seeds,
    "accuracy [95% CI]": [f"{a:.3f} [{l:.3f}, {h:.3f}]" if n > 1 else f"{a:.3f}" for a, l, h, n in
                          zip(ss2.acc_in_scope_mean, ss2.acc_in_scope_ci_lo, ss2.acc_in_scope_ci_hi, ss2.n_seeds)],
    "macro-F1": ss2.macro_f1_in_scope_mean.map(lambda v: f"{v:.3f}"),
    "ECE (Choice+TS)": ss2.ece_mean.map(lambda v: f"{v:.3f}"),
    "AURC": ss2.aurc_mean.map(lambda v: f"{v:.4f}"),
}).to_csv(TABLES / "supp_S2a_main_long.csv", index=False)
print("S2a written")

# S5 long: hard distractors
rows = []
for d in N:
    for m, sigs in [("bpdl", ["choice_ts", "choice_kts", "maxlogit", "noul_platt"]), ("feat_lr", ["choice_ts", "maxlogit"]), ("feat_ovr", ["noul_platt"])]:
        for sig in sigs:
            b = rr[(rr.dataset == d) & (rr.method == m) & (rr.signal == sig) & (rr.pool == POOL[d]) & (rr.regime == "hard") & (rr.eps == 0.05) & (rr.K_cal == N[d])]
            if b.empty:
                continue
            g = lambda K, c: f"{b[b.K == K][c].mean():.3f}"
            rows.append({"dataset": d, "method": m, "signal": sig, "accuracy K=2": g(2, "acc_in_scope"), "risk K=2": g(2, "risk"),
                         "accuracy K=8": g(8, "acc_in_scope"), "risk K=8": g(8, "risk")})
pd.DataFrame(rows).to_csv(TABLES / "supp_S5_hard_long.csv", index=False)
# S8 compact robustness
rb = pd.read_csv(RESULTS / "robustness.csv")
rows = []
for (d, pert, m), x in rb.groupby(["dataset", "perturb", "method"]):
    Nd = x.K.max()
    f = lambda K, sig, c: (lambda v: "–" if len(v) == 0 else f"{v[c].mean():.3f}")(x[(x.K == K) & (x.signal == sig) & (x.eps == 0.05)])
    rows.append({"dataset": d, "condition": pert, "method": m, "accuracy (full K)": f(Nd, "choice_ts", "acc_in_scope"),
                 "risk K=2, Choice+TS": f(2, "choice_ts", "risk"), "risk K=2, Noul+Platt": f(2, "noul_platt", "risk"),
                 "risk full K, Choice+TS": f(Nd, "choice_ts", "risk"), "risk full K, Noul+Platt": f(Nd, "noul_platt", "risk")})
pd.DataFrame(rows).to_csv(TABLES / "supp_S8_robust_long.csv", index=False)
# S9 rounded confusions
for d in N:
    p = TABLES / f"error_confusions_{d}.csv"
    if p.exists():
        t = pd.read_csv(p)
        t["option_text_cosine"] = t.option_text_cosine.map(lambda v: f"{v:.3f}")
        t["token_jaccard"] = t.token_jaccard.map(lambda v: f"{v:.2f}")
        t.drop(columns=["dataset"]).to_csv(TABLES / f"supp_S9_confusions_{d}.csv", index=False)
print("S5/S8/S9 written")
