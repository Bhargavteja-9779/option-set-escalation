"""Table, figure and numbers for Experiment 14 (open-intent OOS replication)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import FIGURES, RESULTS, TABLES  # noqa: E402
from src.visualization.plots import ENTITY_COLOR, INK, NICE, savefig, style  # noqa: E402

o = pd.read_csv(RESULTS / "open_intent.csv")
lt = pd.read_csv(RESULTS / "open_intent_ltt.csv")
o["Nk"] = o.groupby(["dataset", "known_ratio"]).K.transform("max")
DS = ["banking77", "hwu64"]
RAT = [0.75, 0.5]
NUM = {}


def put(k, v):
    NUM[k] = f"{v:.3f}" if isinstance(v, float) else str(v)


def sel(m, sig, K, Kc, d, r):
    z = o[(o.method == m) & (o.signal == sig) & (o.dataset == d) & (o.known_ratio == r) & (o.eps == 0.05)]
    K = z.Nk.iloc[0] if K == "N" else K
    Kc = z.Nk.iloc[0] if Kc == "N" else Kc
    return z[(z.K == K) & (z.K_cal == Kc)]


rows = []
for d in DS:
    for r in RAT:
        tag = f"{d}_{int(r * 100)}"
        z0 = o[(o.dataset == d) & (o.known_ratio == r)]
        row = {"dataset": NICE[d], "known intents": f"{int(r * 100)}%", "test OOS rate": f"{z0.oos_rate_test.mean():.2f}"}
        for sig, lab in [("choice_ts", "Choice + TS"), ("noul_platt", "Noul + Platt")]:
            a = sel("bpdl", sig, 2, "N", d, r)
            row[f"risk K=2 (τ@N), {lab}"] = f"{a.risk.mean():.3f} ± {a.risk.std():.3f}"
            put(f"oi_{tag}_{sig}_risk2", float(a.risk.mean()))
            put(f"oi_{tag}_{sig}_cov2", float(a.coverage.mean()))
            put(f"oi_{tag}_{sig}_auroc2", float(a.oos_auroc.mean()))
            u = sel("bpdl", sig, "N", 4, d, r)
            put(f"oi_{tag}_{sig}_riskup", float(u.risk.mean()))
        for sig, lab in [("choice_ts", "Choice + TS"), ("noul_platt", "Noul + Platt")]:
            a = sel("bpdl", sig, 2, "N", d, r)
            row[f"OOS AUROC K=2, {lab}"] = f"{a.oos_auroc.mean():.3f}"
        # baselines
        put(f"oi_{tag}_featlr_risk2", float(sel("feat_lr", "choice_ts", 2, "N", d, r).risk.mean()))
        put(f"oi_{tag}_featovr_risk2", float(sel("feat_ovr", "noul_platt", 2, "N", d, r).risk.mean()))
        row["risk K=2 (τ@N), LR head"] = NUM[f"oi_{tag}_featlr_risk2"]
        row["risk K=2 (τ@N), DOC-style"] = NUM[f"oi_{tag}_featovr_risk2"]
        put(f"oi_{tag}_oosrate", float(z0.oos_rate_test.mean()))
        # OOS acceptance at K = 2 (tau at N), from the LTT/remedies file (same thresholds as emp@N there use half B;
        # here we report the exp07 thresholds' acceptance instead via the ltt file's emp@N rows)
        for sig in ["choice_ts", "noul_platt"]:
            q = lt[(lt.method == "bpdl") & (lt.dataset == d) & (lt.known_ratio == r) & (lt.signal == sig)]
            put(f"oi_{tag}_{sig}_oosacc2", float(q[(q.K == 2) & (q.rule == "emp@N")].oos_accept_rate.mean()))
            k = q[q.rule == "ltt@K"]
            put(f"oi_{tag}_{sig}_lttK_viol", int((k.violation > 0).sum()))
            put(f"oi_{tag}_{sig}_lttK_cells", int(len(k)))
            put(f"oi_{tag}_{sig}_lttK_maxrisk", float(k.risk.max()))
            k2 = k[k.K == 2]
            put(f"oi_{tag}_{sig}_lttK_risk2", float(k2.risk.mean()))
        rows.append(row)
pd.DataFrame(rows).to_csv(TABLES / "ms_table_open_intent.csv", index=False)

# supplementary S19: all rules (half-B thresholds, exp13 protocol)
g = lt.groupby(["dataset", "known_ratio", "method", "signal", "rule"])
S19 = g.apply(lambda z: pd.Series({
    "violated cells": f"{int((z.violation > 0).sum())}/{len(z)}", "max risk": f"{z.risk.max():.3f}",
    "risk K=2": f"{z[z.K == 2].risk.mean():.3f}", "coverage K=2": f"{z[z.K == 2].coverage.mean():.3f}",
    "OOS accepted K=2": f"{z[z.K == 2].oos_accept_rate.mean():.3f}", "mean coverage": f"{z.coverage.mean():.3f}"})).reset_index()
S19["dataset"] = S19.dataset.map(lambda d: NICE[d])
S19["method"] = S19.method.map({"bpdl": "BPDL", "feat_lr": "LR head", "feat_ovr": "DOC-style"})
S19["known_ratio"] = S19.known_ratio.map(lambda r: f"{int(r * 100)}%")
S19 = S19[S19.signal.isin(["choice_ts", "noul_platt"]) & S19.rule.isin(["emp@N", "emp@4", "ltt@N", "ltt@K"])]
S19["signal"] = S19.signal.map({"choice_ts": "Choice + TS", "noul_platt": "Noul + Platt"})
S19.rename(columns={"known_ratio": "known"}).to_csv(TABLES / "supp_S19_open_intent.csv", index=False)

# aggregates for the text
_orates = [float(NUM[f"oi_{d}_{int(r * 100)}_oosrate"]) for d in DS for r in RAT]
put("oi_oosrate_min", min(_orates)); put("oi_oosrate_max", max(_orates))
b = o[(o.method == "bpdl") & (o.eps == 0.05)]
r2 = {sig: [float(NUM[f"oi_{d}_{int(r * 100)}_{sig}_risk2"]) for d in DS for r in RAT] for sig in ["choice_ts", "noul_platt"]}
put("oi_choice_risk2_min", min(r2["choice_ts"])); put("oi_choice_risk2_max", max(r2["choice_ts"]))
put("oi_noul_risk2_min", min(r2["noul_platt"])); put("oi_noul_risk2_max", max(r2["noul_platt"]))
au = {sig: [float(NUM[f"oi_{d}_{int(r * 100)}_{sig}_auroc2"]) for d in DS for r in RAT] for sig in ["choice_ts", "noul_platt"]}
put("oi_choice_auroc2_min", min(au["choice_ts"])); put("oi_choice_auroc2_max", max(au["choice_ts"]))
put("oi_noul_auroc2_min", min(au["noul_platt"])); put("oi_noul_auroc2_max", max(au["noul_platt"]))
up = [float(NUM[f"oi_{d}_{int(r * 100)}_{sig}_riskup"]) for d in DS for r in RAT for sig in ["choice_ts", "noul_platt"]]
put("oi_riskup_min", min(up)); put("oi_riskup_max", max(up))
oa = {sig: [float(NUM[f"oi_{d}_{int(r * 100)}_{sig}_oosacc2"]) for d in DS for r in RAT] for sig in ["choice_ts", "noul_platt"]}
put("oi_choice_oosacc2_min", min(oa["choice_ts"])); put("oi_choice_oosacc2_max", max(oa["choice_ts"]))
put("oi_noul_oosacc2_min", min(oa["noul_platt"])); put("oi_noul_oosacc2_max", max(oa["noul_platt"]))
for sig in ["choice_ts", "noul_platt"]:
    k = lt[(lt.method == "bpdl") & (lt.signal == sig) & (lt.rule == "ltt@K")]
    put(f"oi_lttK_{sig}_viol", int((k.violation > 0).sum())); put(f"oi_lttK_{sig}_cells", int(len(k)))
    put(f"oi_lttK_{sig}_maxrisk", float(k.risk.max()))
    n = lt[(lt.method == "bpdl") & (lt.signal == sig) & (lt.rule == "ltt@N")]
    put(f"oi_lttN_{sig}_viol", int((n.violation > 0).sum())); put(f"oi_lttN_{sig}_maxrisk", float(n.risk.max()))
    put(f"oi_lttN_{sig}_cov", float(n.coverage.mean()))

# figure: realised risk vs K for thresholds fitted at the full known set (validation has no OOS)
style()
fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
for ax, (d, r) in zip(axes, [(d, r) for d in DS for r in RAT]):
    for m, sig, ls in [("bpdl", "choice_ts", "-"), ("bpdl", "noul_platt", "-"), ("feat_lr", "choice_ts", "--"),
                       ("feat_ovr", "noul_platt", "--")]:
        z = o[(o.method == m) & (o.signal == sig) & (o.dataset == d) & (o.known_ratio == r) & (o.eps == 0.05) &
              (o.K_cal == o.Nk)].groupby("K").risk.agg(["mean", "std"]).reset_index()
        lab = {("bpdl", "choice_ts"): "BPDL, Choice + TS", ("bpdl", "noul_platt"): "BPDL, Noul + Platt",
               ("feat_lr", "choice_ts"): "LR head, Choice + TS", ("feat_ovr", "noul_platt"): "DOC-style, Noul + Platt"}[(m, sig)]
        col = ENTITY_COLOR[sig] if m == "bpdl" else ENTITY_COLOR[m]
        ax.plot(z.K, z["mean"], ls=ls, marker="o", color=col, label=lab)
        if m == "bpdl":
            ax.fill_between(z.K, z["mean"] - z["std"].fillna(0), z["mean"] + z["std"].fillna(0), color=col, alpha=0.15, lw=0)
    ax.axhline(0.05, color=INK, lw=1, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_title(f"{NICE[d]}, {int(r * 100)}% known", fontsize=10)
    ax.set_xlabel("Option-set size K")
    _nk = int(o[(o.dataset == d) & (o.known_ratio == r)].Nk.iloc[0])
    _t = [2, 4, 8, 16, 32] + ([_nk] if _nk > 32 else [])
    ax.set_xticks(_t)
    ax.set_xticklabels([str(t) for t in _t], fontsize=8.5)
    ax.minorticks_off()
axes[0].set_ylabel("Realised selective risk\n(τ fitted at the full known set)")
fig.tight_layout()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=9)
savefig(fig, FIGURES / "fig20_open_intent.png")

allnum = json.load(open(RESULTS / "manuscript_numbers.json"))
allnum.update(NUM)
json.dump(allnum, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print(pd.DataFrame(rows).to_string())
print({k: v for k, v in NUM.items() if not k.startswith("oi_banking") and not k.startswith("oi_hwu")})
