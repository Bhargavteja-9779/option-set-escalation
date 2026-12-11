"""Tables, figure and manuscript numbers for Experiment 13 (remedies). Run after manuscript_numbers.py."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import FIGURES, RESULTS, TABLES  # noqa: E402
from src.visualization.plots import INK, NICE, PALETTE, savefig, style  # noqa: E402

EPS = 0.05
DS = ["clinc150", "banking77", "hwu64", "metatool"]
RULES = ["emp@N", "ltt@N", "emp@4", "ltt@4", "emp@K", "ltt@K"]
RULE_NICE = {"emp@N": "Empirical, K = N", "emp@4": "Empirical, K = 4", "ltt@N": "LTT, K = N", "ltt@4": "LTT, K = 4",
             "emp@K": "Empirical, K-matched", "ltt@K": "LTT, K-matched"}
SIG_NICE = {"choice_ts": "Choice + TS", "choice_kts": "Choice + K-aware TS", "maxlogit": "max logit", "noul_platt": "Noul + Platt"}
POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}

r = pd.read_csv(RESULTS / "remedies.csv")


from scipy.stats import beta as _beta  # noqa: E402


def _sig_viol(z):
    """Cells whose realised risk exceeds eps with a one-sided 95% Clopper-Pearson lower bound above eps."""
    n = z.n_accepted.values
    e = np.round(z.risk.fillna(0).values * n)
    lo = np.where(e > 0, _beta.ppf(0.05, e, n - e + 1), 0.0)
    return int(((lo > EPS) & (n > 0)).sum())


def summ(z):
    return pd.Series({"cells": len(z), "violated": int((z.violation > 0).sum()), "max_risk": z.risk.max(),
                      "abstain": int((z.coverage == 0).sum()), "mean_cov": z.coverage.mean(),
                      "cov_K2": z[z.K == 2].coverage.mean(), "cells_up": int((z.K > 4).sum()),
                      "violated_up": int(((z.violation > 0) & (z.K > 4)).sum()), "sig_violated": _sig_viol(z)})


main = r[r.apply(lambda x: x["pool"] == POOL[x["dataset"]], axis=1)]
S = main.groupby(["method", "dataset", "signal", "rule"]).apply(summ).reset_index()
heavy = r[r.pool == "oos_heavy"].groupby(["method", "dataset", "signal", "rule"]).apply(summ).reset_index()

# main-text table: BPDL, prior-matched pools, aggregated over the four datasets (per-dataset: Table S16)
rows = []
for rule in RULES:
    row = {"threshold rule (fitted at)": RULE_NICE[rule]}
    for sig in ["choice_ts", "noul_platt"]:
        x = S[(S.method == "bpdl") & (S.signal == sig) & (S.rule == rule)]
        row[f"{SIG_NICE[sig]}: violated"] = f"{int(x.violated.sum())}/{int(x.cells.sum())}"
        row[f"{SIG_NICE[sig]}: abstained"] = f"{int(x.abstain.sum())}"
        row[f"{SIG_NICE[sig]}: max risk"] = f"{x.max_risk.max():.3f}"
        row[f"{SIG_NICE[sig]}: coverage"] = f"{x.mean_cov.min():.2f}–{x.mean_cov.max():.2f}"
    rows.append(row)
pd.DataFrame(rows).to_csv(TABLES / "ms_table_remedies.csv", index=False)

# supplementary long table: all signals, both methods, all pools
allS = pd.concat([S.assign(pool="main"), heavy.assign(pool="OOS-heavy")])
allS = allS[(allS.method == "bpdl") | (allS.signal == "choice_ts")]
out = allS.assign(method=allS.method.map({"bpdl": "BPDL", "feat_lr": "LR head"}), dataset=allS.dataset.map(lambda d: NICE[d].split(" (")[0]),
                  signal=allS.signal.map(SIG_NICE), rule=allS.rule)
out["violated cells"] = [f"{int(v)}/{int(c)}" for v, c in zip(out.violated, out.cells)]
out["abstained cells"] = out.abstain.astype(int).astype(str)
out["max risk"] = out.max_risk.map(lambda v: f"{v:.3f}")
out["mean coverage"] = out.mean_cov.map(lambda v: f"{v:.3f}")
out["coverage K=2"] = out.cov_K2.map(lambda v: f"{v:.3f}")
out[["pool", "dataset", "method", "signal", "rule", "violated cells", "abstained cells", "max risk", "mean coverage", "coverage K=2"]].to_csv(
    TABLES / "supp_S16_remedies.csv", index=False)

# figure: violation frequency and mean coverage per rule (BPDL, prior-matched pools)
style()
fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True)
x = np.arange(len(RULES))
w = 0.2
for i, sig in enumerate(["choice_ts", "noul_platt"]):
    for j, (col, lab) in enumerate([("viol_frac", "Share of (seed, K) cells\nwith risk > ε"), ("mean_cov", "Mean coverage over K")]):
        ax = axes[i, j]
        for k, d in enumerate(DS):
            z = S[(S.method == "bpdl") & (S.dataset == d) & (S.signal == sig)].set_index("rule").loc[RULES]
            v = z.violated / z.cells if col == "viol_frac" else z.mean_cov
            ax.bar(x + (k - 1.5) * w, v, w, color=PALETTE[k], label=NICE[d].split(" (")[0])
            if col == "viol_frac":
                for xi, vi in zip(x + (k - 1.5) * w, np.asarray(v)):
                    if vi == 0:
                        ax.text(xi, 0.004, "0", ha="center", va="bottom", fontsize=8, color=PALETTE[k], fontweight="bold")
        ax.set_ylabel(lab)
        ax.set_title(f"{SIG_NICE[sig]}", fontsize=10.5)
        if col == "mean_cov":
            ax.set_ylim(0.0, 1.02)
        ax.set_xticks(x)
        ax.set_xticklabels(["emp.\n@N", "LTT\n@N", "emp.\n@4", "LTT\n@4", "emp.\nK-match", "LTT\nK-match"], fontsize=9)
fig.tight_layout()
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=9.5)
savefig(fig, FIGURES / "fig18_remedies.png")

# numbers for the manuscript
NUM = json.load(open(RESULTS / "manuscript_numbers.json"))


def put(k, v):
    NUM[k] = f"{v:.3f}" if isinstance(v, float) else str(v)


b = S[S.method == "bpdl"]
for sig in ["choice_ts", "noul_platt"]:
    for rule in RULES:
        z = b[(b.signal == sig) & (b.rule == rule)]
        put(f"rem_{rule}_{sig}_viol", int(z.violated.sum()))
        put(f"rem_{rule}_{sig}_cells", int(z.cells.sum()))
        put(f"rem_{rule}_{sig}_violup", int(z.violated_up.sum()))
        put(f"rem_{rule}_{sig}_cellsup", int(z.cells_up.sum()))
        put(f"rem_{rule}_{sig}_abst", int(z.abstain.sum()))
        put(f"rem_{rule}_{sig}_sigviol", int(z.sig_violated.sum()))
        put(f"rem_{rule}_{sig}_maxrisk", float(z.max_risk.max()))
        put(f"rem_{rule}_{sig}_covmin", float(z.mean_cov.min()))
        put(f"rem_{rule}_{sig}_covmax", float(z.mean_cov.max()))
        put(f"rem_{rule}_{sig}_covmean", float(z.mean_cov.mean()))
        for d in DS:
            zz = z[z.dataset == d].iloc[0]
            put(f"rem_{rule}_{sig}_{d}_cov", float(zz.mean_cov))
            put(f"rem_{rule}_{sig}_{d}_maxrisk", float(zz.max_risk))
            put(f"rem_{rule}_{sig}_{d}_viol", int(zz.violated))
            put(f"rem_{rule}_{sig}_{d}_cells", int(zz.cells))
for rule in ["ltt@N", "ltt@K"]:
    z = b[b.rule == rule]
    put(f"rem_{rule}_all_viol", int(z.violated.sum()))
    put(f"rem_{rule}_all_cells", int(z.cells.sum()))
    put(f"rem_{rule}_all_abst", int(z.abstain.sum()))
    put(f"rem_{rule}_all_maxrisk", float(z.max_risk.max()))
    put(f"rem_{rule}_all_accepting", int(z.cells.sum() - z.abstain.sum()))
fl = S[(S.method == "feat_lr") & (S.rule == "ltt@K")]
put("rem_lttK_featlr_viol", int(fl.violated.sum()))
put("rem_lttK_featlr_cells", int(fl.cells.sum()))
put("rem_lttK_featlr_abst", int(fl.abstain.sum()))
put("rem_lttK_featlr_nsig", int(fl.signal.nunique()))
put("rem_lttK_featlr_nK", int(fl.cells.sum() // fl.signal.nunique()))
hb = heavy[heavy.method == "bpdl"]
for sig in ["choice_ts", "noul_platt"]:
    for rule in RULES:
        z = hb[(hb.signal == sig) & (hb.rule == rule)].iloc[0]
        put(f"remheavy_{rule}_{sig}_maxrisk", float(z.max_risk))
        put(f"remheavy_{rule}_{sig}_viol", int(z.violated))
        put(f"remheavy_{rule}_{sig}_cells", int(z.cells))
for sig in ["choice_ts", "noul_platt"]:
    put(f"rem_cost_empK_lttK_{sig}", float(b[(b.signal == sig) & (b.rule == "emp@K")].mean_cov.mean() -
                                            b[(b.signal == sig) & (b.rule == "ltt@K")].mean_cov.mean()))
ek = b[(b.rule == "emp@K") & b.signal.isin(["choice_ts", "noul_platt"])]
put("rem_empK_violpct_min", f"{100 * (ek.violated / ek.cells).min():.0f}")
put("rem_empK_violpct_max", f"{100 * (ek.violated / ek.cells).max():.0f}")
json.dump(NUM, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print("remedies report written;", len(NUM), "numbers")
