"""Figure 1 (three channels, illustrated with CLINC150) and calibration error with equal-width and equal-mass
bins (revision protocol v2). Outputs: figures/fig_v2_channels.png, tables/supp_v2_ece.csv, numbers ece_* in
results/analysis_v2.json."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation.option_sets import restrict  # noqa: E402
from src.utils import FIGURES, RESULTS, SEEDS, TABLES  # noqa: E402
from src.visualization.plots import INK, INK2, PALETTE, savefig, style  # noqa: E402

common.MODE["calsplit"] = True


def ece(conf, correct, nb=15, mass=False):
    if mass:
        edges = np.quantile(conf, np.linspace(0, 1, nb + 1))
        edges[0], edges[-1] = -np.inf, np.inf
    else:
        edges = np.linspace(0, 1, nb + 1); edges[0], edges[-1] = -np.inf, np.inf
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, nb - 1)
    e = 0.0
    for bi in range(nb):
        m = idx == bi
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


rows, chan = [], []
for d in ["clinc150", "banking77", "hwu64", "metatool"]:
    ds, F, L = get_data(d)
    y = ds["splits"]["test"]["y"]
    mask = np.ones(len(y), bool)
    if (y < 0).any():
        yc = ds["splits"]["cal"]["y"]
        mask = matched_mask(y, int(round((yc < 0).mean() / (1 - (yc < 0).mean()) * (y >= 0).sum())))
    for s in SEEDS:
        try:
            b = load_bundle("bpdl", d, s)
        except FileNotFoundError:
            continue
        N = b["S_test"].shape[1]
        grid = sorted({min(k, N) for k in K_GRIDS[d]})
        cal = ks.fit_calibrators(b, grid)
        for K in grid:
            sets = ks.option_sets(f"{d}_test_random", y, N, K, "random")
            pred, sig = ks.signals_for(b, restrict(b["S_test"], sets), restrict(b["T_test"], sets), sets, K, cal)
            corr = (pred == y) & (y >= 0)
            for name in ["choice_ts", "noul_platt"]:
                rows.append({"dataset": d, "seed": s, "K": K, "N": N, "signal": name,
                             "ece_width": ece(sig[name][mask], corr[mask]), "ece_mass": ece(sig[name][mask], corr[mask], mass=True)})
            if d == "clinc150":
                oos = y < 0
                q = 1 / (1 + np.exp(-restrict(b["T_test"], sets)))
                qp = 1 / (1 + np.exp(-(cal["platt"][0] * restrict(b["T_test"], sets) + cal["platt"][1])))
                chan.append({"seed": s, "K": K, "acc": corr[~oos].mean(), "choice_oos": sig["choice_ts"][oos].mean(),
                             "noul_sel_oos": sig["noul_platt"][oos].mean(), "noul_max_oos_raw": q[oos].max(1).mean(),
                             "share_oos_maxnoul_gt_09": (qp[oos].max(1) >= 0.9).mean()})
e = pd.DataFrame(rows)
e.to_csv(TABLES / "supp_v2_ece.csv", index=False)
NUM = {}
for name in ["choice_ts", "noul_platt"]:
    z = e[(e.dataset == "clinc150") & (e.signal == name)]
    NUM[f"ece_{name}_K2"] = f"{z[z.K == 2].ece_width.mean():.3f}"; NUM[f"ece_{name}_KN"] = f"{z[z.K == z.N].ece_width.mean():.3f}"
    NUM[f"ecem_{name}_K2"] = f"{z[z.K == 2].ece_mass.mean():.3f}"; NUM[f"ecem_{name}_KN"] = f"{z[z.K == z.N].ece_mass.mean():.3f}"

c = pd.DataFrame(chan).groupby("K").mean().reset_index()
style()
plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
Ks = c.K.values
ax = axes[0]
ax.plot(Ks, c.acc, marker="o", color=PALETTE[0]); ax.set_title("Difficulty\naccuracy falls as K grows")
ax.set_ylabel("In-scope accuracy")
ax = axes[1]
ax.plot(Ks, c.choice_oos, marker="o", color=PALETTE[3], label="Choice + TS confidence,\nout-of-scope requests")
ax.plot(Ks, 1 / Ks, ls=":", color=INK2, label="floor 1/K")
ax.set_title("Normalisation\nChoice confidence is floored at 1/K"); ax.legend(fontsize=9)
ax = axes[2]
ax.plot(Ks, c.share_oos_maxnoul_gt_09, marker="s", color=PALETTE[0], label="share of out-of-scope requests\nwith some option's Noul ≥ 0.9")
ax.set_title("Multiplicity\nmore options, more chances of a high score"); ax.legend(fontsize=9)
for ax in axes:
    ax.set_xscale("log", base=2); ax.set_xticks(Ks); ax.set_xticklabels([str(int(k)) for k in Ks]); ax.minorticks_off()
    ax.set_xlabel("Number of options K")
fig.tight_layout()
savefig(fig, FIGURES / "fig_v2_channels.png")
NUM["chan_choice_oos_K2"] = f"{c[c.K == 2].choice_oos.iloc[0]:.2f}"
NUM["chan_maxnoul_K2"] = f"{c[c.K == 2].share_oos_maxnoul_gt_09.iloc[0]:.2f}"
NUM["chan_maxnoul_KN"] = f"{c[c.K == c.K.max()].share_oos_maxnoul_gt_09.iloc[0]:.2f}"
p = RESULTS / "analysis_v2.json"
allnum = json.load(open(p)) if p.exists() else {}
allnum.update(NUM)
json.dump(allnum, open(p, "w"), indent=1, sort_keys=True)
print(NUM)
