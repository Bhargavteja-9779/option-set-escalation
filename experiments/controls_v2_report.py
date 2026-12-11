"""Figure 3 and numbers for the control analyses under the revision protocol (results/controls_v2.csv)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import FIGURES, RESULTS, TABLES  # noqa: E402
from src.visualization.plots import INK, INK2, PALETTE, savefig, style  # noqa: E402

style()
plt.rcParams.update({"font.size": 11, "legend.fontsize": 9.5})
c = pd.read_csv(RESULTS / "controls_v2.csv")
SIG = {"choice_ts": ("Choice + TS", PALETTE[3], "o"), "noul_platt": ("Noul + Platt", PALETTE[0], "s")}
NUM = {}
rng_ = lambda v: f"{np.min(v):.3f}–{np.max(v):.3f}"

a = c[c.control == "difficulty"].groupby(["dataset", "signal", "fit"])[["val_acc_fit", "risk", "coverage"]].mean().reset_index()
for sig in SIG:
    for fit in ["K=4 random", "K=4 hard", "K=8 hard", "K=N random"]:
        z = a[(a.signal == sig) & (a.fit == fit)]
        NUM[f"ctl_{sig}_{fit.replace('=', '').replace(' ', '_')}"] = rng_(z.risk)
        NUM[f"ctl_acc_{fit.replace('=', '').replace(' ', '_')}"] = rng_(z.val_acc_fit)
b = c[c.control == "prior_matched_val"].groupby(["signal", "fit", "K"])[["risk", "coverage", "oos_accept"]].mean().reset_index()
for sig, s2 in [("choice_ts", "choice"), ("noul_platt", "noul")]:
    for fit, tag in [("K=N", "N"), ("K=K", "K")]:
        z = b[(b.signal == sig) & b.fit.str.startswith(fit)]
        NUM[f"ctl_prior_{s2}_{tag}_risk2"] = f"{z[z.K == 2].risk.iloc[0]:.3f}"
rr = c[c.control == "retrieved"].groupby(["dataset", "signal", "fit", "K"])[["risk", "coverage", "no_correct_option"]].mean().reset_index()
for sig, s2 in [("choice_ts", "choice"), ("noul_platt", "noul")]:
    for fit, tag in [("K=N random", "N"), ("K-matched retrieved", "K")]:
        z = rr[(rr.signal == sig) & (rr.fit == fit) & (rr.K == 2)]
        NUM[f"ctl_ret_{s2}_{tag}_risk2min"] = f"{z.risk.min():.3f}"; NUM[f"ctl_ret_{s2}_{tag}_risk2max"] = f"{z.risk.max():.3f}"
z = rr[(rr.K == 2) & (rr.signal == "choice_ts") & (rr.fit == "K=N random")]
NUM["ctl_ret_nocorrect2_min"] = f"{z.no_correct_option.min():.3f}"; NUM["ctl_ret_nocorrect2_max"] = f"{z.no_correct_option.max():.3f}"

# supplementary table
rows = []
for _, x in a.iterrows():
    rows.append({"control": "difficulty (deployed at K = N)", "dataset": x.dataset, "signal": SIG[x.signal][0], "fitted on": x.fit,
                 "K": "N", "calibration accuracy": f"{x.val_acc_fit:.3f}", "risk": f"{x.risk:.3f}", "coverage": f"{x.coverage:.3f}"})
for _, x in b.iterrows():
    rows.append({"control": "prior-matched calibration (CLINC150 OOS-heavy)", "dataset": "clinc150", "signal": SIG[x.signal][0],
                 "fitted on": x.fit, "K": int(x.K), "calibration accuracy": "", "risk": f"{x.risk:.3f}", "coverage": f"{x.coverage:.3f}"})
for _, x in rr.iterrows():
    rows.append({"control": "retrieved shortlists", "dataset": x.dataset, "signal": SIG[x.signal][0], "fitted on": x.fit, "K": int(x.K),
                 "calibration accuracy": "", "risk": f"{x.risk:.3f}", "coverage": f"{x.coverage:.3f}"})
pd.DataFrame(rows).to_csv(TABLES / "supp_v2_controls.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
ax = axes[0]
fits = ["K=4 random", "K=4 hard", "K=8 hard", "K=N random"]
x = np.arange(len(fits))
for j, sig in enumerate(SIG):
    m = np.array([a[(a.signal == sig) & (a.fit == f)].risk.mean() for f in fits])
    lo = np.array([a[(a.signal == sig) & (a.fit == f)].risk.min() for f in fits])
    hi = np.array([a[(a.signal == sig) & (a.fit == f)].risk.max() for f in fits])
    ax.bar(x + (j - 0.5) * 0.36, m, 0.36, color=SIG[sig][1], label=SIG[sig][0], hatch="//" if j else "",
           yerr=[m - lo, hi - m], capsize=3, error_kw={"lw": 1, "ecolor": INK2}, edgecolor="white")
ax.axhline(0.05, color=INK, ls=":", lw=1.2)
ax.set_xticks(x); ax.set_xticklabels(["K = 4\nrandom", "K = 4\nhard", "K = 8\nhard", "K = N"])
ax.set_ylabel("Realised risk at the full set"); ax.set_title("(a) Threshold fitted on …")
ax.legend(loc="upper right")
for ax, data, title, fits2, xs in [(axes[1], b, "(b) CLINC150, 18% OOS,\nprior-matched calibration", [("K=N", "fitted at K = N", "-"), ("K=K", "K-matched", "--")], [2, 4, 8, 16, 32, 64, 150]),
                                   (axes[2], rr.groupby(["signal", "fit", "K"]).risk.mean().reset_index(), "(c) Retrieved shortlists\n(mean over 4 datasets)", [("K=N random", "fitted at K = N", "-"), ("K-matched retrieved", "K-matched", "--")], [2, 4, 8, 16, 32])]:
    for sig in SIG:
        for f, lab, ls in fits2:
            z = data[(data.signal == sig) & (data.fit.str.startswith(f))]
            z = z[z.K.isin(xs)]
            ax.plot(z.K, z.risk, ls=ls, marker=SIG[sig][2], color=SIG[sig][1], label=f"{SIG[sig][0]}, {lab}")
    ax.axhline(0.05, color=INK, ls=":", lw=1.2)
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(k) for k in xs]); ax.minorticks_off()
    ax.set_xlabel("Number of options K"); ax.set_title(title); ax.set_ylim(0, None)
    ax.legend(fontsize=8.5)
fig.tight_layout()
savefig(fig, FIGURES / "fig_v2_controls.png")
allnum = json.load(open(RESULTS / "analysis_v2.json")) if (RESULTS / "analysis_v2.json").exists() else {}
allnum.update(NUM)
json.dump(allnum, open(RESULTS / "analysis_v2.json", "w"), indent=1, sort_keys=True)
print(NUM)
