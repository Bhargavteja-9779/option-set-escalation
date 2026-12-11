"""Figure, supplementary table and numbers for Experiment 17 (controls)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import FIGURES, RESULTS, TABLES  # noqa: E402
from src.visualization.plots import ENTITY_COLOR, INK, INK2, NICE, PALETTE, savefig, style  # noqa: E402

c = pd.read_csv(RESULTS / "controls.csv")
NUM = {}


def put(k, v):
    NUM[k] = f"{v:.3f}" if isinstance(v, float) else str(v)


DS = ["clinc150", "banking77", "hwu64", "metatool"]
SIG = {"choice_ts": "Choice + TS", "noul_platt": "Noul + Platt"}
# (a) difficulty
a = c[c.control == "difficulty"].groupby(["dataset", "signal", "fit"])[["val_acc_fit", "risk", "coverage"]].mean().reset_index()
for sig in SIG:
    for fit in ["K=4 random", "K=4 hard", "K=8 hard", "K=N random"]:
        z = a[(a.signal == sig) & (a.fit == fit)]
        tag = fit.replace("=", "").replace(" ", "_")
        put(f"ctl_diff_{sig}_{tag}_riskmin", float(z.risk.min())); put(f"ctl_diff_{sig}_{tag}_riskmax", float(z.risk.max()))
        put(f"ctl_diff_{tag}_accmin", float(z.val_acc_fit.min())); put(f"ctl_diff_{tag}_accmax", float(z.val_acc_fit.max()))
# (b) prior-matched validation
b = c[c.control == "prior_matched_val"].groupby(["signal", "fit", "K"])[["risk", "coverage", "oos_accept"]].mean().reset_index()
for sig in SIG:
    for fit, tag in [("K=N, val OOS 0.18", "N"), ("K=K, val OOS 0.18", "K")]:
        z = b[(b.signal == sig) & (b.fit == fit)]
        put(f"ctl_prior_{sig}_{tag}_risk2", float(z[z.K == 2].risk.iloc[0]))
        put(f"ctl_prior_{sig}_{tag}_oosacc2", float(z[z.K == 2].oos_accept.iloc[0]))
        put(f"ctl_prior_{sig}_{tag}_maxrisk", float(z.risk.max()))
# (c) retrieved shortlists
r = c[c.control == "retrieved"]
rr = r.groupby(["dataset", "signal", "fit", "K"])[["risk", "coverage", "no_correct_option"]].mean().reset_index()
for sig in SIG:
    for fit, tag in [("K=N random", "N"), ("K-matched retrieved", "K")]:
        z = rr[(rr.signal == sig) & (rr.fit == fit) & (rr.K == 2)]
        put(f"ctl_ret_{sig}_{tag}_risk2min", float(z.risk.min())); put(f"ctl_ret_{sig}_{tag}_risk2max", float(z.risk.max()))
        z2 = rr[(rr.signal == sig) & (rr.fit == fit)]
        put(f"ctl_ret_{sig}_{tag}_maxrisk", float(z2.risk.max()))
        put(f"ctl_ret_{sig}_{tag}_cov2mean", float(z.coverage.mean()))
z = rr[(rr.K == 2) & (rr.signal == "choice_ts") & (rr.fit == "K=N random")]
put("ctl_ret_nocorrect2_min", float(z.no_correct_option.min())); put("ctl_ret_nocorrect2_max", float(z.no_correct_option.max()))

# supplementary table S21
rows = []
for _, x in a.iterrows():
    rows.append({"control": "(a) difficulty-matched fit, deployed at K = N", "dataset": NICE[x.dataset], "signal": SIG[x.signal],
                 "threshold fitted on": x.fit.replace("K=N random", "K = N"), "K": "N",
                 "val. accuracy at fit": f"{x.val_acc_fit:.3f}", "risk": f"{x.risk:.3f}", "coverage": f"{x.coverage:.3f}"})
for _, x in b.iterrows():
    rows.append({"control": "(b) validation resampled to 18% OOS, OOS-heavy test", "dataset": "CLINC150", "signal": SIG[x.signal],
                 "threshold fitted on": "K = N" if x.fit.startswith("K=N") else "K-matched", "K": int(x.K),
                 "val. accuracy at fit": "", "risk": f"{x.risk:.3f}", "coverage": f"{x.coverage:.3f}"})
for _, x in rr.iterrows():
    rows.append({"control": "(c) retrieved top-K shortlists", "dataset": NICE[x.dataset], "signal": SIG[x.signal],
                 "threshold fitted on": "K = N, random" if x.fit == "K=N random" else "K-matched, retrieved", "K": int(x.K),
                 "val. accuracy at fit": "", "risk": f"{x.risk:.3f}", "coverage": f"{x.coverage:.3f}"})
pd.DataFrame(rows).to_csv(TABLES / "supp_S21_controls.csv", index=False)

# figure
style()
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
ax = axes[0]
fits = ["K=4 random", "K=4 hard", "K=8 hard", "K=N random"]
x = np.arange(len(fits))
for j, sig in enumerate(SIG):
    m = [a[(a.signal == sig) & (a.fit == f)].risk.mean() for f in fits]
    lo = [a[(a.signal == sig) & (a.fit == f)].risk.min() for f in fits]
    hi = [a[(a.signal == sig) & (a.fit == f)].risk.max() for f in fits]
    ax.bar(x + (j - 0.5) * 0.36, m, 0.36, color=ENTITY_COLOR[sig], label=SIG[sig],
           yerr=[np.array(m) - lo, np.array(hi) - m], capsize=3, error_kw={"lw": 1, "ecolor": INK2})
ax.axhline(0.05, color=INK, ls="--", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(["K = 4\nrandom", "K = 4\nhard", "K = 8\nhard", "K = N"], fontsize=9)
ax.set_ylabel("Realised risk at the full set")
ax.set_title("(a) Threshold fitted on …", fontsize=10)
ax = axes[1]
for sig in SIG:
    for fit, ls in [("K=N, val OOS 0.18", "-"), ("K=K, val OOS 0.18", "--")]:
        z = b[(b.signal == sig) & (b.fit == fit)]
        ax.plot(z.K, z.risk, ls=ls, marker="o", color=ENTITY_COLOR[sig],
                label=f"{SIG[sig]}, {'fitted at K = N' if fit.startswith('K=N') else 'K-matched'}")
ax.axhline(0.05, color=INK, ls="--", lw=1)
ax.set_xscale("log", base=2)
ax.set_xlabel("Option-set size K")
ax.set_title("(b) CLINC150 OOS-heavy, calibration\nresampled to the same OOS rate", fontsize=10)
ax.legend(fontsize=7.5, loc="upper right")
ax = axes[2]
rm = rr.groupby(["signal", "fit", "K"]).risk.mean().reset_index()
for sig in SIG:
    for fit, ls in [("K=N random", "-"), ("K-matched retrieved", "--")]:
        z = rm[(rm.signal == sig) & (rm.fit == fit)]
        # K on a common relative axis: plot only the shared grid points
        z = z[z.K.isin([2, 4, 8, 16, 32])]
        ax.plot(z.K, z.risk, ls=ls, marker="o", color=ENTITY_COLOR[sig],
                label=f"{SIG[sig]}, {'fitted at K = N (random)' if fit == 'K=N random' else 'K-matched (retrieved)'}")
ax.axhline(0.05, color=INK, ls="--", lw=1)
ax.set_xscale("log", base=2)
ax.set_xlabel("Shortlist size K (top-K retrieved)")
ax.set_title("(c) Retrieved shortlists\n(mean over 4 datasets)", fontsize=10)
ax.legend(fontsize=7.5, loc="upper right")
for ax_ in axes:
    ax_.set_ylim(0, None)
for ax_, ticks in [(axes[1], [2, 4, 8, 16, 32, 64, 150]), (axes[2], [2, 4, 8, 16, 32])]:
    ax_.set_xticks(ticks)
    ax_.set_xticklabels([str(t) for t in ticks])
    ax_.minorticks_off()
fig.tight_layout()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
savefig(fig, FIGURES / "fig21_controls.png")

# threshold transfer for the most accurate model (TF-IDF LR), from the main K-scaling results
rr_ = pd.read_csv(RESULTS / "raw_results.csv")
NN = {"clinc150": 150, "banking77": 77, "hwu64": 65, "metatool": 199}
ups = []
for d, n in NN.items():
    z = rr_[(rr_.method == "tfidf_lr") & (rr_.dataset == d) & (rr_.regime == "random") & (rr_.eps == 0.05) &
            (rr_.pool == ("matched" if d == "clinc150" else "all")) & (rr_.K == n) & (rr_.K_cal == 4) & (rr_.signal == "choice_ts")]
    ups.append(z.risk.mean())
put("tfidf_up_min", float(min(ups))); put("tfidf_up_max", float(max(ups)))
z = rr_[(rr_.method == "tfidf_lr") & (rr_.dataset == "clinc150") & (rr_.pool == "oos_heavy") & (rr_.regime == "random") &
        (rr_.eps == 0.05) & (rr_.K == 2) & (rr_.K_cal == 150)]
put("tfidf_oosh_choice_ts", float(z[z.signal == "choice_ts"].risk.mean()))
put("tfidf_oosh_maxlogit", float(z[z.signal == "maxlogit"].risk.mean()))

allnum = json.load(open(RESULTS / "manuscript_numbers.json"))
allnum.update(NUM)
json.dump(allnum, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print(NUM)
