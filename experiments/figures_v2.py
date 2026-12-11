"""Main-text figures for the revision (protocol v2). Greyscale-safe: every series has its own marker/line style.
Inputs: results/core_v2.csv, results/core_v2_boot.npz, results/controls_v2.csv, results/channels_v2.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import FIGURES, RESULTS  # noqa: E402
from src.visualization.plots import INK, INK2, PALETTE, savefig, style  # noqa: E402

style()
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
                     "xtick.labelsize": 10, "ytick.labelsize": 10})
EPS = 0.05
DS = ["clinc150", "banking77", "hwu64", "metatool"]
DN = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "metatool": "MetaTool"}
MAIN_POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}
SIG = {"choice_ts": ("Choice + TS", PALETTE[3], "o"), "noul_platt": ("Noul + Platt", PALETTE[0], "s")}
r = pd.read_csv(RESULTS / "core_v2.csv")
r["row"] = np.arange(len(r))
boot = np.load(RESULTS / "core_v2_boot.npz")
r["main"] = r.pool == r.dataset.map(MAIN_POOL)
rng = np.random.default_rng(3)


def band(z, what, nb=600):
    """Two-stage bootstrap 95% band over seeds and items for each K."""
    B = boot["risk" if what == "risk" else "cov"]
    out = []
    for K, zk in z.groupby("K"):
        seeds = zk.seed.unique()
        draws = []
        for _ in range(nb):
            ss = rng.choice(seeds, len(seeds))
            v = [np.nanmean(B[zk[zk.seed == s].row.values, rng.integers(0, B.shape[1])]) for s in ss]
            draws.append(np.nanmean(v))
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        out.append((K, zk[what].mean(), lo, hi))
    return np.array(out)


def logk(ax, Ks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(int(k)) for k in Ks])
    ax.minorticks_off()


# ---------------------------------------------------------------- Figure 2: transfer summary
fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex="col")
for j, d in enumerate(DS):
    z0 = r[(r.method == "bpdl") & (r.dataset == d) & r.main]
    Ks = sorted(z0.K.unique())
    for sig, (lab, col, mk) in SIG.items():
        for rule, ls, lab2 in [("emp@N", "-", "fitted at K = N"), ("emp@4", "--", "fitted at K = 4")]:
            z = z0[(z0.signal == sig) & (z0.rule == rule)]
            for i, what in enumerate(["risk", "coverage"]):
                a = band(z, what)
                ax = axes[i, j]
                ax.plot(a[:, 0], a[:, 1], ls=ls, marker=mk, color=col, label=f"{lab}, {lab2}", ms=5)
                ax.fill_between(a[:, 0], a[:, 2], a[:, 3], color=col, alpha=0.15, lw=0)
    axes[0, j].axhline(EPS, color=INK, ls=":", lw=1.2)
    axes[0, j].set_title(DN[d])
    for i in range(2):
        logk(axes[i, j], Ks)
    axes[1, j].set_xlabel("Number of options K")
axes[0, 0].set_ylabel("Realised selective risk")
axes[1, 0].set_ylabel("Coverage (share accepted)")
fig.tight_layout()
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
savefig(fig, FIGURES / "fig_v2_transfer.png")

# ---------------------------------------------------------------- Figure 4: risk control
RULES = [("emp@N", "Empirical @N", PALETTE[0], "o", "-"), ("emp@4", "Empirical @4", PALETTE[7], "v", "--"),
         ("ltt@N", "LTT @N", PALETTE[3], "D", "-"), ("ltt@K", "LTT K-matched", PALETTE[2], "s", "-"),
         ("emp@K", "Empirical K-matched", PALETTE[4], "^", ":")]
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
b = r[(r.method == "bpdl") & r.main]
b = b.assign(Kr=np.where(b.K == b.N, "N", b.K.astype(str)))
order = ["2", "4", "8", "16", "32", "N"]
b = b[b.Kr.isin(order)]
for i, sig in enumerate(SIG):
    for rule, lab, col, mk, ls in RULES:
        z = b[(b.signal == sig) & (b.rule == rule)]
        g = z.groupby("Kr").agg(risk=("risk", "mean"), cov=("coverage", "mean"), abst=("n_acc", lambda v: (v == 0).sum())).reindex(order)
        x = np.arange(len(order))
        axes[i, 0].plot(x, g.risk, marker=mk, ls=ls, color=col, label=lab)
        axes[i, 1].plot(x, g["cov"], marker=mk, ls=ls, color=col, label=lab)
        ab = g.abst.fillna(0).values > 0
        if ab.any():
            axes[i, 1].scatter(x[ab], np.zeros(ab.sum()) + 0.02, marker="x", color=col, s=60, zorder=5)
    axes[i, 0].axhline(EPS, color=INK, ls=":", lw=1.2)
    axes[i, 0].set_ylabel(f"{SIG[sig][0]}\nrealised risk")
    axes[i, 1].set_ylabel("coverage")
    axes[i, 1].set_ylim(0, 1.02)
for ax in axes[1]:
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel("Number of options K (N = all labels)")
fig.tight_layout()
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False)
savefig(fig, FIGURES / "fig_v2_riskcontrol.png")

# ---------------------------------------------------------------- Figure 5: cost vs rho with bands
cost = pd.read_csv(Path(__file__).resolve().parents[2] / "tables" / "v2_cost.csv")
CR = [("emp@N", "Empirical @N (ε = 0.05)", PALETTE[0], "o", "--"), ("emp@4", "Empirical @4", PALETTE[7], "v", "--"),
      ("ltt@K", "LTT K-matched (ε = 0.05)", PALETTE[2], "s", "-"), ("ltteps@K", "LTT K-matched (ε = 1/ρ)", PALETTE[5], "D", ":"),
      ("cost@K", "Cost-minimising K-matched", PALETTE[6], "P", "-")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, sig in zip(axes, SIG):
    for rule, lab, col, mk, ls in CR:
        z = cost[(cost.signal == SIG[sig][0]) & (cost.rule == rule)].sort_values("rho")
        ax.plot(z.rho, z.cost, marker=mk, ls=ls, color=col, label=lab, lw=2.4 if rule == "cost@K" else 1.8)
        ax.fill_between(z.rho, z.lo, z.hi, color=col, alpha=0.15, lw=0)
    ax.axhline(1.0, color=INK2, ls=":", lw=1)
    ax.text(2.1, 1.02, "escalate everything", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100"]); ax.minorticks_off()
    ax.set_xlabel("Cost ratio ρ (accepted error : escalation)")
    ax.set_title(SIG[sig][0])
    ax.set_ylim(0, 1.6)
axes[0].set_ylabel("Expected cost per request")
fig.tight_layout()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
savefig(fig, FIGURES / "fig_v2_cost.png")

# ---------------------------------------------------------------- Figure 6: human side
hum = pd.read_csv(Path(__file__).resolve().parents[2] / "tables" / "v2_human.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True)
for ax, pool, title in [(axes[0], "main", "Main test pools"), (axes[1], "oos_heavy", "CLINC150, 18% out-of-scope")]:
    z = hum[(hum.pool == pool) & hum.K.isin(["K = 2", "K = N"])].copy()
    z["lab"] = (z.signal.str.replace(" + TS", "").str.replace(" + Platt", "") + " · "
                + z.rule.str.replace("Cost-minimising, K-matched (ρ = 20)", "cost-min., K-matched").str.replace("Fitted at full set", "fitted at N")
                .str.replace("Fitted at K = 4", "fitted at 4").str.replace("LTT, K-matched", "LTT, K-matched") + " · " + z.K)
    z = z.iloc[::-1]
    y = np.arange(len(z))
    need = z["needless escalations per 1,000"].values
    esc = z["escalations per 1,000"].values
    oos = esc * z["OOS among escalations"].values
    other = np.clip(esc - need - oos, 0, None)
    ax.barh(y, need, color=PALETTE[2], label="escalated, model was right", hatch="//", edgecolor="white", height=0.72)
    ax.barh(y, oos, left=need, color=PALETTE[1], label="escalated, out-of-scope", hatch="..", edgecolor="white", height=0.72)
    ax.barh(y, other, left=need + oos, color=PALETTE[6], label="escalated, model was wrong", edgecolor="white", height=0.72)
    ax.scatter(z["accepted errors per 1,000"], y, marker="D", color=INK, zorder=5, s=34, label="accepted errors (reach users)")
    ax.set_yticks(y)
    ax.set_yticklabels(z.lab, fontsize=8.5)
    for yy in np.arange(1.5, len(z), 2):
        ax.axhline(yy, color="#dddddd", lw=0.6, zorder=0)
    ax.set_title(title)
    ax.set_xlabel("Per 1,000 requests")
fig.tight_layout()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
savefig(fig, FIGURES / "fig_v2_human.png")
print("figures written")
