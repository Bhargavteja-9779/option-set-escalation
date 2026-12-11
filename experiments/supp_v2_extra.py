"""Supplementary analyses for the revision (protocol v2 models unless stated):
 (a) CLINC150 prior-matched pool: K = 2 risk over 50 different random OOS samples (robustness of the pool);
 (b) option-set sampling sensitivity: three further sampling seeds for the two transfer settings;
 (c) fitted quantities: temperatures, K-aware (a, b), Platt (alpha, beta) and thresholds per dataset/seed/K_cal;
 (d) decoding comparison (original protocol): Wilson 95% intervals added to the McNemar table, power note.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation import option_sets as osm  # noqa: E402
from src.evaluation.metrics import fit_threshold, selective  # noqa: E402
from src.evaluation.option_sets import restrict  # noqa: E402
from src.utils import RESULTS, SEEDS, TABLES  # noqa: E402

common.MODE["calsplit"] = True
NUM = {}
EPS = 0.05


def thresholds(b, d, N, cal, Kc):
    y = b["y_cal"]
    sets = ks.option_sets(f"{d}_cal", y, N, Kc, "random")
    pred, sig = ks.signals_for(b, restrict(b["S_cal"], sets), restrict(b["T_cal"], sets), sets, Kc, cal)
    corr = (pred == y) & (y >= 0)
    return {n: fit_threshold(sig[n], corr, EPS) for n in ["choice_ts", "noul_platt"]}


# (a) + (c)
oos_rows, fit_rows = [], []
for d in ["clinc150", "banking77", "hwu64", "metatool"]:
    ds, F, L = get_data(d)
    y = ds["splits"]["test"]["y"]
    for s in SEEDS:
        b = load_bundle("bpdl", d, s)
        N = b["S_test"].shape[1]
        grid = sorted({min(k, N) for k in K_GRIDS[d]})
        cal = ks.fit_calibrators(b, grid)
        tN, t4 = thresholds(b, d, N, cal, N), thresholds(b, d, N, cal, 4)
        fit_rows.append({"dataset": d, "seed": s, "temperature T": cal["T"], "K-aware a": cal["kab"][0], "K-aware b": cal["kab"][1],
                         "Platt alpha": cal["platt"][0], "Platt beta": cal["platt"][1],
                         "tau Choice+TS (K_cal=N)": tN["choice_ts"], "tau Choice+TS (K_cal=4)": t4["choice_ts"],
                         "tau Noul+Platt (K_cal=N)": tN["noul_platt"], "tau Noul+Platt (K_cal=4)": t4["noul_platt"]})
        if d == "clinc150":
            yc = ds["splits"]["cal"]["y"]
            n_keep = int(round((yc < 0).mean() / (1 - (yc < 0).mean()) * (y >= 0).sum()))
            sets = ks.option_sets(f"{d}_test_random", y, N, 2, "random")
            pred, sig = ks.signals_for(b, restrict(b["S_test"], sets), restrict(b["T_test"], sets), sets, 2, cal)
            corr = (pred == y) & (y >= 0)
            for rep in range(50):
                m = matched_mask(y, n_keep, seed=5000 + rep)
                for n, tau in tN.items():
                    oos_rows.append({"seed": s, "oos_sample": rep, "signal": n, **selective(sig[n][m], corr[m], tau)})
fq = pd.DataFrame(fit_rows)
fq.round(4).to_csv(TABLES / "supp_v2_fitted.csv", index=False)
o = pd.DataFrame(oos_rows)
g = o.groupby(["signal", "oos_sample"]).risk.mean().unstack(0)
pd.DataFrame({"signal": ["Choice + TS", "Noul + Platt"],
              "mean risk at K = 2": [g.choice_ts.mean(), g.noul_platt.mean()],
              "2.5th percentile": [g.choice_ts.quantile(.025), g.noul_platt.quantile(.025)],
              "97.5th percentile": [g.choice_ts.quantile(.975), g.noul_platt.quantile(.975)],
              "max over 50 OOS samples": [g.choice_ts.max(), g.noul_platt.max()]}).round(4).to_csv(TABLES / "supp_v2_oos_samples.csv", index=False)
NUM["oossample_choice_max"] = f"{g.choice_ts.max():.3f}"; NUM["oossample_noul_max"] = f"{g.noul_platt.max():.3f}"

# (b) option-set sampling sensitivity
orig = osm.sample_option_sets
rows = []
for sseed in [1, 2, 3]:
    ks._SET_CACHE.clear()
    ks.sample_option_sets = lambda y, N, K, regime="random", label_sim=None, seed=None, _s=sseed: orig(y, N, K, regime, label_sim, seed=_s)
    for d in ["clinc150", "banking77", "hwu64", "metatool"]:
        ds, F, L = get_data(d)
        y = ds["splits"]["test"]["y"]
        mask = np.ones(len(y), bool)
        if (y < 0).any():
            yc = ds["splits"]["cal"]["y"]
            mask = matched_mask(y, int(round((yc < 0).mean() / (1 - (yc < 0).mean()) * (y >= 0).sum())))
        for s in SEEDS:
            b = load_bundle("bpdl", d, s)
            N = b["S_test"].shape[1]
            cal = ks.fit_calibrators(b, sorted({min(k, N) for k in K_GRIDS[d]}))
            for Kc, K in [(N, 2), (4, N)]:
                taus = thresholds(b, d, N, cal, Kc)
                sets = ks.option_sets(f"{d}_test_random", y, N, K, "random")[mask]
                yy = y[mask]
                pred, sig = ks.signals_for(b, restrict(b["S_test"][mask], sets), restrict(b["T_test"][mask], sets), sets, K, cal)
                corr = (pred == yy) & (yy >= 0)
                for n, tau in taus.items():
                    rows.append({"sampling_seed": sseed, "dataset": d, "seed": s, "setting": "K=2, fitted at N" if Kc == N else "K=N, fitted at 4",
                                 "signal": n, **selective(sig[n], corr, tau)})
ks.sample_option_sets = orig
ss = pd.DataFrame(rows)
t = ss.groupby(["dataset", "setting", "signal", "sampling_seed"]).risk.mean().unstack("sampling_seed").round(3)
t.to_csv(TABLES / "supp_v2_sampling.csv")
rngs = (t.max(axis=1) - t.min(axis=1))
NUM["sampling_v2_maxrange"] = f"{rngs.max():.3f}"

# (d) decoding comparison: Wilson intervals
llm = pd.read_csv(TABLES / "supp_S6_llm_stats.csv")
def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
lo, hi = wilson(llm.llm_acc, llm.n_items_in_scope)
llm["LLM accuracy 95% CI"] = [f"[{a:.3f}, {b_:.3f}]" for a, b_ in zip(lo, hi)]
lo, hi = wilson(llm.bpdl_acc, llm.n_items_in_scope)
llm["BPDL accuracy 95% CI"] = [f"[{a:.3f}, {b_:.3f}]" for a, b_ in zip(lo, hi)]
llm.to_csv(TABLES / "supp_v2_llm_stats.csv", index=False)
# power of an exact McNemar-type comparison for a 0.3 accuracy difference with n = 196 in-scope items (normal approx.)
p_disc = 0.3; n = 196
power = norm.cdf(np.sqrt(n * p_disc) - 1.96)
NUM["llm_power_03"] = f"{power:.3f}"

p = RESULTS / "analysis_v2.json"
allnum = json.load(open(p)) if p.exists() else {}
allnum.update(NUM)
json.dump(allnum, open(p, "w"), indent=1, sort_keys=True)
print(NUM)


# ---------------------------------------------------------------- Table S3: all signals, both directions; Figure S1: accuracy vs K
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_r = pd.read_csv(RESULTS / "core_v2.csv")
_r = _r[(_r.pool != "oos_heavy") & _r.rho.isna()]
_DN = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "metatool": "MetaTool"}
_SN = {"choice_ts": "Choice + TS", "choice_kts": "Choice + K-aware TS", "maxlogit": "Max logit", "noul_platt": "Noul + Platt"}
rows = []
for d in _DN:
    for sg in _SN:
        z = _r[(_r.method == "bpdl") & (_r.dataset == d) & (_r.signal == sg)]
        dn = z[(z.rule == "emp@N") & (z.K == 2)]
        up = z[(z.rule == "emp@4") & (z.K == z.N)]
        rows.append({"Dataset": _DN[d], "Signal": _SN[sg],
                     "Risk, K = 2 (fitted at N)": f"{dn.risk.mean():.3f}", "Coverage, K = 2 (fitted at N)": f"{dn.coverage.mean():.3f}",
                     "Risk, K = N (fitted at 4)": f"{up.risk.mean():.3f}", "Coverage, K = N (fitted at 4)": f"{up.coverage.mean():.3f}"})
pd.DataFrame(rows).to_csv(TABLES / "supp_v2_alltransfer.csv", index=False)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
MN = {"bpdl": ("BPDL", "#2a78d4", "o"), "feat_lr": ("Linear head", "#e8a317", "s"), "feat_ovr": ("One-vs-rest head", "#1aae7a", "^"),
      "tfidf_lr": ("TF-IDF LR", "#7a4fc4", "D")}
for ax, d in zip(axes, _DN):
    for m, (lab, col, mk) in MN.items():
        z = _r[(_r.dataset == d) & (_r.method == m) & (_r.rule == "emp@N") & (_r.signal == ("noul_platt" if m == "feat_ovr" else "choice_ts"))]
        g = z.groupby("K").acc_in_scope.mean()
        ax.plot(g.index, g.values, marker=mk, color=col, label=lab)
    ax.set_xscale("log", base=2); ax.set_title(_DN[d]); ax.set_xlabel("Number of options K")
    ks = sorted(_r[_r.dataset == d].K.unique()); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off()
    ax.grid(alpha=0.3)
axes[0].set_ylabel("In-scope accuracy")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[2] / "figures" / "fig_v2_accuracy.png", dpi=300, bbox_inches="tight")
print("Table S3 and Figure S1 written")
