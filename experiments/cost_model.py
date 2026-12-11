"""Engineering cost model for escalation rules (added in revision 4; uses results/remedies.csv only).

Per request, an accepted wrong decision costs rho (in units of one escalation) and an escalation costs 1;
an accepted correct decision costs 0. The expected cost per request of a threshold rule is therefore

    cost = rho * coverage * risk + (1 - coverage),

where coverage * risk is the fraction of all requests that are accepted AND wrong. Two reference policies:
"escalate all" (cost 1) and "accept all" (cost rho * error rate at coverage 1, computed from the data). By Chow's
rule, a correct-probability threshold of 1 - 1/rho is cost-optimal for a calibrated score, so the target
eps = 0.05 corresponds to rho = 20. Outputs: tables/ms_table_cost.csv, figures/fig19_cost.png,
numbers cost_* in results/manuscript_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import FIGURES, RESULTS, TABLES  # noqa: E402
from src.visualization.plots import INK2, NICE, PALETTE, savefig, style  # noqa: E402

RHOS = [2, 5, 10, 20, 50, 100]
RULES = ["emp@N", "emp@4", "ltt@N", "emp@K", "ltt@K"]
RULE_NICE = {"emp@N": "Empirical, K = N", "emp@4": "Empirical, K = 4", "ltt@N": "LTT, K = N",
             "emp@K": "Empirical, K-matched", "ltt@K": "LTT, K-matched"}
DS = ["clinc150", "banking77", "hwu64", "metatool"]
POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}

r = pd.read_csv(RESULTS / "remedies.csv")
r = r[r.method == "bpdl"].copy()
r["risk0"] = r.risk.fillna(0.0)  # abstain-all cells: nothing accepted, so no accepted errors
r["err_acc"] = r.coverage * r.risk0


def cost(z, rho):
    return float((rho * z.err_acc + (1 - z.coverage)).mean())


cr = pd.read_csv(RESULTS / "cost_rules.csv")
RULE_NICE.update({"cost@N": "Cost-minimising, K = N", "cost@K": "Cost-minimising, K-matched",
                  "emp1/rho@K": "Empirical, ε = 1/ρ, K-matched", "ltt1/rho@K": "LTT, ε = 1/ρ, K-matched",
                  "ltt1/rho@N": "LTT, ε = 1/ρ, K = N"})
EPSRHO = ["emp1/rho@K", "ltt1/rho@N", "ltt1/rho@K"]
FIXED = RULES + EPSRHO
ALL = FIXED + ["cost@N", "cost@K"]


def cost_of(sel_r, sel_c, sig, rule, rho):
    if rule.startswith("cost@") or "1/rho" in rule:
        z = sel_c[(sel_c.signal == sig) & (sel_c.rule == rule) & np.isclose(sel_c.rho, rho)]
        return float(z.cost.mean())
    return cost(sel_r[(sel_r.signal == sig) & (sel_r.rule == rule)], rho)


rows, NUM = [], {}
SEL = {"main": (r[r.pool == r.dataset.map(POOL)], cr[cr.pool.isin(["matched", "all"])]),
       "oos_heavy": (r[r.pool == "oos_heavy"], cr[cr.pool == "oos_heavy"])}
for pool_name, (sr, sc) in SEL.items():
    for sig in ["choice_ts", "noul_platt"]:
        for rule in ALL:
            row = {"pool": "main (4 datasets)" if pool_name == "main" else "CLINC150 OOS-heavy",
                   "signal": "Choice + TS" if sig == "choice_ts" else "Noul + Platt", "threshold rule": RULE_NICE[rule]}
            for rho in RHOS:
                c = cost_of(sr, sc, sig, rule, rho)
                row[f"cost, ρ = {rho}"] = f"{c:.3f}"
                NUM[f"cost_{pool_name}_{sig}_{rule}_{rho}"] = f"{c:.3f}"
            rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(TABLES / "supp_S17_cost.csv", index=False)
keep = [RULE_NICE[x] for x in ["emp@N", "emp@4", "ltt@N", "ltt@K", "ltt1/rho@K", "cost@K"]]
tab[(tab.pool.str.startswith("main")) & tab["threshold rule"].isin(keep)][
    ["signal", "threshold rule"] + [f"cost, ρ = {x}" for x in [5, 20, 100]]].to_csv(TABLES / "ms_table_cost.csv", index=False)
for pool_name, (sr, sc) in SEL.items():
    for rho in RHOS:
        best = min(((cost_of(sr, sc, s_, ru, rho), s_, ru) for s_ in ["choice_ts", "noul_platt"] for ru in ALL))
        NUM[f"cost_best_{pool_name}_{rho}"] = f"{RULE_NICE[best[2]]} ({'Choice + TS' if best[1] == 'choice_ts' else 'Noul + Platt'})"
        fixed = min(((cost_of(sr, sc, s_, ru, rho), s_, ru) for s_ in ["choice_ts", "noul_platt"] for ru in FIXED))
        NUM[f"cost_bestfixed_{pool_name}_{rho}"] = f"{fixed[0]:.3f}"
        NUM[f"cost_bestfixedname_{pool_name}_{rho}"] = f"{RULE_NICE[fixed[2]]} ({'Choice + TS' if fixed[1] == 'choice_ts' else 'Noul + Platt'})"
        NUM[f"cost_saving_{pool_name}_{rho}"] = f"{100 * (1 - best[0] / fixed[0]):.0f}"
        NUM[f"cost_bestval_{pool_name}_{rho}"] = f"{best[0]:.3f}"

# figure: expected cost vs rho (log x), per signal, main pools
style()
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
rgrid = np.array(sorted(cr.rho.unique()))
cols = {"emp@N": PALETTE[0], "emp@4": PALETTE[7], "ltt@N": PALETTE[3], "emp@K": PALETTE[4], "ltt@K": PALETTE[2],
        "ltt1/rho@K": PALETTE[5], "cost@K": PALETTE[6]}
sr, sc = SEL["main"]
for ax, sig in zip(axes, ["choice_ts", "noul_platt"]):
    for ru in ["emp@N", "emp@4", "ltt@N", "ltt@K", "ltt1/rho@K", "cost@K"]:
        ax.plot(rgrid, [cost_of(sr, sc, sig, ru, x) for x in rgrid], color=cols[ru], label=RULE_NICE[ru],
                ls="--" if ru.startswith("emp") else (":" if "1/rho" in ru else "-"), lw=2.6 if ru == "cost@K" else 2.0)
    ax.axhline(1.0, color=INK2, lw=1, ls=":")
    ax.text(2.1, 1.01, "escalate everything", fontsize=8, color=INK2, va="bottom")
    ax.axvline(20, color=INK2, lw=0.8, ls=":")
    ax.text(21, 0.02, "ρ = 1/ε = 20", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Cost of an accepted error / cost of an escalation (ρ)")
    ax.set_title("Choice + TS" if sig == "choice_ts" else "Noul + Platt")
    ax.set_ylim(0, 1.25)
axes[0].set_ylabel("Expected cost per request\n(escalation = 1)")
fig.tight_layout()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
savefig(fig, FIGURES / "fig19_cost.png")

allnum = json.load(open(RESULTS / "manuscript_numbers.json"))
allnum.update(NUM)
json.dump(allnum, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print("cost model written;", len(NUM), "numbers")
print(tab[tab.pool.str.startswith("main")][["signal", "threshold rule", "cost, ρ = 5", "cost, ρ = 20", "cost, ρ = 100"]].to_string())
print({k: v for k, v in NUM.items() if k.startswith(("cost_best", "cost_saving"))})

# paired tests: cost-minimising K-matched vs fixed-target rules, over (dataset, seed, K) cells of the main pools
from scipy.stats import wilcoxon  # noqa: E402

sr, sc = SEL["main"]
trows = []
for sig in ["choice_ts", "noul_platt"]:
    for rho in [5, 20, 100]:
        a = sc[(sc.signal == sig) & (sc.rule == "cost@K") & np.isclose(sc.rho, rho)].set_index(["dataset", "seed", "K"]).cost
        for ru in ["emp@N", "ltt@N", "ltt@K", "ltt1/rho@K"]:
            if "1/rho" in ru:
                z = sc[(sc.signal == sig) & (sc.rule == ru) & np.isclose(sc.rho, rho)].set_index(["dataset", "seed", "K"])
                bcost = z.cost
            else:
                z = sr[(sr.signal == sig) & (sr.rule == ru)].set_index(["dataset", "seed", "K"])
                bcost = rho * z.err_acc + (1 - z.coverage)
            j = a.index.intersection(bcost.index)
            st = wilcoxon(a.loc[j], bcost.loc[j])
            # seed-level test: average over K within each (dataset, seed) first (20 independent-seed pairs)
            ga = a.loc[j].groupby(level=["dataset", "seed"]).mean()
            gb = bcost.loc[j].groupby(level=["dataset", "seed"]).mean()
            st2 = wilcoxon(ga, gb)
            trows.append({"signal": "Choice + TS" if sig == "choice_ts" else "Noul + Platt", "ρ": rho,
                          "comparison": f"cost-minimising K-matched vs {RULE_NICE[ru]}", "cells": len(j),
                          "mean cost difference": f"{(a.loc[j] - bcost.loc[j]).mean():.3f}",
                          "cells cheaper": f"{int((a.loc[j] < bcost.loc[j]).sum())}/{len(j)}", "p_raw": st.pvalue,
                          "dataset-seed pairs cheaper": f"{int((ga < gb).sum())}/{len(ga)}", "p_seed_raw": st2.pvalue})
tt = pd.DataFrame(trows)
from statsmodels.stats.multitest import multipletests  # noqa: E402

tt["Holm p"] = multipletests(tt.p_raw, method="holm")[1]
tt["Holm p"] = tt["Holm p"].map(lambda v: f"{v:.2g}")
tt["Holm p (seed level)"] = [f"{v:.2g}" for v in multipletests(tt.p_seed_raw, method="holm")[1]]
tt.drop(columns=["p_raw", "p_seed_raw"]).to_csv(TABLES / "supp_S18_cost_tests.csv", index=False)
allnum = json.load(open(RESULTS / "manuscript_numbers.json"))
allnum["cost_tests_maxp"] = f"{multipletests(tt.p_raw, method='holm')[1].max():.2g}"
allnum["cost_tests_seed_maxp"] = f"{multipletests(tt.p_seed_raw, method='holm')[1].max():.2g}"
json.dump(allnum, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print(tt.to_string())
allnum = json.load(open(RESULTS / "manuscript_numbers.json"))
sv = [int(allnum[f"cost_saving_main_{x}"]) for x in [10, 20, 50, 100]]
allnum["cost_saving_min10"], allnum["cost_saving_max10"] = str(min(sv)), str(max(sv))
allnum["cost_ntests"] = str(len(tt))
json.dump(allnum, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
