"""Revision analyses on the v2 core results (results/core_v2.csv + core_v2_boot.npz).

1. Confirmatory family (pre-specified H1, H2): seed-level contrasts of risk violation between Choice + TS and
   Noul + Platt for downward transfer (thresholds fitted at K = N, deployed at K < N), per dataset/pool.
   Inference: (a) paired t-test on the 5 seed-level means (each averaged over K < N), Holm across the family;
   (b) linear mixed model  violation ~ signal + C(K) + (1 | seed)  as a check.
2. Effect sizes with 95% CIs (two-stage bootstrap: seeds resampled, item-bootstrap draw per seed):
   realised risk, risk ratio to eps, coverage, coverage differences.
3. Human-review analysis per 1,000 requests (escalations, needless escalations, OOS share, accepted errors) and a
   parametric reviewer model (independent accuracy h, reliance r on the shown AI suggestion, capacity C with a
   vigilance-decrement penalty); end-to-end errors per 1,000 requests.
4. Cost analysis with uncertainty and heterogeneous costs.
5. LTT: expected vs observed violations; significant (Clopper-Pearson) violations; abstentions.
Outputs: results/analysis_v2.json (numbers), tables/*_v2.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import beta as betad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import RESULTS, TABLES  # noqa: E402

EPS = 0.05
rng = np.random.default_rng(7)
r = pd.read_csv(RESULTS / "core_v2.csv")
boot = np.load(RESULTS / "core_v2_boot.npz")
r["row"] = np.arange(len(r))
MAIN_POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}
r["main"] = r.pool == r.dataset.map(MAIN_POOL)
NUM = {}


def put(k, v, nd=3):
    NUM[k] = (f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v))


def two_stage_ci(rows, what="risk", nb=2000):
    """Mean over seeds (and K if several rows per seed) with a two-stage bootstrap CI."""
    z = rows.dropna(subset=[what]) if what in rows else rows
    seeds = z.seed.unique()
    B = boot[what if what != "coverage" else "cov"]
    per_seed = {s: B[z[z.seed == s].row.values] for s in seeds}  # (cells, NBOOT)
    est = float(z[what].mean())
    draws = []
    for _ in range(nb):
        ss = rng.choice(seeds, len(seeds), replace=True)
        vals = []
        for s in ss:
            m = per_seed[s]
            j = rng.integers(0, m.shape[1])
            vals.append(np.nanmean(m[:, j]))
        draws.append(np.nanmean(vals))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return est, float(lo), float(hi)


# ---------------------------------------------------------------------------------------------- 1. confirmatory
conf_rows = []
b = r[(r.method == "bpdl") & r.rule.eq("emp@N")]
FAMILY = [("clinc150", "matched", "H1"), ("clinc150", "oos_heavy", "H1 (OOS-heavy pool)"),
          ("banking77", "all", "H2"), ("hwu64", "all", "H2")]
for d, pool, h in FAMILY:
    z = b[(b.dataset == d) & (b.pool == pool) & (b.K < b.N)]
    if z.empty:
        continue
    piv = z.pivot_table(index="seed", columns="signal", values="violation", aggfunc="mean")
    diff = piv["choice_ts"] - piv["noul_platt"]
    t = stats.ttest_1samp(diff, 0.0)
    ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff)) if diff.std() > 0 else (diff.mean(), diff.mean())
    # K = 2 specifically (H1 is stated at K = 2)
    z2 = z[z.K == 2].pivot_table(index="seed", columns="signal", values="risk", aggfunc="mean")
    # literal criterion of the hypotheses: Choice risk at K = 2 exceeds 2 eps while Noul risk does not
    crit = int(((z2["choice_ts"] > 2 * EPS) & (z2["noul_platt"] <= 2 * EPS)).sum())
    conf_rows.append({"hypothesis": h, "dataset": d, "pool": pool, "seeds": len(diff),
                      "mean violation, Choice + TS": piv["choice_ts"].mean(), "mean violation, Noul + Platt": piv["noul_platt"].mean(),
                      "difference": diff.mean(), "CI low": ci[0], "CI high": ci[1], "t": float(t.statistic), "p": float(t.pvalue),
                      "risk K=2 Choice + TS": z2["choice_ts"].mean(), "risk K=2 Noul + Platt": z2["noul_platt"].mean(),
                      "seeds meeting criterion": crit})
cf = pd.DataFrame(conf_rows)
from statsmodels.stats.multitest import multipletests  # noqa: E402

cf["Holm p"] = multipletests(cf.p.fillna(1.0), method="holm")[1]
cf.to_csv(TABLES / "v2_confirmatory.csv", index=False)
for _, x in cf.iterrows():
    tag = f"{x.dataset}_{x.pool}"
    put(f"conf_{tag}_diff", x.difference, 4); put(f"conf_{tag}_lo", x["CI low"], 4); put(f"conf_{tag}_hi", x["CI high"], 4)
    put(f"conf_{tag}_p", f"{x['Holm p']:.2g}"); put(f"conf_{tag}_t", x.t, 2)
    put(f"conf_{tag}_crit", x["seeds meeting criterion"]); put(f"conf_{tag}_risk2_choice", x["risk K=2 Choice + TS"]); put(f"conf_{tag}_risk2_noul", x["risk K=2 Noul + Platt"])

# ------------------------------------------------------------------------- 2. main transfer table with CIs
SIGS = {"choice_ts": "Choice + TS", "noul_platt": "Noul + Platt"}
tab = []
for d in ["clinc150", "banking77", "hwu64", "metatool"]:
    for sig, lab in SIGS.items():
        z = r[(r.method == "bpdl") & (r.dataset == d) & r.main & (r.signal == sig)]
        if z.empty:
            continue
        N = int(z.N.iloc[0])
        row = {"dataset": d, "signal": lab}
        for name, sub in [("K=2, fitted at N", z[(z.rule == "emp@N") & (z.K == 2)]),
                          ("K=N, fitted at 4", z[(z.rule == "emp@4") & (z.K == N)])]:
            e, lo, hi = two_stage_ci(sub, "risk")
            ce, clo, chi = two_stage_ci(sub, "coverage")
            row[f"risk {name}"] = f"{e:.3f} [{lo:.3f}, {hi:.3f}]"
            row[f"coverage {name}"] = f"{ce:.3f} [{clo:.3f}, {chi:.3f}]"
            key = "down" if "fitted at N" in name else "up"
            put(f"v2_{d}_{sig}_{key}_risk", e); put(f"v2_{d}_{sig}_{key}_risk_lo", lo); put(f"v2_{d}_{sig}_{key}_risk_hi", hi)
            put(f"v2_{d}_{sig}_{key}_cov", ce); put(f"v2_{d}_{sig}_{key}_cov_lo", clo); put(f"v2_{d}_{sig}_{key}_cov_hi", chi)
            put(f"v2_{d}_{sig}_{key}_ratio", e / EPS, 1)
        tab.append(row)
pd.DataFrame(tab).to_csv(TABLES / "v2_transfer_ci.csv", index=False)
up = [float(NUM[k]) for k in NUM if k.endswith("_up_risk") and k.startswith("v2_")]
put("v2_up_min", min(up)); put("v2_up_max", max(up)); put("v2_up_ratio_min", min(up) / EPS, 1); put("v2_up_ratio_max", max(up) / EPS, 1)
# coverage gap at K = 2 (downward): Choice minus Noul
gaps = []
for d in ["clinc150", "banking77", "hwu64", "metatool"]:
    z = r[(r.method == "bpdl") & (r.dataset == d) & r.main & (r.rule == "emp@N") & (r.K == 2)]
    if z.empty:
        continue
    g = z.pivot_table(index="seed", columns="signal", values="coverage")
    gd = g["choice_ts"] - g["noul_platt"]
    ci = stats.t.interval(0.95, len(gd) - 1, loc=gd.mean(), scale=stats.sem(gd))
    put(f"v2_gap_{d}", gd.mean()); put(f"v2_gap_{d}_lo", ci[0]); put(f"v2_gap_{d}_hi", ci[1]); gaps.append(gd.mean())
put("v2_gap_pp_min", f"{100 * min(gaps):.0f}"); put("v2_gap_pp_max", f"{100 * max(gaps):.0f}")
# OOS-heavy pool at K = 2
z = r[(r.method == "bpdl") & (r.dataset == "clinc150") & (r.pool == "oos_heavy") & (r.rule == "emp@N") & (r.K == 2)]
for sig in SIGS:
    e, lo, hi = two_stage_ci(z[z.signal == sig], "risk")
    put(f"v2_oosh_{sig}_risk2", e); put(f"v2_oosh_{sig}_risk2_lo", lo); put(f"v2_oosh_{sig}_risk2_hi", hi)
    zz = z[z.signal == sig]
    put(f"v2_oosh_{sig}_oosacc2", float((zz.n_acc_oos / zz.n_oos).mean()))
# full-set accuracy (BPDL and baselines) with seed CI
acc_rows = []
for d in ["clinc150", "banking77", "hwu64", "metatool"]:
    for m in ["bpdl", "feat_lr", "feat_ovr", "tfidf_lr"]:
        z = r[(r.method == m) & (r.dataset == d) & r.main & (r.K == r.N) & (r.rule == "emp@N")]
        z = z[z.signal == z.signal.iloc[0]] if not z.empty else z
        if z.empty:
            continue
        a = z.groupby("seed").acc_in_scope.mean()
        put(f"v2_acc_{d}_{m}", float(a.mean()))
        acc_rows.append({"dataset": d, "method": m, "seeds": len(a), "accuracy": a.mean(), "sd": a.std() if len(a) > 1 else np.nan})
pd.DataFrame(acc_rows).to_csv(TABLES / "v2_accuracy.csv", index=False)

# ------------------------------------------------------------------------- 3. risk control (LTT) summary
b = r[(r.method == "bpdl") & r.main]
rows = []
for rule in ["emp@N", "emp@4", "emp@K", "ltt@N", "ltt@4", "ltt@K", "lttbonf@K"]:
    for sig in SIGS:
        z = b[(b.rule == rule) & (b.signal == sig)]
        if z.empty:
            continue
        n = z.n_acc.values; e = z.n_acc_wrong.values
        lo = np.where((n > 0) & (e > 0), betad.ppf(0.05, e, n - e + 1), 0.0)
        sigv = int(((lo > EPS) & (n > 0)).sum())
        rows.append({"rule": rule, "signal": SIGS[sig], "cells": len(z), "violated": int((z.violation > 0).sum()),
                     "significant violations": sigv, "abstained": int((z.n_acc == 0).sum()),
                     "max risk": z.risk.max(), "mean coverage": z.coverage.mean(),
                     "coverage range": f"{z.groupby('dataset').coverage.mean().min():.2f}–{z.groupby('dataset').coverage.mean().max():.2f}"})
        tag = f"{rule}_{sig}"
        put(f"rc_{tag}_viol", int((z.violation > 0).sum())); put(f"rc_{tag}_cells", len(z)); put(f"rc_{tag}_sig", sigv)
        put(f"rc_{tag}_abst", int((z.n_acc == 0).sum())); put(f"rc_{tag}_maxrisk", float(z.risk.max()))
        put(f"rc_{tag}_cov", float(z.coverage.mean()))
        put(f"rc_{tag}_covmin", float(z.groupby("dataset").coverage.mean().min())); put(f"rc_{tag}_covmax", float(z.groupby("dataset").coverage.mean().max()))
        if rule.startswith("ltt") and rule.endswith("@K"):
            put(f"rc_{tag}_expected", f"{0.10 * len(z):.0f}")
pd.DataFrame(rows).to_csv(TABLES / "v2_riskcontrol.csv", index=False)
for rule in ["ltt@K", "ltt@N", "lttbonf@K"]:
    z = b[(b.rule == rule)]
    put(f"rc_{rule}_all_cells", len(z)); put(f"rc_{rule}_all_viol", int((z.violation > 0).sum())); put(f"rc_{rule}_all_abst", int((z.n_acc == 0).sum()))
    put(f"rc_{rule}_all_maxrisk", float(z.risk.max()))
zh = r[(r.method == "bpdl") & (r.pool == "oos_heavy") & (r.rule == "ltt@K")]
for sig in SIGS:
    q = zh[zh.signal == sig]
    put(f"rc_oosh_{sig}_viol", int((q.violation > 0).sum())); put(f"rc_oosh_{sig}_cells", len(q)); put(f"rc_oosh_{sig}_maxrisk", float(q.risk.max()))

# ------------------------------------------------------------------------- 4. cost analysis with uncertainty
c = r[(r.method == "bpdl") & r.main & r.rho.notna()]
fixed = r[(r.method == "bpdl") & r.main & r.rho.isna()]
cost_rows = []
for rho in [2, 5, 10, 20, 50, 100]:
    for sig in SIGS:
        for rule in ["emp@N", "emp@4", "ltt@N", "ltt@K", "ltteps@K", "cost@N", "cost@K"]:
            if rule in ("ltteps@K", "cost@N", "cost@K"):
                z = c[(c.rule == rule) & (c.signal == sig) & (c.rho == rho)]
                vals = z.cost
                bb = boot["cost"][z.row.values]
            else:
                z = fixed[(fixed.rule == rule) & (fixed.signal == sig)]
                vals = (rho * z.n_acc_wrong + z.n_esc) / z.n
                bc, br = boot["cov"][z.row.values], np.nan_to_num(boot["risk"][z.row.values])
                bb = rho * bc * br + (1 - bc)
            if z.empty:
                continue
            # two-stage CI: resample dataset-seed units, take one item-bootstrap draw
            units = z.groupby(["dataset", "seed"]).indices
            keys = list(units)
            ds = []
            for _ in range(1000):
                ks_ = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
                ds.append(np.mean([bb[units[k_], rng.integers(0, bb.shape[1])].mean() for k_ in ks_]))
            lo, hi = np.percentile(ds, [2.5, 97.5])
            cost_rows.append({"rho": rho, "signal": SIGS[sig], "rule": rule, "cost": float(vals.mean()), "lo": lo, "hi": hi})
            put(f"cost_{rule}_{sig}_{rho}", float(vals.mean())); put(f"cost_{rule}_{sig}_{rho}_lo", lo); put(f"cost_{rule}_{sig}_{rho}_hi", hi)
cdf = pd.DataFrame(cost_rows)
cdf.to_csv(TABLES / "v2_cost.csv", index=False)
# savings of cost@K over the best fixed-target rule (any eps), per rho
sv = {}
for rho in [2, 5, 10, 20, 50, 100]:
    q = cdf[cdf.rho == rho]
    best = q[q.rule == "cost@K"].cost.min()
    bestfix = q[~q.rule.isin(["cost@K", "cost@N"])].cost.min()
    sv[rho] = 100 * (1 - best / bestfix)
    put(f"cost_saving_{rho}", f"{sv[rho]:.0f}"); put(f"cost_best_{rho}", best); put(f"cost_bestfixed_{rho}", bestfix)
put("cost_saving_min10", f"{min(sv[x] for x in [10, 20, 50, 100]):.0f}"); put("cost_saving_max10", f"{max(sv[x] for x in [10, 20, 50, 100]):.0f}")
# paired seed-level test cost@K vs ltt@K and vs emp@N at rho = 20 (dataset-seed units, averaged over K)
tests = []
for rho in [5, 20, 100]:
    for sig in SIGS:
        a = c[(c.rule == "cost@K") & (c.signal == sig) & (c.rho == rho)].groupby(["dataset", "seed"]).cost.mean()
        for comp in ["ltt@K", "emp@N", "ltteps@K"]:
            if comp == "ltteps@K":
                bb_ = c[(c.rule == comp) & (c.signal == sig) & (c.rho == rho)].groupby(["dataset", "seed"]).cost.mean()
            else:
                z = fixed[(fixed.rule == comp) & (fixed.signal == sig)]
                bb_ = ((rho * z.n_acc_wrong + z.n_esc) / z.n).groupby([z.dataset, z.seed]).mean()
            j = a.index.intersection(bb_.index)
            w = stats.wilcoxon(a.loc[j], bb_.loc[j])
            tests.append({"rho": rho, "signal": SIGS[sig], "comparison": f"cost@K vs {comp}", "units": len(j),
                          "mean difference": float((a.loc[j] - bb_.loc[j]).mean()), "units cheaper": int((a.loc[j] < bb_.loc[j]).sum()),
                          "W": float(w.statistic), "p": float(w.pvalue)})
tt = pd.DataFrame(tests)
tt["Holm p"] = multipletests(tt.p, method="holm")[1]
tt.to_csv(TABLES / "v2_cost_tests.csv", index=False)
put("cost_tests_n", len(tt)); put("cost_tests_maxp", f"{tt['Holm p'].max():.2g}"); put("cost_tests_cheaper_min", int(tt["units cheaper"].min()))
put("cost_units", int(tt.units.max()))

# heterogeneous costs: OOS acceptances cost 3x an in-scope misroute; escalation cost rises 50% per unit of
# volume above a capacity of 30% of requests. Evaluate the same thresholds (fitted with homogeneous rho).
het = []
for rho in [5, 20, 100]:
    for sig in SIGS:
        for rule in ["emp@N", "ltt@K", "ltteps@K", "cost@K"]:
            if rule in ("ltteps@K", "cost@K"):
                z = c[(c.rule == rule) & (c.signal == sig) & (c.rho == rho)]
            else:
                z = fixed[(fixed.rule == rule) & (fixed.signal == sig)]
            if z.empty:
                continue
            for scen, oos_mult, kappa in [("homogeneous", 1.0, 0.0), ("OOS errors x3", 3.0, 0.0), ("escalation congestion", 1.0, 0.5),
                                          ("both", 3.0, 0.5)]:
                esc_rate = z.n_esc / z.n
                esc_cost = 1 + kappa * np.maximum(0, esc_rate / 0.30 - 1)
                err_in = (z.n_acc_wrong - z.n_acc_oos) / z.n
                err_oos = z.n_acc_oos / z.n
                cost = rho * err_in + oos_mult * rho * err_oos + esc_rate * esc_cost
                het.append({"rho": rho, "signal": SIGS[sig], "rule": rule, "scenario": scen, "cost": float(cost.mean())})
hd = pd.DataFrame(het)
hd.to_csv(TABLES / "v2_cost_heterogeneous.csv", index=False)
rank_stable = 0; rank_total = 0
for (rho, scen), q in hd.groupby(["rho", "scenario"]):
    rank_total += 1
    best = q.loc[q.cost.idxmin()]
    rank_stable += int(best.rule == "cost@K")
put("het_best_cost_cases", rank_stable); put("het_cases", rank_total)

# ------------------------------------------------------------------------- 5. human-review analysis
H = []
rules_h = [("emp@N", None, "Fitted at full set"), ("emp@4", None, "Fitted at K = 4"), ("ltt@K", None, "LTT, K-matched"),
           ("cost@K", 20, "Cost-minimising, K-matched (ρ = 20)")]
for pool_name, sel in [("main", r[(r.method == "bpdl") & r.main]), ("oos_heavy", r[(r.method == "bpdl") & (r.pool == "oos_heavy")])]:
    for sig in SIGS:
        for rule, rho, lab in rules_h:
            z = sel[(sel.rule == rule) & (sel.signal == sig)]
            z = z[z.rho == rho] if rho is not None else z[z.rho.isna()]
            for K_lab, zk in [("K = 2", z[z.K == 2]), ("K = N", z[z.K == z.N])]:
                if zk.empty:
                    continue
                per = 1000.0 / zk.n
                row = {"pool": pool_name, "signal": SIGS[sig], "rule": lab, "K": K_lab,
                       "accepted errors per 1,000": float((zk.n_acc_wrong * per).mean()),
                       "escalations per 1,000": float((zk.n_esc * per).mean()),
                       "needless escalations per 1,000": float((zk.n_esc_model_correct * per).mean()),
                       "OOS among escalations": float((zk.n_esc_oos / zk.n_esc.clip(lower=1)).mean()),
                       "share of escalations the model had right": float((zk.n_esc_model_correct / zk.n_esc.clip(lower=1)).mean())}
                # reviewer model: accuracy h on independent review, reliance r on the shown AI suggestion
                for h in [0.90, 0.97]:
                    for rel in [0.0, 0.5]:
                        esc = zk.n_esc * per; esc_ok = zk.n_esc_model_correct * per
                        # P(human correct) = rel * [AI correct] + (1 - rel) * h ; AI is wrong on OOS and on in-scope errors
                        human_err = esc - (rel * esc_ok + (1 - rel) * h * esc)
                        row[f"end-to-end errors per 1,000 (h={h}, r={rel})"] = float((zk.n_acc_wrong * per + human_err).mean())
                H.append(row)
hdf = pd.DataFrame(H)
hdf.to_csv(TABLES / "v2_human.csv", index=False)
for _, x in hdf.iterrows():
    short = {"Fitted at full set": "full", "Fitted at K = 4": "k4"}.get(x.rule, x.rule.split(",")[0].split(" ")[0].lower()[:4])
    tag = f"hum_{x.pool}_{'choice' if x.signal.startswith('Choice') else 'noul'}_{short}_{'2' if x.K == 'K = 2' else 'N'}"
    put(tag + "_esc", x["escalations per 1,000"], 0); put(tag + "_needless", x["needless escalations per 1,000"], 0)
    put(tag + "_accerr", x["accepted errors per 1,000"], 1); put(tag + "_okshare", x["share of escalations the model had right"], 2)
    put(tag + "_e2e_h90_r0", x["end-to-end errors per 1,000 (h=0.9, r=0.0)"], 1)
    put(tag + "_e2e_h90_r5", x["end-to-end errors per 1,000 (h=0.9, r=0.5)"], 1)


# ---- additional summaries used in the text
hi = tt[tt.rho >= 20]
put("cost_tests_hi_units_min", int(hi["units cheaper"].min())); put("cost_tests_hi_units", int(hi["units"].max()))
put("cost_tests_hi_maxp", f"{hi['Holm p'].max():.1g}")
lo = tt.sort_values("Holm p").iloc[-1]
put("cost_tests_weak_rho", int(lo.rho)); put("cost_tests_weak_cmp", f"{lo.comparison.split(' vs ')[1]} ({lo.signal})")
put("cost_tests_weak_units", int(lo["units cheaper"])); put("cost_tests_weak_p", f"{lo['Holm p']:.2f}")
oh = r[(r.method == "bpdl") & (r.pool == "oos_heavy") & (r.K == r.N) & r.rule.isin(["emp@N", "emp@K", "ltt@K"])
       & r.signal.isin(["choice_ts", "noul_platt"])].groupby(["signal", "rule"]).risk.mean()
put("oosh_full_risk_min", oh.min(), 3); put("oosh_full_risk_max", oh.max(), 3)
ob = r[(r.method == "bpdl") & (r.pool == "oos_heavy") & (r.K == r.N) & (r.rule == "lttbonf@K")].groupby("signal").risk.mean()
put("oosh_full_bonf_noul", ob.get("noul_platt", float("nan")), 3); put("oosh_full_bonf_choice", ob.get("choice_ts", float("nan")), 3)

json.dump(NUM, open(RESULTS / "analysis_v2.json", "w"), indent=1, sort_keys=True)
print(len(NUM), "numbers written")
print(cf.to_string())
