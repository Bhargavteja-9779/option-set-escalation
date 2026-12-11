"""Extract every number quoted in the manuscript text from the result files -> results/manuscript_numbers.json.
The manuscript source uses {{key}} placeholders that scripts/fill_manuscript.py replaces with these values,
so no number in the text is typed by hand."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.statistics.tests import mean_ci  # noqa: E402
from src.utils import RESULTS, TABLES, load_json  # noqa: E402

R = RESULTS
N = {"clinc150": 150, "banking77": 77, "hwu64": 65, "metatool": 199}
POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}
NUM = {}


def f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def put(k, v, d=3):
    NUM[k] = f(v, d) if isinstance(v, (float, np.floating)) else v


def ms(vals, d=3):
    mu, sd, lo, hi = mean_ci(np.asarray(vals, float))
    return f"{mu:.{d}f} ± {sd:.{d}f}"


rr_path = R / "raw_results.csv"
rr = pd.read_csv(rr_path if rr_path.exists() else R / "raw_results_mainpreview.csv")


def sel(d, m, sig, K, Kc=None, eps=0.05, pool=None, regime="random"):
    Kc = Kc or N[d]
    pool = pool or POOL[d]
    return rr[(rr.dataset == d) & (rr.method == m) & (rr.signal == sig) & (rr.K == K) & (rr.K_cal == Kc) &
              (rr.eps == eps) & (rr.pool == pool) & (rr.regime == regime)]


for d in N:
    for m in ["bpdl", "feat_lr", "mlp", "tfidf_lr", "feat_ovr", "knn", "prototype"]:
        x = sel(d, m, "choice_ts", N[d])
        if len(x):
            put(f"acc_{d}_{m}", ms(x.acc_in_scope))
            put(f"accmean_{d}_{m}", float(x.acc_in_scope.mean()))
        x2 = sel(d, m, "choice_ts", 2)
        if len(x2):
            put(f"acc2_{d}_{m}", float(x2.acc_in_scope.mean()))
    for sig in ["choice_msp", "choice_ts", "choice_kts", "maxlogit", "noul", "noul_platt", "energy"]:
        for K in [2, 8, N[d]]:
            x = sel(d, "bpdl", sig, K)
            if len(x):
                put(f"risk_{d}_{sig}_K{K}", float(x.risk.mean()))
                put(f"cov_{d}_{sig}_K{K}", float(x.coverage.mean()))
                put(f"ece_{d}_{sig}_K{K}", float(x.ece.mean()))
        x = sel(d, "bpdl", sig, N[d], Kc=4)
        if len(x):
            put(f"riskup_{d}_{sig}", float(x.risk.mean()))
            put(f"covup_{d}_{sig}", float(x.coverage.mean()))
        x = sel(d, "bpdl", sig, 2, regime="hard")
        if len(x):
            put(f"riskhard2_{d}_{sig}", float(x.risk.mean()))
    put(f"accgain_{d}", float(sel(d, "bpdl", "choice_ts", 2).acc_in_scope.mean() - sel(d, "bpdl", "choice_ts", N[d]).acc_in_scope.mean()))
    put(f"covgap2_{d}", float(sel(d, "bpdl", "choice_ts", 2).coverage.mean() - sel(d, "bpdl", "noul_platt", 2).coverage.mean()))
    for m, sig in [("feat_lr", "choice_ts"), ("feat_lr", "maxlogit"), ("mlp", "choice_ts"), ("mlp", "maxlogit"),
                   ("feat_ovr", "noul_platt")]:
        x = sel(d, m, sig, N[d], Kc=4)
        if len(x):
            put(f"riskup_{d}_{m}_{sig}", float(x.risk.mean()))
        x = sel(d, m, sig, 2)
        if len(x):
            put(f"cov2_{d}_{m}_{sig}", float(x.coverage.mean()))
# OOS-heavy
for sig in ["choice_msp", "choice_ts", "choice_kts", "maxlogit", "noul_platt", "energy"]:
    for K in [2, 8, 150]:
        x = sel("clinc150", "bpdl", sig, K, pool="oos_heavy")
        if len(x):
            put(f"oosh_risk_{sig}_K{K}", float(x.risk.mean()))
            put(f"oosh_auroc_{sig}_K{K}", float(x.oos_auroc.mean()))
            put(f"oosh_confoos_{sig}_K{K}", float(x.mean_conf_oos.mean()))
    for m in ["feat_lr", "feat_ovr", "mlp"]:
        for s2 in ["choice_ts", "maxlogit", "noul_platt"]:
            x = sel("clinc150", m, s2, 2, pool="oos_heavy")
            if len(x):
                put(f"oosh_risk_{m}_{s2}_K2", float(x.risk.mean()))
# statistics
for name in ["statistics_threshold_transfer", "statistics_main_accuracy", "statistics_ablation", "statistics_llm",
             "statistics_gate_exploratory"]:
    p = TABLES / f"{name}.csv"
    if p.exists():
        NUM[f"table_{name}"] = str(p.name)
st = TABLES / "statistics_threshold_transfer.csv"
if st.exists():
    s = pd.read_csv(st)
    for _, r in s.iterrows():
        put(f"p_tt_{r.dataset}_{int(r.eps*100)}_{r.comparison.split(' vs')[0]}", f"{r.holm_p:.2g}")
sm = TABLES / "statistics_main_accuracy.csv"
if sm.exists():
    s = pd.read_csv(sm)
    for _, r in s.iterrows():
        put(f"diff_{r.dataset}_{r.baseline}", f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]")
        put(f"pmain_{r.dataset}_{r.baseline}", f"{r.holm_p_conservative:.2g}")
# gate
gp = R / "gate_results.csv"
if gp.exists():
    g = pd.read_csv(gp)
    g = g[(g.method == "bpdl") & (g.eps == 0.05)]
    for (d, pool, reg, rule), x in g.groupby(["dataset", "pool", "regime", "rule"]):
        per_seed = x.groupby("seed").agg(mr=("risk", "max"), mc=("coverage", "mean"))
        put(f"gate_maxrisk_{d}_{pool}_{reg}_{rule}", float(per_seed.mr.mean()))
        put(f"gate_meancov_{d}_{pool}_{reg}_{rule}", float(per_seed.mc.mean()))
        for K in [2, 4, 16, N[d]]:
            y = x[x.K == K]
            if len(y):
                put(f"gate_risk_{d}_{pool}_{reg}_{rule}_K{K}", float(y.risk.mean()))
                put(f"gate_cov_{d}_{pool}_{reg}_{rule}_K{K}", float(y.coverage.mean()))
# LLM
for d in ["clinc150", "banking77"]:
    p = R / f"llm_items_{d}.csv"
    if p.exists():
        li = pd.read_csv(p)
        for (m, K), x in li.groupby(["method", "K"]):
            ins = x[x.gold >= 0]
            put(f"llm_acc_{d}_{m}_K{K}", float((ins.pred == ins.gold).mean()))
            if m == "gen":
                put(f"llm_unparse_{d}_K{K}", float((x.pred == -3).mean()))
                put(f"llm_none_{d}_K{K}", float((x.pred == -2).mean()))
                oo = x[x.gold < 0]
                if len(oo):
                    put(f"llm_none_oos_{d}_K{K}", float((oo.pred == -2).mean()))
                put(f"llm_ptok_{d}_K{K}", int(x.prompt_tokens.median()))
                put(f"llm_gtok_{d}_K{K}", float(x.gen_tokens.mean()), 1)
sl = TABLES / "statistics_llm.csv"
if sl.exists():
    s = pd.read_csv(sl)
    for _, r in s.iterrows():
        put(f"llm_bpdlacc_{r.dataset}_K{r.K}", float(r.bpdl_acc))
        put(f"llm_p_{r.dataset}_{r.llm_method}_K{r.K}", f"{r.holm_p:.2g}")
ef = R / "efficiency_items.csv"
if ef.exists():
    e = pd.read_csv(ef)
    for (m, K), x in e.groupby(["method", "K"]):
        put(f"lat_{m}_K{K}", float(1000 * x.latency_s.median()), 1)
        put(f"gflops_{m}_K{K}", float(x.flops.median() / 1e9), 2)
        put(f"fp_{m}_K{K}", int(x.forward_passes.median()))
        if m == "bpdl":
            put(f"headlat_K{K}", float(1000 * x.head_latency_s.median()), 2)
            put(f"enclat_K{K}", float(1000 * x.encode_latency_s.median()), 1)
    es = load_json(R / "efficiency_summary.json")
    put("params_backbone", f"{es['backbone_params_total']/1e6:.1f}M")
    put("params_head", f"{es['bpdl_head_params']/1e6:.2f}M")
    put("peak_rss", f"{es['peak_rss_mb']:.0f}")
    for r in es["bpdl_head_throughput"]:
        put(f"headthr_K{r['K']}", f"{r['decisions_per_s_head_batch256']:.0f}")
# ablation
if (rr.method == "bpdl_fullset").any():
    seeds = sorted(rr[rr.method == "bpdl_fullset"].seed.unique())
    for m in ["bpdl", "bpdl_fullset", "bpdl_no_noul", "bpdl_no_choice", "bpdl_no_oos", "bpdl_dot", "bpdl_learned"]:
        rank_sig = "noul_platt" if m == "bpdl_no_choice" else "choice_ts"
        acc_sig = "choice_ts" if m == "bpdl_no_noul" else "noul_platt"
        for K in [4, 150]:
            x = sel("clinc150", m, rank_sig, K)
            x = x[x.seed.isin(seeds)]
            if len(x):
                put(f"abl_acc_{m}_K{K}", float(x.acc_in_scope.mean()))
        x = sel("clinc150", m, acc_sig, 150)
        x = x[x.seed.isin(seeds)]
        if len(x):
            put(f"abl_oosauroc_{m}", float(x.oos_auroc.mean()))
        x = sel("clinc150", m, "choice_ts", 2)
        x = x[x.seed.isin(seeds)]
        if len(x):
            put(f"abl_ece2_{m}", float(x.ece.mean()))
        x = sel("clinc150", m, acc_sig, 2, pool="oos_heavy")
        x = x[x.seed.isin(seeds)]
        if len(x):
            put(f"abl_ooshrisk2_{m}", float(x.risk.mean()))
# robustness / generalization / replication
p = R / "robustness.csv"
if p.exists():
    rb = pd.read_csv(p)
    for (d, pert, m), x in rb.groupby(["dataset", "perturb", "method"]):
        y = x[(x.K == N[d]) & (x.signal == "choice_ts") & (x.eps == 0.05)]
        put(f"rob_acc_{d}_{pert}_{m}", float(y.acc_in_scope.mean()))
        for sig in ["choice_ts", "noul_platt", "maxlogit"]:
            y = x[(x.K == N[d]) & (x.signal == sig) & (x.eps == 0.05)]
            if len(y):
                put(f"rob_risk_{d}_{pert}_{m}_{sig}", float(y.risk.mean()))
            y2 = x[(x.K == 2) & (x.signal == sig) & (x.eps == 0.05)]
            if len(y2):
                put(f"rob_risk2_{d}_{pert}_{m}_{sig}", float(y2.risk.mean()))
p = R / "generalization.csv"
if p.exists():
    ge = pd.read_csv(p)
    for (setting, src, tgt, m), x in ge.groupby(["setting", "source", "target", "method"]):
        for K in sorted(x.K.unique()):
            put(f"gen_{setting}_{src}_{tgt}_{m}_K{K}", float(x[x.K == K].acc_in_scope.mean()))
        if "n_near_dup_labels" in x and x.n_near_dup_labels.notna().any():
            put(f"gen_neardup_{src}_{tgt}", f"{int(x.n_near_dup_labels.iloc[0])}/{int(x.n_labels.iloc[0])}")
p = R / "backbone_replication.csv"
if p.exists():
    br = pd.read_csv(p)
    for (m, sig), x in br[(br.eps == 0.05)].groupby(["method", "signal"]):
        for K, Kc in [(2, 150), (150, 4), (150, 150)]:
            y = x[(x.K == K) & (x.K_cal == Kc)]
            if len(y):
                put(f"rep_risk_{m}_{sig}_K{K}_cal{Kc}", float(y.risk.mean()))
                put(f"rep_cov_{m}_{sig}_K{K}_cal{Kc}", float(y.coverage.mean()))
        y = x[(x.K == 150) & (x.K_cal == 150)]
        put(f"rep_acc_{m}", float(y.acc_in_scope.mean()))


# threshold-transfer pattern for ablation variants (architecture robustness of the finding)
for m in ["bpdl_dot", "bpdl_fullset", "bpdl_learned"]:
    for sig in ["choice_ts", "noul_platt"]:
        x = sel("clinc150", m, sig, 150, Kc=4)
        if len(x):
            put(f"abl_riskup_{m}_{sig}", float(x.risk.mean()))
        x = sel("clinc150", m, sig, 2)
        if len(x):
            put(f"abl_cov2_{m}_{sig}", float(x.coverage.mean()))
        x = sel("clinc150", m, sig, 2, pool="oos_heavy")
        if len(x):
            put(f"abl_ooshrisk2_{m}_{sig}", float(x.risk.mean()))
ss = R / "sampling_sensitivity.csv"
if ss.exists():
    z = pd.read_csv(ss)
    z = z[z.method == "bpdl"]
    vals = []
    for (d, pool), zz in z.groupby(["dataset", "pool"]):
        for K, Kc in [(2, N[d]), (N[d], 4)]:
            w = zz[(zz.K == K) & (zz.K_cal == Kc) & (zz.signal == "choice_ts")].groupby("sampling_seed").risk.mean()
            vals.append(w.max() - w.min())
    put("sampling_max_range", float(max(vals)))
# ranges used in the abstract
_up = [float(NUM[f"riskup_{d}_{sig}"]) for d in N for sig in ["choice_msp", "choice_ts", "choice_kts", "maxlogit", "noul", "noul_platt", "energy"] if f"riskup_{d}_{sig}" in NUM]
put("riskup_min", min(_up)); put("riskup_max", max(_up))
_cg = [float(NUM[f"covgap2_{d}"]) for d in N]
put("covgap_min", min(_cg)); put("covgap_max", max(_cg))
NUM["covgap_pp_min"], NUM["covgap_pp_max"] = f"{100 * min(_cg):.0f}", f"{100 * max(_cg):.0f}"
# datasets
dv = load_json(R / "design_study_val.json")
for k, v in dv.items():
    put(f"design_{k.split('_')[0]}", float(v["best_val_acc"]))
json.dump(NUM, open(R / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print(len(NUM), "numbers written")
