"""Compact tables for the main text (tables/ms_*.csv), derived only from result files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.statistics.tests import mean_ci  # noqa: E402
from src.utils import RESULTS, TABLES  # noqa: E402

N = {"clinc150": 150, "banking77": 77, "hwu64": 65, "metatool": 199}
POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}
DN = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "metatool": "MetaTool"}
SIGN = {"choice_msp": "Choice (raw)", "choice_ts": "Choice + TS", "choice_kts": "Choice + K-aware TS",
        "maxlogit": "Max logit", "energy": "Energy", "noul": "Noul (raw)", "noul_platt": "Noul + Platt"}
MN = {"bpdl": "BPDL (Jev-style)", "feat_lr": "LR head", "mlp": "MLP head", "feat_ovr": "One-vs-rest (DOC-style)",
      "tfidf_lr": "TF-IDF + LR", "knn": "kNN", "prototype": "Prototype router"}


def pm(v, d=3):
    mu, sd, lo, hi = mean_ci(np.asarray(v, float))
    if np.isnan(mu):
        return "–"
    return f"{mu:.{d}f} ± {sd:.{d}f}" if len(v) > 1 else f"{mu:.{d}f}"


rr = pd.read_csv(RESULTS / "raw_results.csv")


def sel(d, m, sig, K, Kc=None, pool=None, regime="random", eps=0.05):
    return rr[(rr.dataset == d) & (rr.method == m) & (rr.signal == sig) & (rr.K == K) & (rr.K_cal == (Kc or N[d])) &
              (rr.pool == (pool or POOL[d])) & (rr.regime == regime) & (rr.eps == eps)]


rows = []
for m in MN:
    r = {"Method": MN[m]}
    for d in N:
        r[f"{DN[d]} accuracy"] = pm(sel(d, m, "choice_ts", N[d]).acc_in_scope)
    r["CLINC150 ECE (Choice+TS)"] = pm(sel("clinc150", m, "choice_ts", 150).ece)
    rows.append(r)
pd.DataFrame(rows).to_csv(TABLES / "ms_table2_accuracy.csv", index=False)

rows = []
for d in N:
    for sig in ["choice_ts", "choice_kts", "maxlogit", "noul_platt"]:
        if sel(d, "bpdl", sig, 2).empty:
            continue
        rows.append({"Dataset": DN[d], "Acceptance signal": SIGN[sig],
                     "Risk, K = 2 (τ fitted at N)": pm(sel(d, "bpdl", sig, 2).risk),
                     "Coverage, K = 2 (τ fitted at N)": pm(sel(d, "bpdl", sig, 2).coverage, 2),
                     "Risk, K = N (τ fitted at K = 4)": pm(sel(d, "bpdl", sig, N[d], Kc=4).risk),
                     "Coverage, K = N (τ fitted at K = 4)": pm(sel(d, "bpdl", sig, N[d], Kc=4).coverage, 2)})
pd.DataFrame(rows).to_csv(TABLES / "ms_table3_transfer.csv", index=False)

rows = []
for m, sigs in [("bpdl", list(SIGN)), ("feat_lr", ["choice_ts", "maxlogit"]), ("feat_ovr", ["choice_ts", "noul_platt"])]:
    for sig in sigs:
        r = {"Model": MN[m], "Signal": SIGN[sig]}
        for K in [2, 8, 150]:
            r[f"risk K={K}"] = pm(sel("clinc150", m, sig, K, pool="oos_heavy").risk)
        r["OOS-AUROC K=2"] = pm(sel("clinc150", m, sig, 2, pool="oos_heavy").oos_auroc)
        rows.append(r)
pd.DataFrame(rows).to_csv(TABLES / "ms_table4_oosheavy.csv", index=False)

g = pd.read_csv(RESULTS / "gate_results.csv")
g = g[(g.method == "bpdl") & (g.eps == 0.05)]
RN = {"choice_ts_single": "Choice+TS, single τ", "setinv_single": "Noul, single τ", "perK_noguard": "Choice+TS, τ(K)",
      "guard_singleK": "Noul guard + single τ", "gate_perK": "Noul guard + τ(K)",
      "gate_interp_heldoutK": "Noul guard + interp. τ(K) (held-out K)"}
rows = []
for rule, nm in RN.items():
    r = {"Rule": nm}
    for d, pool, reg, lab in [("clinc150", "matched", "random", "CLINC150 matched"), ("clinc150", "oos_heavy", "random", "CLINC150 OOS-heavy"),
                              ("banking77", "all", "hard", "BANKING77 hard"), ("hwu64", "all", "hard", "HWU64 hard")]:
        x = g[(g.dataset == d) & (g.pool == pool) & (g.regime == reg) & (g.rule == rule)]
        ps = x.groupby("seed").agg(mr=("risk", "max"), mc=("coverage", "mean"))
        r[f"{lab}: max risk"] = pm(ps.mr)
        if lab == "CLINC150 matched" or lab == "CLINC150 OOS-heavy":
            r[f"{lab}: mean cov."] = pm(ps.mc, 2)
    rows.append(r)
pd.DataFrame(rows).to_csv(TABLES / "ms_table7_gate.csv", index=False)

li = pd.read_csv(RESULTS / "llm_items_clinc150.csv")
st = pd.read_csv(TABLES / "statistics_llm.csv")
ef = pd.read_csv(RESULTS / "efficiency_items.csv") if (RESULTS / "efficiency_items.csv").exists() else None
rows = []
for K in sorted(li.K.unique()):
    x = li[(li.K == K) & (li.gold >= 0)]
    r = {"K": int(K)}
    for m, nm in [("gen", "Generation"), ("lik", "Option likelihood"), ("noulq", "Prompted Noul")]:
        y = x[x.method == m]
        r[f"{nm} acc."] = f"{(y.pred == y.gold).mean():.3f}"
    s = st[(st.dataset == "clinc150") & (st.K == K)]
    r["BPDL acc."] = f"{s.bpdl_acc.iloc[0]:.3f}" if len(s) else "–"
    gg = li[(li.K == K) & (li.method == "gen")]
    r["Gen. unparseable"] = f"{(gg.pred == -3).mean():.3f}"
    r["Gen. prompt tokens"] = int(gg.prompt_tokens.median())
    if ef is not None:
        for m, nm in [("gen", "Gen. ms"), ("bpdl_uncached", "BPDL ms (options encoded)"), ("bpdl", "BPDL ms (options cached)")]:
            e = ef[(ef.K == K) & (ef.method == m)]
            r[nm] = f"{1000 * e.latency_s.median():.0f}" if len(e) else "–"
    rows.append(r)
pd.DataFrame(rows).to_csv(TABLES / "ms_table6_llm.csv", index=False)
import json
nums = json.load(open(RESULTS / "manuscript_numbers.json")) if (RESULTS / "manuscript_numbers.json").exists() else {}
up = [float(sel(d, "bpdl", sg, N[d], Kc=4).risk.mean()) for d in N for sg in SIGN if len(sel(d, "bpdl", sg, N[d], Kc=4))]
cg = [float(sel(d, "bpdl", "choice_ts", 2).coverage.mean() - sel(d, "bpdl", "noul_platt", 2).coverage.mean()) for d in N if len(sel(d, "bpdl", "choice_ts", 2))]
_rem = pd.read_csv(RESULTS / "remedies.csv")
_rem = _rem[(_rem.method == "bpdl") & (_rem.rule == "emp@K") & _rem.signal.isin(["choice_ts", "noul_platt"]) &
            (_rem.pool == _rem.dataset.map({"clinc150": "matched"}).fillna("all"))]
_vf = _rem.assign(v=_rem.violation > 0).groupby(["dataset", "signal"]).v.mean()
g = pd.DataFrame([
    {"Deployment situation": "Option-set size K varies between requests",
     "Recommended acceptance rule": "Fit and store one threshold per K with a finite-sample risk-control procedure (Learn-then-Test); look it up by K at request time",
     "What to avoid": f"Reusing a threshold fitted on small option sets for larger ones (realised risk {min(up):.3f}-{max(up):.3f} against a 0.05 target)",
     "Evidence": "Sections 6.2, 6.4, 6.11"},
    {"Deployment situation": "A written guarantee on the error rate of accepted decisions is required",
     "Recommended acceptance rule": "K-matched Learn-then-Test thresholds on calibration data whose OOS prior matches production; enough calibration data at large K",
     "What to avoid": f"Empirical thresholds (point estimates) even when K-matched: {100*_vf.min():.0f}-{100*_vf.max():.0f}% of (seed, K) cells exceeded the target; risk-control thresholds fitted at a smaller K; a single threshold fitted at the full set (safe but low coverage)",
     "Evidence": "Section 6.11"},
    {"Deployment situation": "The costs of an accepted error and of an escalation are known (ratio ρ)",
     "Recommended acceptance rule": "Per-K threshold that minimises ρ·P(accept and wrong) + P(escalate) on calibration data",
     "What to avoid": "A fixed risk target far from ε = 1/ρ: at ρ = 100, all but one ε = 0.05 rule cost more than escalating everything",
     "Evidence": "Section 6.12"},
    {"Deployment situation": "Requests may match none of the options (out-of-scope traffic)",
     "Recommended acceptance rule": "Add a per-option (Noul) guard to Choice decisions",
     "What to avoid": "Choice confidence alone at small K: its floor is 1/K, so out-of-scope inputs are often accepted",
     "Evidence": "Sections 3.1, 6.2, 6.4"},
    {"Deployment situation": "Only in-scope requests; K smaller than at calibration",
     "Recommended acceptance rule": "Choice confidence with temperature scaling",
     "What to avoid": f"Per-option (Noul / max-logit) thresholds alone: safe, but escalate an extra {min(cg):.2f}-{max(cg):.2f} of decisions at K = 2",
     "Evidence": "Section 6.2"},
    {"Deployment situation": "Production distractors are more similar than calibration distractors",
     "Recommended acceptance rule": "Calibrate on option sets with production-like distractors",
     "What to avoid": "K-indexed thresholds fitted on random distractors", "Evidence": "Section 6.4"},
    {"Deployment situation": "Out-of-scope prior or input quality may drift",
     "Recommended acceptance rule": "Monitor realised risk per K band and re-fit thresholds",
     "What to avoid": "Assuming validation calibration transfers: no rule tested was robust to prior or corruption shift",
     "Evidence": "Sections 6.2, 6.8"},
    {"Deployment situation": "Choosing a calibrator",
     "Recommended acceptance rule": "Temperature scaling keeps ECE low, but verify risk at each K",
     "What to avoid": "Treating low ECE as evidence that thresholds transfer", "Evidence": "Section 6.3"},
    {"Deployment situation": "Option texts change per request",
     "Recommended acceptance rule": "Budget one encoder pass for the options; cache recurring option texts",
     "What to avoid": "Assuming cached-option latency when options are new", "Evidence": "Section 6.5"},
])
g.to_csv(TABLES / "ms_table8_guidelines.csv", index=False)
print("manuscript tables written")
