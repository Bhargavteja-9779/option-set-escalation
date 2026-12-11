"""Main-text tables for the revision (formatted CSVs read by the manuscript builder)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import RESULTS, TABLES  # noqa: E402

DN = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "metatool": "MetaTool"}
A = json.load(open(RESULTS / "analysis_v2.json"))
O = json.load(open(RESULTS / "manuscript_numbers.json"))  # original-protocol numbers (supplementary analyses)
r = pd.read_csv(RESULTS / "core_v2.csv")
MAIN_POOL = {"clinc150": "matched", "banking77": "all", "hwu64": "all", "metatool": "all"}
r["main"] = r.pool == r.dataset.map(MAIN_POOL)

# Table 3: transfer with CIs (long format: one row per dataset x signal)
t = pd.read_csv(TABLES / "v2_transfer_ci.csv")
t["dataset"] = t.dataset.map(DN)
t.columns = ["Dataset", "Signal", "Risk, K = 2 (fitted at N)", "Coverage, K = 2 (fitted at N)",
             "Risk, K = N (fitted at 4)", "Coverage, K = N (fitted at 4)"]
t.to_csv(TABLES / "ms_v2_transfer.csv", index=False)

# Table 4: confirmatory
c = pd.read_csv(TABLES / "v2_confirmatory.csv")
c2 = pd.DataFrame({
    "Hypothesis": c.hypothesis, "Dataset (pool)": [f"{DN[d]} ({'prior-matched' if p == 'matched' else 'OOS-heavy' if p == 'oos_heavy' else 'all'})" for d, p in zip(c.dataset, c.pool)],
    "Mean violation, Choice + TS": c["mean violation, Choice + TS"].map(lambda v: f"{v:.4f}"),
    "Mean violation, Noul + Platt": c["mean violation, Noul + Platt"].map(lambda v: f"{v:.4f}"),
    "Difference [95% CI]": [f"{a:.4f} [{l:.4f}, {h:.4f}]" for a, l, h in zip(c.difference, c["CI low"], c["CI high"])],
    "t (4 df)": c.t.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}"),
    "Holm p": [("– (no violations)" if pd.isna(t) else f"{p:.3g}") for t, p in zip(c.t, c["Holm p"])],
    "Risk at K = 2, Choice / Noul": [f"{a:.3f} / {b:.3f}" for a, b in zip(c["risk K=2 Choice + TS"], c["risk K=2 Noul + Platt"])],
    "Seeds meeting the predicted pattern": c["seeds meeting criterion"].map(lambda v: f"{int(v)}/5"),
})
c2.to_csv(TABLES / "ms_v2_confirmatory.csv", index=False)

# Table 5: risk control
rc = pd.read_csv(TABLES / "v2_riskcontrol.csv")
NICE = {"emp@N": "Empirical, fitted at N", "emp@4": "Empirical, fitted at 4", "emp@K": "Empirical, K-matched",
        "ltt@N": "LTT, fitted at N", "ltt@4": "LTT, fitted at 4", "ltt@K": "LTT, K-matched", "lttbonf@K": "LTT (Bonferroni), K-matched"}
rc2 = pd.DataFrame({"Rule": rc.rule.map(NICE), "Signal": rc.signal,
                    "Violated / cells": [f"{v}/{c_}" for v, c_ in zip(rc.violated, rc.cells)],
                    "Significant": rc["significant violations"], "Abstained": rc.abstained,
                    "Max risk": rc["max risk"].map(lambda v: f"{v:.3f}"), "Coverage": rc["coverage range"]})
rc2.to_csv(TABLES / "ms_v2_riskcontrol.csv", index=False)

# Table 6: human side
h = pd.read_csv(TABLES / "v2_human.csv")
h = h[h.rule.isin(["Fitted at full set", "Fitted at K = 4", "LTT, K-matched", "Cost-minimising, K-matched (ρ = 20)"])]
h2 = pd.DataFrame({"Pool": h.pool.map({"main": "Main", "oos_heavy": "OOS-heavy"}), "Signal": h.signal, "Rule": h.rule, "K": h.K,
                   "Escalations": h["escalations per 1,000"].round(0).astype(int),
                   "Model had it right": h["needless escalations per 1,000"].round(0).astype(int),
                   "OOS share of escalations": h["OOS among escalations"].map(lambda v: f"{v:.2f}"),
                   "Accepted errors": h["accepted errors per 1,000"].map(lambda v: f"{v:.1f}"),
                   "End-to-end errors, r = 0": h["end-to-end errors per 1,000 (h=0.9, r=0.0)"].map(lambda v: f"{v:.1f}"),
                   "End-to-end errors, r = 0.5": h["end-to-end errors per 1,000 (h=0.9, r=0.5)"].map(lambda v: f"{v:.1f}")})
h2 = h2[(h2.Rule != "Fitted at K = 4") & ((h2.Pool == "Main") | (h2.K == "K = 2"))]  # full table: Supplementary Table S19
h2.to_csv(TABLES / "ms_v2_human.csv", index=False)

# Table 7: generalisation
def up(m, d, sig="choice_ts"):
    z = r[(r.method == m) & (r.dataset == d) & r.main & (r.rule == "emp@4") & (r.K == r.N) & (r.signal == sig)]
    return f"{z.risk.mean():.3f}" if len(z) else "–"


def oosh(m, sig):
    z = r[(r.method == m) & (r.dataset == "clinc150") & (r.pool == "oos_heavy") & (r.rule == "emp@N") & (r.K == 2) & (r.signal == sig)]
    return f"{z.risk.mean():.3f}" if len(z) else "–"


g = []
for d in DN:
    g.append({"Setting": f"BPDL, {DN[d]}", "Upward (Choice + TS)": up("bpdl", d), "Small-K OOS (Choice / per-option)":
              (f"{oosh('bpdl', 'choice_ts')} / {oosh('bpdl', 'noul_platt')}" if d == "clinc150" else "–"), "Source": "R"})
g.append({"Setting": "Linear head (CLINC150)", "Upward (Choice + TS)": up("feat_lr", "clinc150"),
          "Small-K OOS (Choice / per-option)": f"{oosh('feat_lr', 'choice_ts')} / {oosh('feat_lr', 'maxlogit')}", "Source": "R"})
g.append({"Setting": "One-vs-rest head (CLINC150)", "Upward (Choice + TS)": up("feat_ovr", "clinc150", "noul_platt") + " (per-option)",
          "Small-K OOS (Choice / per-option)": f"– / {oosh('feat_ovr', 'noul_platt')}", "Source": "R"})
g.append({"Setting": "TF-IDF logistic regression (CLINC150)", "Upward (Choice + TS)": up("tfidf_lr", "clinc150"),
          "Small-K OOS (Choice / per-option)": f"{oosh('tfidf_lr', 'choice_ts')} / {oosh('tfidf_lr', 'maxlogit')}", "Source": "R"})
g.append({"Setting": "Static word vectors (CLINC150)", "Upward (Choice + TS)": O["rep_risk_bpdl_choice_ts_K150_cal4"],
          "Small-K OOS (Choice / per-option)": "–", "Source": "O"})
g.append({"Setting": "RoBERTa-base encoder (3 datasets)", "Upward (Choice + TS)": f"{O['rob_riskup_min']}–{O['rob_riskup_max']}",
          "Small-K OOS (Choice / per-option)": f"{O['rob_clinc150_oos_heavy_bpdl_choice_ts_risk2']} / {O['rob_clinc150_oos_heavy_bpdl_noul_platt_risk2']}", "Source": "O"})
g.append({"Setting": "Open-intent protocol (BANKING77, HWU64)", "Upward (Choice + TS)": f"{O['oi_riskup_min']}–{O['oi_riskup_max']}",
          "Small-K OOS (Choice / per-option)": f"{O['oi_choice_risk2_min']}–{O['oi_choice_risk2_max']} / {O['oi_noul_risk2_min']}–{O['oi_noul_risk2_max']}", "Source": "O"})
pd.DataFrame(g).to_csv(TABLES / "ms_v2_generalisation.csv", index=False)

# Table 8: claims -> evidence
claims = [
    ("Thresholds fitted on small option sets fail on larger ones", "Pre-specified protocol (K_cal = 4), 4 datasets, 5 seeds, controls", "Descriptive"),
    ("Thresholds fitted at the full set are safe at smaller K on traffic with few out-of-scope requests", "H1/H2 contrast, prior-matched pools", "Confirmatory (H1, H2 not supported as stated)"),
    ("Per-option thresholds then escalate many decisions the model had right", "Coverage gap with seed-level CIs; reviewer analysis", "Descriptive / exploratory"),
    ("Choice thresholds accept out-of-scope requests at small K", "H1 on the OOS-heavy pool; open-intent replication; prior control", "Confirmatory (OOS-heavy pool) / exploratory"),
    ("Choice thresholds fail with retrieved shortlists", "Retrieved-shortlist control", "Exploratory"),
    ("K-matched risk-controlled thresholds hold the target", "LTT on an untouched calibration split", "Exploratory"),
    ("K-matched cost-minimising thresholds are cheapest", "Cost analysis with intervals and heterogeneous costs", "Exploratory"),
    ("No rule survives a change in the out-of-scope rate", "OOS-heavy pool; open-intent replication", "Descriptive / exploratory"),
    ("Rules differ in what reviewers receive", "Reviewer analysis (parametric; no participants)", "Exploratory (illustrative)"),
]
pd.DataFrame(claims, columns=["Claim", "Evidence", "Status"]).to_csv(TABLES / "ms_v2_claims.csv", index=False)

# Table 9: guidelines (prioritised)
gl = [
    ("1", "Index escalation thresholds by option-set size K; never reuse a threshold fitted on smaller option sets for larger ones", "D, E", "Realised risk per K band"),
    ("2", "Calibrate on production-like option sets: same sizes, same way of producing options (sampled, curated or retrieved), same out-of-scope rate", "C, E", "Out-of-scope rate per K band; share of shortlists without a correct option"),
    ("3", "When requests may match none of the options, add a per-option (Noul-type) check or guard to normalised confidence", "C (OOS-heavy), E", "Accepted out-of-scope requests (from audits or user reports)"),
    ("4", "Fit each threshold with risk control (when an error rate must be guaranteed) or cost minimisation (when costs are known) on data untouched by training", "E", "Escalations per 1,000 requests; cells where the rule escalates everything"),
    ("5", "Expect review volume to change when workflows change the number of options; plan reviewer capacity per K band", "D, E", "Escalations per reviewer-hour; share of escalations the system had right"),
    ("6", "Tell reviewers why a case was escalated and show out-of-scope candidates without a pre-selected suggestion", "E (reviewer model)", "Reviewer agreement with suggestions, by escalation reason"),
    ("7", "Re-calibrate when the out-of-scope rate, option sources or input quality drift; no tested rule was robust to such shifts", "D, E", "Drift in out-of-scope rate and realised risk"),
    ("8", "Do not treat low calibration error across K as evidence that thresholds transfer", "D", "Risk at each K, not only calibration error"),
]
pd.DataFrame(gl, columns=["Priority", "Recommendation", "Evidence", "Monitoring indicator"]).to_csv(TABLES / "ms_v2_guidelines.csv", index=False)
print("tables written")


# ---- rounded copies of analysis tables for the Supplementary Material
for name in ["v2_cost_tests", "v2_cost", "v2_cost_heterogeneous", "v2_human"]:
    t = pd.read_csv(TABLES / f"{name}.csv")
    for col in t.columns:
        if t[col].dtype.kind == "f":
            if col.lower() in ("p", "holm p"):
                t[col] = t[col].map(lambda v: f"{v:.2g}")
            elif "per 1,000" in col:
                t[col] = t[col].map(lambda v: f"{v:.1f}")
            elif col in ("W", "rho"):
                t[col] = t[col].map(lambda v: f"{v:g}")
            else:
                t[col] = t[col].map(lambda v: f"{v:.3f}")
    t.to_csv(TABLES / f"supp_{name}.csv", index=False)
print("supplementary copies written")
