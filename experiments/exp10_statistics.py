"""Experiment 10: statistical validation of the pre-registered hypotheses.

Inputs: results/raw_results.csv (exp07), score bundles, robustness/generalisation CSVs, LLM items.
Outputs: results/statistics.json and tables/statistics_*.csv.

Families and tests:
  F1 main accuracy (full K): per dataset, BPDL (5 seeds) vs every baseline.
     - item level: per-item mean correctness over seeds, paired bootstrap CI of the difference (2000 resamples)
     - exact McNemar per BPDL seed against deterministic baselines (and seed-matched MLP); Holm over baselines
  F2 H1/H2 threshold transfer: realised selective risk of choice_ts vs noul_platt (BPDL), paired over
     (seed x K<K_cal); Wilcoxon signed-rank; Holm over datasets x eps.
  F3 H3 ablation: bpdl vs bpdl_fullset accuracy and ECE per (seed x K), Wilcoxon; Holm.
  F4 H4 LLM comparison: per item & K, BPDL (seed 11) vs gen / lik / noulq correctness, McNemar; Holm.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import matched_mask  # noqa: E402

from src.statistics.tests import holm, mcnemar_exact, mean_ci, paired_bootstrap, wilcoxon  # noqa: E402
from src.utils import RESULTS, TABLES, save_json  # noqa: E402

DATASETS = ["clinc150", "banking77", "hwu64", "metatool"]
BASELINES = ["tfidf_lr", "feat_lr", "feat_ovr", "mlp", "knn", "prototype"]


def correct_full(b, mask=None):
    y = b["y_test"]
    S = b["S_test"]
    c = (S.argmax(1) == y) & (y >= 0)
    ins = y >= 0
    return c[ins]


def main(quick=False):
    q = "_quick" if quick else ""
    out = {}
    # ---------- F1
    f1_rows, pv = [], {}
    for d in DATASETS:
        try:
            bp = [correct_full(load_bundle("bpdl", d, s)) for s in seeds_for("bpdl")]
        except FileNotFoundError:
            continue
        bp_mean = np.mean(bp, 0)
        for bl in BASELINES:
            try:
                bb = [correct_full(load_bundle(bl, d, s)) for s in seeds_for(bl)]
            except FileNotFoundError:
                continue
            bl_mean = np.mean(bb, 0)
            diff, lo, hi = paired_bootstrap(bp_mean, bl_mean)
            mcs = []
            for i, c in enumerate(bp):
                other = bb[i] if len(bb) == len(bp) else bb[0]
                mcs.append(mcnemar_exact(c, other))
            pmax = max(m["p"] for m in mcs)
            pv[f"{d}|{bl}"] = pmax
            f1_rows.append({"dataset": d, "baseline": bl, "bpdl_acc": bp_mean.mean(), "baseline_acc": bl_mean.mean(),
                            "diff": diff, "ci_lo": lo, "ci_hi": hi, "mcnemar_p_max_over_seeds": pmax,
                            "mcnemar_p_min_over_seeds": min(m["p"] for m in mcs),
                            "bpdl_only_correct_mean": np.mean([m["a_only"] for m in mcs]),
                            "baseline_only_correct_mean": np.mean([m["b_only"] for m in mcs])})
    adj = holm(pv)
    for r in f1_rows:
        r["holm_p_conservative"] = adj[f"{r['dataset']}|{r['baseline']}"]
    pd.DataFrame(f1_rows).to_csv(TABLES / f"statistics_main_accuracy{q}.csv", index=False)
    out["F1_main_accuracy"] = f1_rows

    # ---------- F2
    rr = pd.read_csv(RESULTS / f"raw_results{q}.csv")
    f2_rows, pv2 = [], {}
    for d in DATASETS:
        pool = "matched" if d == "clinc150" else "all"
        for eps in [0.05, 0.10]:
            sub = rr[(rr.dataset == d) & (rr.method == "bpdl") & (rr.pool == pool) & (rr.regime == "random") &
                     (rr.eps == eps)]
            if sub.empty:
                continue
            Kc = sub.K.max()
            sub = sub[(sub.K_cal == Kc) & (sub.K < Kc)]
            for other in ["choice_ts", "choice_msp", "choice_kts", "maxlogit"]:
                a_ = sub[sub.signal == other].sort_values(["seed", "K"])
                b_ = sub[sub.signal == "noul_platt"].sort_values(["seed", "K"])
                if a_.empty or b_.empty:
                    continue
                w = wilcoxon(a_.risk_violation.values, b_.risk_violation.values)
                key = f"{d}|eps{eps}|{other}_vs_noul_platt"
                pv2[key] = w["p"]
                f2_rows.append({"dataset": d, "eps": eps, "comparison": f"{other} vs noul_platt",
                                "mean_violation_other": a_.risk_violation.mean(),
                                "mean_violation_noul_platt": b_.risk_violation.mean(),
                                "max_risk_other": a_.risk.max(), "max_risk_noul_platt": b_.risk.max(),
                                "n_pairs": w["n"], "wilcoxon_p": w["p"]})
    adj2 = holm(pv2)
    for r in f2_rows:
        r["holm_p"] = adj2[f"{r['dataset']}|eps{r['eps']}|{r['comparison'].split(' vs')[0]}_vs_noul_platt"]
        r["test"] = "pre-registered H1/H2: downward transfer, prior-matched pool, risk violation"
    # Additional (not pre-registered) contrasts of the same pair of signals, same test, own Holm family:
    extra, pve = [], {}
    for d in DATASETS:
        base_pool = "matched" if d == "clinc150" else "all"
        for label, pool, kc_rule, metric in [("downward, coverage", base_pool, "full", "coverage"),
                                             ("upward (tau at K=4), risk violation", base_pool, "four", "risk_violation"),
                                             ("downward, OOS-heavy pool, risk violation", "oos_heavy", "full", "risk_violation")]:
            sub = rr[(rr.dataset == d) & (rr.method == "bpdl") & (rr.pool == pool) & (rr.regime == "random") & (rr.eps == 0.05)]
            if sub.empty:
                continue
            Kc = sub.K.max() if kc_rule == "full" else 4
            sub = sub[(sub.K_cal == Kc) & (sub.K != Kc)]
            sub = sub[sub.K < Kc] if kc_rule == "full" else sub[sub.K > Kc]
            a_ = sub[sub.signal == "choice_ts"].sort_values(["seed", "K"])
            b_ = sub[sub.signal == "noul_platt"].sort_values(["seed", "K"])
            w = wilcoxon(a_[metric].values, b_[metric].values)
            key = f"{d}|{label}"
            pve[key] = w["p"]
            extra.append({"dataset": d, "eps": 0.05, "comparison": "choice_ts vs noul_platt", "test": label,
                          "mean_violation_other": a_[metric].mean(), "mean_violation_noul_platt": b_[metric].mean(),
                          "metric": metric, "max_risk_other": a_.risk.max(), "max_risk_noul_platt": b_.risk.max(),
                          "n_pairs": w["n"], "wilcoxon_p": w["p"]})
    adje = holm(pve)
    for r in extra:
        r["holm_p"] = adje[f"{r['dataset']}|{r['test']}"]
    f2_rows += extra
    pd.DataFrame(f2_rows).to_csv(TABLES / f"statistics_threshold_transfer{q}.csv", index=False)
    out["F2_threshold_transfer"] = f2_rows

    # ---------- F3
    f3_rows, pv3 = [], {}
    sub = rr[(rr.dataset == "clinc150") & (rr.pool == "matched") & (rr.regime == "random") & (rr.eps == 0.05) &
             (rr.K_cal == 150) & (rr.signal == "choice_ts")]
    full = sub[sub.method == "bpdl"].sort_values(["seed", "K"])
    for ab in ["bpdl_fullset", "bpdl_no_noul", "bpdl_no_oos", "bpdl_dot", "bpdl_learned"]:
        o = sub[sub.method == ab].sort_values(["seed", "K"])
        if ab == "bpdl_no_choice":
            continue  # has no Choice head; compared via its Noul ranking in Table 4
        mg = full.merge(o, on=["seed", "K"], suffixes=("_f", "_a"))  # same seeds only
        if mg.empty:
            continue
        for metric in ["acc_in_scope", "ece"]:
            w = wilcoxon(mg[metric + "_f"].values, mg[metric + "_a"].values)
            pv3[f"{ab}|{metric}"] = w["p"]
            f3_rows.append({"ablation": ab, "metric": metric, "full_mean_same_seeds": mg[metric + "_f"].mean(),
                            "ablation_mean": mg[metric + "_a"].mean(), "seeds": sorted(mg.seed.unique().tolist()),
                            "n_pairs": w["n"], "wilcoxon_p": w["p"]})
    adj3 = holm(pv3)
    for r in f3_rows:
        r["holm_p"] = adj3[f"{r['ablation']}|{r['metric']}"]
    pd.DataFrame(f3_rows).to_csv(TABLES / f"statistics_ablation{q}.csv", index=False)
    out["F3_ablation"] = f3_rows

    # ---------- F4
    f4_rows, pv4 = [], {}
    for d in ["clinc150", "banking77"]:
        p = RESULTS / f"llm_items_{d}{q}.csv"
        if not p.exists():
            continue
        li = pd.read_csv(p)
        b = load_bundle("bpdl", d, seeds_for("bpdl")[0])
        from src.evaluation.kscaling import option_sets

        y = b["y_test"]
        N = b["S_test"].shape[1]
        for K in sorted(li.K.unique()):
            sets = option_sets(f"{d}_test_random", y, N, int(K), "random")
            for meth in ["gen", "lik", "noulq"]:
                g = li[(li.K == K) & (li.method == meth)].sort_values("item")
                if g.empty:
                    continue
                items = g["item"].values
                ins = y[items] >= 0
                Ss = np.take_along_axis(b["S_test"][items], sets[items], 1)
                bp_pred = sets[items][np.arange(len(items)), Ss.argmax(1)]
                c_bp = (bp_pred == y[items])[ins]
                c_ll = (g["pred"].values == y[items])[ins]
                m = mcnemar_exact(c_bp, c_ll)
                key = f"{d}|K{K}|{meth}"
                pv4[key] = m["p"]
                f4_rows.append({"dataset": d, "K": int(K), "llm_method": meth, "bpdl_acc": c_bp.mean(),
                                "llm_acc": c_ll.mean(), "n_items_in_scope": int(ins.sum()), **m})
    adj4 = holm(pv4)
    for r in f4_rows:
        r["holm_p"] = adj4[f"{r['dataset']}|K{r['K']}|{r['llm_method']}"]
    pd.DataFrame(f4_rows).to_csv(TABLES / f"statistics_llm{q}.csv", index=False)
    out["F4_llm"] = f4_rows

    # ---------- F5 (exploratory) gate vs single-threshold rules: risk violation over (seed x K)
    f5_rows, pv5 = [], {}
    gp = RESULTS / f"gate_results{q}.csv"
    if gp.exists():
        g = pd.read_csv(gp)
        g = g[(g.method == "bpdl") & (g.eps == 0.05)]
        for (d, pool, reg), x in g.groupby(["dataset", "pool", "regime"]):
            a_ = x[x.rule == "gate_perK"].sort_values(["seed", "K"])
            for other in ["choice_ts_single", "setinv_single", "perK_noguard"]:
                b_ = x[x.rule == other].sort_values(["seed", "K"])
                if a_.empty or b_.empty:
                    continue
                w = wilcoxon(a_.risk_violation.values, b_.risk_violation.values)
                wc = wilcoxon(a_.coverage.values, b_.coverage.values)
                key = f"{d}|{pool}|{reg}|{other}"
                pv5[key] = w["p"]
                f5_rows.append({"dataset": d, "pool": pool, "regime": reg, "comparison": f"gate_perK vs {other}",
                                "mean_violation_gate": a_.risk_violation.mean(), "mean_violation_other": b_.risk_violation.mean(),
                                "mean_cov_gate": a_.coverage.mean(), "mean_cov_other": b_.coverage.mean(),
                                "wilcoxon_p_violation": w["p"], "wilcoxon_p_coverage": wc["p"], "n_pairs": w["n"]})
        adj5 = holm(pv5)
        for r in f5_rows:
            r["holm_p_violation"] = adj5[f"{r['dataset']}|{r['pool']}|{r['regime']}|{r['comparison'].split(' vs ')[1]}"]
        pd.DataFrame(f5_rows).to_csv(TABLES / f"statistics_gate_exploratory{q}.csv", index=False)
    out["F5_gate_exploratory"] = f5_rows

    # ---------- seed summaries for the main table (full K)
    summ = []
    for d in DATASETS:
        for m in ["bpdl"] + BASELINES + ["bpdl_fullset", "bpdl_no_noul", "bpdl_no_choice", "bpdl_no_oos", "bpdl_dot",
                                        "bpdl_learned"]:
            sub = rr[(rr.dataset == d) & (rr.method == m) & (rr.regime == "random") & (rr.eps == 0.05) &
                     (rr.pool == ("matched" if d == "clinc150" else "all"))]
            if sub.empty:
                continue
            Kf = sub.K.max()
            sub = sub[(sub.K == Kf) & (sub.K_cal == Kf)]
            for sig in sub.signal.unique():
                s2 = sub[sub.signal == sig]
                row = {"dataset": d, "method": m, "signal": sig, "n_seeds": len(s2)}
                for met in ["acc_in_scope", "macro_f1_in_scope", "ece", "aurc", "oos_auroc"]:
                    mu, sd, lo, hi = mean_ci(s2[met].values)
                    row.update({f"{met}_mean": mu, f"{met}_sd": sd, f"{met}_ci_lo": lo, f"{met}_ci_hi": hi})
                summ.append(row)
    pd.DataFrame(summ).to_csv(TABLES / f"seed_summary_fullK{q}.csv", index=False)
    save_json(out, RESULTS / f"statistics{q}.json")
    return out


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    main("--quick" in sys.argv)
