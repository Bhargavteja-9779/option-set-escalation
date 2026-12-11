"""Generate all manuscript tables (CSV + Markdown) from result files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data  # noqa: E402

from src.preprocessing.text import duplicate_audit  # noqa: E402
from src.statistics.tests import mean_ci  # noqa: E402
from src.utils import RESULTS, TABLES, load_json  # noqa: E402
from src.visualization.plots import NICE  # noqa: E402

DS = ["clinc150", "banking77", "hwu64", "metatool"]


def pm(vals, digits=3):
    mu, sd, lo, hi = mean_ci(np.asarray(vals, float))
    if np.isnan(mu):
        return "–"
    return f"{mu:.{digits}f} ± {sd:.{digits}f}" if len(vals) > 1 else f"{mu:.{digits}f}"


def write(df, name, Q):
    df.to_csv(TABLES / f"{name}{Q}.csv", index=False)
    with open(TABLES / f"{name}{Q}.md", "w") as f:
        f.write(df.to_markdown(index=False))


def main(quick=False):
    Q = "_quick" if quick else ""
    TABLES.mkdir(parents=True, exist_ok=True)
    # T1 datasets + leakage
    rows = []
    for d in DS:
        ds, _, _ = get_data(d)
        sp = ds["splits"]
        au = duplicate_audit(sp["train"]["text"], sp["test"]["text"])
        rows.append({"dataset": NICE[d], "labels": len(ds["labels"]), "train": len(sp["train"]["y"]),
                     "val": len(sp["val"]["y"]), "test": len(sp["test"]["y"]),
                     "OOS (train/val/test)": "/".join(str(int((sp[s]["y"] < 0).sum())) for s in ["train", "val", "test"]),
                     "test items duplicated in train (normalised)": au["test_items_duplicated_in_train"],
                     "within-test duplicates": au["within_test_duplicates"]})
    write(pd.DataFrame(rows), "table1_datasets_leakage", Q)

    rr = pd.read_csv(RESULTS / f"raw_results{Q}.csv")

    def pool(d):
        return "matched" if d == "clinc150" else "all"

    # T2 main results at full K
    rows = []
    methods = ["bpdl", "feat_lr", "mlp", "feat_ovr", "tfidf_lr", "knn", "prototype"]
    for m in methods:
        r = {"method": NICE[m]}
        for d in DS:
            s = rr[(rr.dataset == d) & (rr.method == m) & (rr.pool == pool(d)) & (rr.regime == "random") &
                   (rr.eps == 0.05)]
            if s.empty:
                continue
            N = s.K.max()
            s = s[(s.K == N) & (s.K_cal == N)]
            a = s[s.signal == "choice_ts"]
            r[f"{NICE[d]} acc"] = pm(a.acc_in_scope)
            r[f"{NICE[d]} macro-F1"] = pm(a.macro_f1_in_scope)
            r[f"{NICE[d]} ECE (Choice+TS)"] = pm(a.ece)
            if d == "clinc150":
                best = "noul_platt" if m == "bpdl" else ("noul_platt" if m == "feat_ovr" else "maxlogit")
                o = s[s.signal == best]
                r["CLINC150 OOS-AUROC (Choice+TS)"] = pm(a.oos_auroc)
                r["CLINC150 OOS-AUROC (set-invariant score)"] = pm(o.oos_auroc) + f" [{best}]"
        rows.append(r)
    write(pd.DataFrame(rows), "table2_main_fullK", Q)

    # T3 threshold transfer (eps 0.05 and 0.10, tau fitted at full K), BPDL signals + baselines
    rows = []
    combos = [("bpdl", s) for s in ["choice_msp", "choice_ts", "choice_kts", "maxlogit", "noul", "noul_platt"]] + \
             [("feat_lr", "choice_ts"), ("feat_lr", "maxlogit"), ("mlp", "choice_ts"), ("mlp", "maxlogit"),
              ("feat_ovr", "noul_platt"), ("tfidf_lr", "choice_ts")]
    for eps in [0.05, 0.10]:
        for m, sig in combos:
            r = {"eps": eps, "method": NICE[m], "acceptance signal": NICE[sig]}
            for d in DS:
                s = rr[(rr.dataset == d) & (rr.method == m) & (rr.signal == sig) & (rr.pool == pool(d)) &
                       (rr.regime == "random") & (rr.eps == eps)]
                if s.empty:
                    continue
                N = s.K.max()
                s = s[s.K_cal == N]
                for K in [2, 8, N]:
                    g = s[s.K == K]
                    r[f"{NICE[d]} risk@K={K}"] = pm(g.risk)
                    r[f"{NICE[d]} cov@K={K}"] = pm(g.coverage, 2)
            rows.append(r)
    write(pd.DataFrame(rows), "table3_threshold_transfer", Q)

    # T3b OOS-heavy stress (CLINC)
    rows = []
    for m, sig in combos:
        s = rr[(rr.dataset == "clinc150") & (rr.method == m) & (rr.signal == sig) & (rr.pool == "oos_heavy") &
               (rr.eps == 0.05) & (rr.K_cal == 150)]
        if s.empty:
            continue
        r = {"method": NICE[m], "acceptance signal": NICE[sig]}
        for K in [2, 8, 150]:
            g = s[s.K == K]
            r[f"risk@K={K}"] = pm(g.risk)
            r[f"OOS-AUROC@K={K}"] = pm(g.oos_auroc)
        rows.append(r)
    write(pd.DataFrame(rows), "table3b_oos_heavy_stress", Q)

    # T3c hard distractors
    rows = []
    for m, sig in combos:
        r = {"method": NICE[m], "acceptance signal": NICE[sig]}
        for d in DS:
            s = rr[(rr.dataset == d) & (rr.method == m) & (rr.signal == sig) & (rr.pool == pool(d)) &
                   (rr.regime == "hard") & (rr.eps == 0.05)]
            if s.empty:
                continue
            N = s.K.max()
            s = s[s.K_cal == N]
            for K in [2, 8]:
                g = s[s.K == K]
                r[f"{NICE[d]} acc@K={K}"] = pm(g.acc_in_scope)
                r[f"{NICE[d]} risk@K={K}"] = pm(g.risk)
        rows.append(r)
    write(pd.DataFrame(rows), "table3c_hard_distractors", Q)

    # T4 ablation (CLINC)
    rows = []
    abl_seeds = sorted(rr[rr.method == "bpdl_fullset"].seed.unique().tolist())
    for m in ["bpdl", "bpdl_fullset", "bpdl_no_noul", "bpdl_no_choice", "bpdl_no_oos", "bpdl_dot", "bpdl_learned"]:
        s = rr[(rr.dataset == "clinc150") & (rr.method == m) & (rr.pool == "matched") & (rr.regime == "random") &
               (rr.eps == 0.05) & (rr.K_cal == 150)]
        if abl_seeds:
            s = s[s.seed.isin(abl_seeds)]  # identical seeds for every row of the ablation table
        if s.empty:
            continue
        rank_sig = "noul_platt" if m == "bpdl_no_choice" else "choice_ts"
        acc_sig = "choice_ts" if m == "bpdl_no_noul" else "noul_platt"
        r = {"variant": "Full BPDL" if m == "bpdl" else NICE[m], "n_seeds": s.seed.nunique()}
        for K in [4, 150]:
            r[f"acc@K={K}"] = pm(s[(s.K == K) & (s.signal == rank_sig)].acc_in_scope)
        r["ECE@K=150 (Choice+TS)"] = pm(s[(s.K == 150) & (s.signal == "choice_ts")].ece) if m != "bpdl_no_choice" else "–"
        r["ECE@K=2 (Choice+TS)"] = pm(s[(s.K == 2) & (s.signal == "choice_ts")].ece) if m != "bpdl_no_choice" else "–"
        r[f"accept signal"] = NICE[acc_sig]
        r["risk@K=2"] = pm(s[(s.K == 2) & (s.signal == acc_sig)].risk)
        r["OOS-AUROC@K=150"] = pm(s[(s.K == 150) & (s.signal == acc_sig)].oos_auroc)
        rows.append(r)
    write(pd.DataFrame(rows), "table4_ablation", Q)

    # T5 LLM vs BPDL
    rows = []
    stat = TABLES / f"statistics_llm{Q}.csv"
    ef_p = RESULTS / f"efficiency_items{Q}.csv"
    ef = pd.read_csv(ef_p) if ef_p.exists() else None
    if stat.exists():
        st = pd.read_csv(stat)
        for (d, K), g in st.groupby(["dataset", "K"]):
            r = {"dataset": NICE[d], "K": K, "BPDL acc (seed 11)": f"{g.bpdl_acc.iloc[0]:.3f}"}
            for _, x in g.iterrows():
                r[f"{NICE[x.llm_method]} acc"] = f"{x.llm_acc:.3f} (p={x.holm_p:.2g})"
            if ef is not None and d == "clinc150" and K in ef.K.values:
                for m in ["bpdl", "lik", "noulq", "gen"]:
                    e = ef[(ef.K == K) & (ef.method == m)]
                    r[f"{NICE[m]} median ms"] = f"{1000 * e.latency_s.median():.1f}"
                e = ef[(ef.K == K) & (ef.method == "gen")]
                r["gen prompt tokens (median)"] = int(e.tokens.median())
            rows.append(r)
    write(pd.DataFrame(rows), "table5_llm_vs_bpdl", Q)

    # T6 efficiency
    if ef is not None:
        rows = []
        for (m, K), g in ef.groupby(["method", "K"]):
            rows.append({"method": NICE[m], "K": K, "median latency ms": round(1000 * g.latency_s.median(), 2),
                         "IQR ms": f"{1000*g.latency_s.quantile(.25):.1f}–{1000*g.latency_s.quantile(.75):.1f}",
                         "tokens processed (median)": int(g.tokens.median()),
                         "generated tokens (median)": int(g.gen_tokens.median()),
                         "forward passes (median)": int(g.forward_passes.median()),
                         "GFLOPs (median, analytical)": round(g.flops.median() / 1e9, 3)})
        write(pd.DataFrame(rows), "table6_efficiency", Q)
        es = load_json(RESULTS / f"efficiency_summary{Q}.json")
        write(pd.DataFrame([{k: v for k, v in es.items() if k != "bpdl_head_throughput"}]), "table6b_efficiency_summary", Q)
        write(pd.DataFrame(es["bpdl_head_throughput"]), "table6c_bpdl_head_throughput", Q)

    # T7 robustness
    p = RESULTS / f"robustness{Q}.csv"
    if p.exists():
        rb = pd.read_csv(p)
        rows = []
        for (d, pert, m), g in rb.groupby(["dataset", "perturb", "method"]):
            N = g.K.max()
            a = g[(g.K == N) & (g.signal == "choice_ts") & (g.eps == 0.05)]
            r = {"dataset": NICE[d], "condition": pert, "method": NICE[m], "acc@full K": pm(a.acc_in_scope)}
            for sig in ["choice_ts", "maxlogit", "noul_platt"]:
                x = g[(g.K == 2) & (g.signal == sig) & (g.eps == 0.05)]
                if len(x):
                    r[f"risk@K=2 {NICE[sig]}"] = pm(x.risk)
                x = g[(g.K == N) & (g.signal == sig) & (g.eps == 0.05)]
                if len(x):
                    r[f"risk@full K {NICE[sig]}"] = pm(x.risk)
            rows.append(r)
        write(pd.DataFrame(rows), "table7_robustness", Q)

    # T8 generalisation
    p = RESULTS / f"generalization{Q}.csv"
    if p.exists():
        ge = pd.read_csv(p)
        rows = []
        for (setting, src, tgt, m), g in ge.groupby(["setting", "source", "target", "method"]):
            N = g.K.max()
            r = {"setting": setting, "source": src, "target": tgt, "method": NICE.get(m, m)}
            for K in sorted(g.K.unique()):
                if K in (2, 8, N):
                    r[f"acc@K={'full' if K == N else K}"] = pm(g[g.K == K].acc_in_scope)
            if "n_near_dup_labels" in g and g.n_near_dup_labels.notna().any():
                r["near-duplicate target labels"] = f"{int(g.n_near_dup_labels.iloc[0])}/{int(g.n_labels.iloc[0])}"
            rows.append(r)
        write(pd.DataFrame(rows), "table8_generalization", Q)

    # T9 backbone replication
    p = RESULTS / f"backbone_replication{Q}.csv"
    if p.exists():
        br = pd.read_csv(p)
        rows = []
        for (m, sig), g in br[(br.eps == 0.05) & (br.K_cal == 150)].groupby(["method", "signal"]):
            if sig not in ["choice_ts", "choice_kts", "maxlogit", "noul_platt"]:
                continue
            r = {"method": NICE[m], "signal": NICE[sig], "acc@K=150": pm(g[g.K == 150].acc_in_scope)}
            for K in [2, 8, 150]:
                r[f"risk@K={K}"] = pm(g[g.K == K].risk)
            rows.append(r)
        write(pd.DataFrame(rows), "table9_backbone_replication", Q)

    # T10 exploratory gate: worst-case risk over K and mean coverage, per rule
    p = RESULTS / f"gate_results{Q}.csv"
    if p.exists():
        g = pd.read_csv(p)
        rows = []
        for (d, pool, reg, eps, m, rule), x in g.groupby(["dataset", "pool", "regime", "eps", "method", "rule"]):
            per_seed = x.groupby("seed").agg(maxrisk=("risk", "max"), meancov=("coverage", "mean"),
                                             maxviol=("risk_violation", "max"))
            rows.append({"dataset": NICE[d], "pool": pool, "regime": reg, "eps": eps, "method": NICE.get(m, m),
                         "rule": rule, "max risk over K": pm(per_seed.maxrisk), "max violation over K": pm(per_seed.maxviol),
                         "mean coverage over K": pm(per_seed.meancov), "n_seeds": len(per_seed)})
        write(pd.DataFrame(rows), "table10_gate_exploratory", Q)


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    main("--quick" in sys.argv)
