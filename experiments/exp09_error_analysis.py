"""Experiment 9: error analysis.

  - most frequent confusion pairs of the BPDL (seed 11) at the full option set, per dataset,
    with the option-text similarity of the confused pair (are errors between near-synonymous options?)
  - hardest labels (lowest per-label accuracy, mean over seeds)
  - OOS inputs that are accepted at the fitted threshold at K=2 vs K=N, per acceptance signal
  - LLM-vs-BPDL disagreement on the exp02 items: both right / only BPDL / only generation / both wrong,
    with examples where generation succeeds and BPDL fails, and vice versa
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import label_similarity  # noqa: E402

from src.evaluation.kscaling import option_sets  # noqa: E402
from src.preprocessing.text import humanize_label, token_jaccard  # noqa: E402
from src.utils import RESULTS, TABLES, save_json  # noqa: E402


def main(quick=False):
    q = "_quick" if quick else ""
    out = {}
    for d in ["clinc150", "banking77", "hwu64", "metatool"]:
        try:
            bundles = [load_bundle("bpdl", d, s) for s in seeds_for("bpdl")]
        except FileNotFoundError:
            continue
        ds, F, L = get_data(d)
        labels = [humanize_label(l) for l in ds["labels"]]
        sim = label_similarity(L)
        y = bundles[0]["y_test"]
        ins = y >= 0
        pred = bundles[0]["S_test"].argmax(1)
        err = ins & (pred != y)
        pairs = Counter(zip(y[err], pred[err]))
        conf_rows = [{"dataset": d, "gold": labels[g], "pred": labels[p], "count": c,
                      "option_text_cosine": float(sim[g, p]), "token_jaccard": token_jaccard(labels[g], labels[p])}
                     for (g, p), c in pairs.most_common(15)]
        # similarity of confused pairs vs random pairs
        err_sims = [sim[g, p] for g, p in zip(y[err], pred[err])]
        rng = np.random.default_rng(0)
        N = len(labels)
        rp = rng.integers(0, N, size=(5000, 2))
        rp = rp[rp[:, 0] != rp[:, 1]]
        per_label = []
        accs = np.stack([(b["S_test"].argmax(1) == y) for b in bundles]).mean(0)
        for k in range(N):
            m = y == k
            per_label.append({"dataset": d, "label": labels[k], "acc_mean_over_seeds": float(accs[m].mean()),
                              "n": int(m.sum())})
        per_label = sorted(per_label, key=lambda r: r["acc_mean_over_seeds"])[:10]
        out[d] = {"n_errors_seed11": int(err.sum()), "error_rate_seed11": float(err.sum() / ins.sum()),
                  "mean_option_cosine_confused_pairs": float(np.mean(err_sims)) if err_sims else None,
                  "mean_option_cosine_random_pairs": float(np.mean(sim[rp[:, 0], rp[:, 1]])),
                  "top_confusions": conf_rows, "hardest_labels": per_label}
        pd.DataFrame(conf_rows).to_csv(TABLES / f"error_confusions_{d}{q}.csv", index=False)
        # OOS accepted with high confidence (CLINC only), per signal, at K=2 and K=N
        if (y < 0).any():
            b = bundles[0]
            rr = pd.read_csv(RESULTS / f"raw_results{q}.csv")
            texts = ds["splits"]["test"]["text"]
            oos_rows = []
            for K in [2, N]:
                sets = option_sets(f"{d}_test_random", y, N, K, "random")
                Ss = np.take_along_axis(b["S_test"], sets, 1)
                Ts = np.take_along_axis(b["T_test"], sets, 1)
                j = Ss.argmax(1)
                p = np.exp(Ss - Ss.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                cm = p.max(1)
                qn = 1 / (1 + np.exp(-Ts[np.arange(len(j)), j]))
                oo = y < 0
                oos_rows.append({"K": K, "mean_choice_conf_oos": float(cm[oo].mean()),
                                 "frac_oos_choice_conf_ge_0.9": float((cm[oo] >= 0.9).mean()),
                                 "mean_noul_prob_oos": float(qn[oo].mean()),
                                 "frac_oos_noul_ge_0.9": float((qn[oo] >= 0.9).mean()),
                                 "theoretical_floor_choice": 1.0 / K})
                if K == 2:
                    top = np.argsort(-(qn * oo))[:8]
                    out[d]["oos_high_noul_examples_K2"] = [
                        {"text": texts[i], "selected_option": labels[sets[i, j[i]]], "noul": float(qn[i]),
                         "choice_conf": float(cm[i])} for i in top]
            out[d]["oos_confidence_vs_K"] = oos_rows
            del rr
        # LLM vs BPDL disagreement
        p_llm = RESULTS / f"llm_items_{d}{q}.csv"
        if p_llm.exists():
            li = pd.read_csv(p_llm)
            texts = ds["splits"]["test"]["text"]
            b = bundles[0]
            dis = []
            ex_gen_only, ex_bp_only = [], []
            for K in sorted(li.K.unique()):
                g = li[(li.K == K) & (li.method == "gen")].sort_values("item")
                items = g["item"].values
                sets = option_sets(f"{d}_test_random", y, N, int(K), "random")
                Ss = np.take_along_axis(b["S_test"][items], sets[items], 1)
                bp = sets[items][np.arange(len(items)), Ss.argmax(1)]
                yy = y[items]
                m = yy >= 0
                cb, cg = (bp == yy) & m, (g["pred"].values == yy) & m
                dis.append({"K": int(K), "both_right": int((cb & cg).sum()), "bpdl_only": int((cb & ~cg)[m].sum()),
                            "gen_only": int((~cb & cg)[m].sum()), "both_wrong": int((~cb & ~cg)[m].sum()),
                            "gen_unparseable": int((g["pred"].values == -3).sum()),
                            "gen_said_none": int((g["pred"].values == -2).sum()),
                            "gen_none_on_oos": int(((g["pred"].values == -2) & (yy < 0)).sum()),
                            "n_oos": int((yy < 0).sum())})
                for idx in np.where(~cb & cg)[0][:3]:
                    ex_gen_only.append({"K": int(K), "text": texts[items[idx]], "gold": labels[yy[idx]],
                                        "bpdl": labels[bp[idx]]})
                for idx in np.where(cb & ~cg & m)[0][:2]:
                    ex_bp_only.append({"K": int(K), "text": texts[items[idx]], "gold": labels[yy[idx]],
                                       "gen_output": str(g["raw_output"].values[idx])})
            out[d]["llm_vs_bpdl"] = dis
            out[d]["examples_gen_right_bpdl_wrong"] = ex_gen_only[:10]
            out[d]["examples_bpdl_right_gen_wrong"] = ex_bp_only[:10]
            pd.DataFrame(dis).to_csv(TABLES / f"error_llm_vs_bpdl_{d}{q}.csv", index=False)
    save_json(out, RESULTS / f"error_analysis{q}.json")
    return out


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    main("--quick" in sys.argv)
