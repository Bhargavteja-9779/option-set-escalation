"""Generate every figure from machine-readable results (no manually typed values)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402

from src.evaluation.kscaling import option_sets  # noqa: E402
from src.evaluation.metrics import sigmoid, softmax  # noqa: E402
from src.statistics.tests import mean_ci  # noqa: E402
from src.utils import FIGURES, RESULTS, load_json  # noqa: E402
from src.visualization.plots import ENTITY_COLOR, INK, INK2, NICE, PALETTE, savefig, style  # noqa: E402

DS = ["clinc150", "banking77", "hwu64", "metatool"]
Q = ""


def agg(df, keys, val):
    rows = []
    for k, g in df.groupby(keys):
        m, sd, lo, hi = mean_ci(g[val].values)
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "mean": m, "lo": lo, "hi": hi, "n": len(g)})
    return pd.DataFrame(rows)


def line_by(ax, a, series_col, order, xlog=True):
    for s in order:
        g = a[a[series_col] == s].sort_values("K")
        if g.empty:
            continue
        c = ENTITY_COLOR.get(s, INK2)
        ax.plot(g.K, g["mean"], "-o", color=c, label=NICE.get(s, s), ms=4)
        if (g.n > 1).any():
            ax.fill_between(g.K, g.lo, g.hi, color=c, alpha=0.15, lw=0)
    if xlog:
        ax.set_xscale("log", base=2)
        ks = sorted(a.K.unique())
        ax.set_xticks(ks)
        ax.set_xticklabels([str(int(k)) for k in ks])
    ax.set_xlabel("Option-set size K")


def pool_of(d):
    return "matched" if d == "clinc150" else "all"


def fig_concept():
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(0, 125)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, t, fc="#f3f2ee", ec=INK2, fs=9.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arr(x1, y1, x2, y2, c=INK2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=c, lw=1.3))

    # (a) generation
    ax.text(0, 60, "(a) Open-ended generation (LLM)", fontsize=11.5, fontweight="bold", color=INK, va="top")
    box(1, 43, 20, 11, "Input x + prompt\nlisting all K options")
    box(27, 43, 15, 11, "Decoder LM")
    for i, t in enumerate(["token 1", "token 2", "token 3", "\u2026"]):
        box(48 + i * 11.5, 45, 9.5, 7, t, fc="#e9f1fb", fs=9)
    box(96, 43, 27, 11, "Parse text \u2192 option\n(may fail; no calibrated\nconfidence)", fc="#fbece5")
    arr(21.8, 48.5, 26.2, 48.5)
    arr(42.8, 48.5, 47.2, 48.5)
    arr(92.2, 48.5, 95.2, 48.5)
    ax.text(48, 41.2, "sequential: one forward pass per generated token; prompt length grows with K",
            fontsize=8.8, color=INK2, va="top", style="italic")

    # (b) bounded parallel decision
    ax.text(0, 35, "(b) Bounded parallel decision layer (Jev-style BPDL)", fontsize=11.5, fontweight="bold", color=INK, va="top")
    box(1, 20, 17, 9, "Input x")
    box(1, 3, 17, 11, "Option texts\no\u2081 \u2026 o\u2096\n(given at request time)")
    box(24, 20, 21, 9, "Frozen LM encoder\n+ input tower \u2192 u")
    box(24, 3, 21, 11, "Frozen LM encoder\n+ option tower \u2192 v\u2081\u2026v\u2096\n(cacheable)")
    box(52, 9, 25, 16, "Shared pair scorer\n(u, v\u2096) \u2192 (s\u2096, t\u2096)\nall K pairs in parallel", fc="#e9f1fb", bold=False)
    box(84, 18.5, 23, 11, "Choice  p = softmax(s/T)\ndepends on the whole set\np\u2096* \u2265 1/K", fc="#fbece5", fs=9)
    box(84, 3, 23, 11, "Noul  q\u2096 = \u03c3(t\u2096)\nper option,\nset-invariant", fc="#e6f5ee", fs=9)
    box(111, 9, 13, 16, "accept if\nscore \u2265 \u03c4\n\nelse\nescalate", fc="#f3f2ee", fs=9)
    arr(18.8, 24.5, 23.2, 24.5)
    arr(18.8, 8.5, 23.2, 8.5)
    arr(45.8, 24.5, 51.2, 20)
    arr(45.8, 8.5, 51.2, 14)
    arr(77.8, 20, 83.2, 23.5)
    arr(77.8, 14, 83.2, 8.5)
    arr(107.8, 24, 110.2, 20)
    arr(107.8, 8.5, 110.2, 14)
    ax.text(52, 6.5, "k* = argmax\u2096 s\u2096", fontsize=9, color=INK2, ha="left", va="top", style="italic")
    savefig(fig, FIGURES / f"fig01_concept_llm_vs_bpdl{Q}.png")


def top_legend(fig, ax, ncol=None):
    """One shared legend above all panels (never overlaps data)."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol or len(l), frameon=False, fontsize=8.5)


def fig_accuracy(rr):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2))
    axes = axes.flatten()
    for ax, d in zip(axes, DS):
        sub = rr[(rr.dataset == d) & (rr.pool == pool_of(d)) & (rr.regime == "random") & (rr.eps == 0.05) &
                 (rr.signal == "choice_ts") & (rr.K_cal == rr.groupby("dataset").K.transform("max"))]
        a = agg(sub, ["method", "K"], "acc_in_scope")
        line_by(ax, a, "method", ["bpdl", "feat_lr", "mlp", "feat_ovr", "tfidf_lr", "knn", "prototype"])
        ax.set_title(NICE[d])
        ax.set_ylabel("In-scope accuracy")
    fig.tight_layout()
    top_legend(fig, axes[0], ncol=4)
    savefig(fig, FIGURES / f"fig02_accuracy_vs_K{Q}.png")


SIGS = ["choice_msp", "choice_ts", "choice_kts", "maxlogit", "noul", "noul_platt"]


def fig_transfer(rr, eps=0.05):
    fig, axes = plt.subplots(2, len(DS), figsize=(11, 6.8), sharex="col")
    for j, d in enumerate(DS):
        base = rr[(rr.dataset == d) & (rr.method == "bpdl") & (rr.pool == pool_of(d)) & (rr.regime == "random") &
                  (rr.eps == eps)]
        if base.empty:
            continue
        N = base.K.max()
        for i, Kc in enumerate([N, 4]):
            sub = base[base.K_cal == Kc]
            a = agg(sub, ["signal", "K"], "risk")
            ax = axes[i, j]
            line_by(ax, a, "signal", SIGS)
            ax.axhline(eps, color=INK, lw=1, ls="--")
            ax.text(ax.get_xlim()[0] if False else sorted(a.K.unique())[0], eps, f" target ε={eps}", va="bottom",
                    fontsize=7, color=INK)
            ax.axvline(Kc, color=INK2, lw=0.8, ls=":")
            ax.set_title(f"{NICE[d]}\nthreshold fitted at K = {int(Kc)}", fontsize=9.5)
            ax.set_ylabel("Realised selective risk")
    fig.tight_layout()
    top_legend(fig, axes[0, 0], ncol=6)
    savefig(fig, FIGURES / f"fig03_threshold_transfer_risk_eps{int(eps*100)}{Q}.png")
    fig, axes = plt.subplots(2, len(DS), figsize=(11, 6.8), sharex="col")
    for j, d in enumerate(DS):
        base = rr[(rr.dataset == d) & (rr.method == "bpdl") & (rr.pool == pool_of(d)) & (rr.regime == "random") &
                  (rr.eps == eps)]
        if base.empty:
            continue
        N = base.K.max()
        for i, Kc in enumerate([N, 4]):
            a = agg(base[base.K_cal == Kc], ["signal", "K"], "coverage")
            ax = axes[i, j]
            line_by(ax, a, "signal", SIGS)
            ax.axvline(Kc, color=INK2, lw=0.8, ls=":")
            ax.set_title(f"{NICE[d]}\nthreshold fitted at K = {int(Kc)}", fontsize=9.5)
            ax.set_ylabel("Coverage (accepted fraction)")
    fig.tight_layout()
    top_legend(fig, axes[0, 0])
    savefig(fig, FIGURES / f"fig04_threshold_transfer_coverage_eps{int(eps*100)}{Q}.png")


def fig_ece(rr):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2))
    axes = axes.flatten()
    for ax, d in zip(axes, DS):
        sub = rr[(rr.dataset == d) & (rr.method == "bpdl") & (rr.pool == pool_of(d)) & (rr.regime == "random") &
                 (rr.eps == 0.05) & (rr.K_cal == rr[rr.dataset == d].K.max())]
        a = agg(sub[sub.signal.isin(["choice_msp", "choice_ts", "choice_kts", "noul", "noul_platt"])], ["signal", "K"], "ece")
        line_by(ax, a, "signal", ["choice_msp", "choice_ts", "choice_kts", "noul", "noul_platt"])
        ax.set_title(NICE[d])
        ax.set_ylabel("ECE (top label, 15 bins)")
    fig.tight_layout()
    top_legend(fig, axes[0], ncol=3)
    savefig(fig, FIGURES / f"fig05_ece_vs_K{Q}.png")


def fig_oos_conf():
    try:
        b = load_bundle("bpdl", "clinc150", seeds_for("bpdl")[0])
    except FileNotFoundError:
        return
    y = b["y_test"]
    N = b["S_test"].shape[1]
    rows = []
    for K in [2, 4, 8, 16, 32, 64, 150]:
        sets = option_sets("clinc150_test_random", y, N, K, "random")
        Ss = np.take_along_axis(b["S_test"], sets, 1)
        Ts = np.take_along_axis(b["T_test"], sets, 1)
        j = Ss.argmax(1)
        cm = softmax(Ss).max(1)
        qn = sigmoid(Ts[np.arange(len(j)), j])
        for grp, m in [("OOS", y < 0), ("in-scope", y >= 0)]:
            rows.append({"K": K, "grp": grp, "choice": cm[m].mean(), "noul": qn[m].mean()})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, grp in zip(axes, ["OOS", "in-scope"]):
        g = df[df.grp == grp]
        ax.plot(g.K, g.choice, "-o", color=ENTITY_COLOR["choice_msp"], label="Choice conf. (raw)")
        ax.plot(g.K, g.noul, "-o", color=ENTITY_COLOR["noul"], label="Noul prob. (raw)")
        ax.plot(g.K, 1 / g.K, ":", color=INK2, lw=1.2, label="Choice floor 1/K")
        ax.set_xscale("log", base=2)
        ax.set_xticks(g.K)
        ax.set_xticklabels([str(k) for k in g.K])
        ax.set_title(f"CLINC150 {grp} inputs (seed {seeds_for('bpdl')[0]})")
        ax.set_xlabel("Option-set size K")
        ax.set_ylabel("Mean score of selected option")
    axes[0].legend(fontsize=7)
    savefig(fig, FIGURES / f"fig06_oos_confidence_vs_K{Q}.png")


def fig_llm():
    p = RESULTS / f"llm_items_clinc150{Q}.csv"
    if not p.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, d in zip(axes[:2], ["clinc150", "banking77"]):
        pp = RESULTS / f"llm_items_{d}{Q}.csv"
        if not pp.exists():
            continue
        li = pd.read_csv(pp)
        li = li[li.gold >= 0]
        acc = li.assign(c=(li.pred == li.gold)).groupby(["method", "K"]).c.mean().reset_index()
        for m in ["gen", "lik", "noulq"]:
            g = acc[acc.method == m]
            ax.plot(g.K, g.c, "-o", color=ENTITY_COLOR[m], label=NICE[m])
        b_acc = []
        for s in seeds_for("bpdl"):
            b = load_bundle("bpdl", d, s)
            y = b["y_test"]
            N = b["S_test"].shape[1]
            for K in sorted(li.K.unique()):
                items = np.sort(li[(li.K == K) & (li.method == "gen")]["item"].unique())
                sets = option_sets(f"{d}_test_random", y, N, int(K), "random")
                Ss = np.take_along_axis(b["S_test"][items], sets[items], 1)
                pred = sets[items][np.arange(len(items)), Ss.argmax(1)]
                b_acc.append({"K": K, "seed": s, "acc": (pred == y[items]).mean()})
        ba = pd.DataFrame(b_acc).groupby("K").acc.mean().reset_index()
        ax.plot(ba.K, ba.acc, "-o", color=ENTITY_COLOR["bpdl"], label="BPDL (Jev-style), same backbone")
        ax.plot(ba.K, 1 / ba.K, ":", color=INK2, lw=1.2, label="chance 1/K")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ba.K)
        ax.set_xticklabels([str(int(k)) for k in ba.K])
        ax.set_title(f"{NICE[d]}: accuracy (same 135M backbone)")
        ax.set_xlabel("Option-set size K")
        ax.set_ylabel("In-scope accuracy")
    axes[0].legend(fontsize=7)
    pe = RESULTS / f"efficiency_items{Q}.csv"
    if pe.exists():
        ef = pd.read_csv(pe)
        ax = axes[2]
        for m in ["gen", "lik", "noulq", "bpdl_uncached", "bpdl"]:
            g = ef[ef.method == m].groupby("K").latency_s.median().reset_index()
            ax.plot(g.K, g.latency_s * 1000, "-o", color=ENTITY_COLOR[m], label=NICE[m])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ks = sorted(ef.K.unique())
        ax.set_xticks(ks)
        ax.set_xticklabels([str(int(k)) for k in ks])
        ax.set_title("Median latency per decision (CPU, batch 1)")
        ax.set_xlabel("Option-set size K")
        ax.set_ylabel("Latency (ms, log scale)")
        ax.legend(fontsize=7)
    savefig(fig, FIGURES / f"fig07_llm_vs_bpdl{Q}.png")


def fig_ablation(rr):
    seeds = sorted(rr[rr.method == "bpdl_fullset"].seed.unique())
    base = rr[(rr.dataset == "clinc150") & (rr.regime == "random") & (rr.eps == 0.05) & (rr.K_cal == 150) & (rr.seed.isin(seeds))]
    order = ["bpdl", "bpdl_fullset", "bpdl_no_noul", "bpdl_no_choice", "bpdl_no_oos", "bpdl_dot", "bpdl_learned"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    specs = [("acc_in_scope", "choice_ts", "In-scope accuracy, K = 150", 150, "matched"),
             ("acc_in_scope", "choice_ts", "In-scope accuracy, K = 4", 4, "matched"),
             ("risk", None, "Risk at K = 2, OOS-heavy pool\n(τ fitted at K = 150, ε = 0.05)", 2, "oos_heavy")]
    for ax, (met, sig, title, K, pool) in zip(axes, specs):
        sub = base[base.pool == pool]
        vals, errs, labs, cols = [], [], [], []
        for m in order:
            g = sub[(sub.method == m) & (sub.K == K)]
            if sig:
                g = g[g.signal == sig] if m != "bpdl_no_choice" else g[g.signal == "noul_platt"]
            else:
                g = g[g.signal == ("noul_platt" if m not in ("bpdl_no_noul",) else "choice_ts")]
            if g.empty:
                continue
            mu, sd, lo, hi = mean_ci(g[met].values)
            vals.append(mu)
            errs.append(mu - lo)
            labs.append(NICE[m] if m != "bpdl" else "Full BPDL")
            cols.append(ENTITY_COLOR.get(m, PALETTE[0]))
        ax.barh(range(len(vals)), vals, xerr=errs, color=cols, height=0.6, edgecolor="white", lw=2,
                error_kw={"ecolor": INK2, "lw": 1})
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labs if ax is axes[0] else [""] * len(labs))
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=7, color=INK)
    savefig(fig, FIGURES / f"fig08_ablation{Q}.png")


def fig_robust():
    p = RESULTS / f"robustness{Q}.csv"
    if not p.exists():
        return
    rb = pd.read_csv(p)
    rr = pd.read_csv(RESULTS / f"raw_results{Q}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    conds = ["clean", "char5", "char10", "drop25", "train30", "train10"]
    for ax, d in zip(axes, ["clinc150", "banking77"]):
        N = rr[rr.dataset == d].K.max()
        width = 0.25
        for mi, m in enumerate(["bpdl", "feat_lr", "mlp"]):
            vals, errs = [], []
            for c in conds:
                if c == "clean":
                    g = rr[(rr.dataset == d) & (rr.method == m) & (rr.pool == pool_of(d)) & (rr.regime == "random")]
                else:
                    g = rb[(rb.dataset == d) & (rb.method == m) & (rb.perturb == c)]
                g = g[(g.K == N) & (g.signal == "choice_ts") & (g.eps == 0.05) & (g.K_cal == N)]
                mu, sd, lo, hi = mean_ci(g.acc_in_scope.values) if len(g) else (np.nan,) * 4
                vals.append(mu)
                errs.append(0 if np.isnan(lo) else mu - lo)
            ax.bar(np.arange(len(conds)) + (mi - 1) * width, vals, width, yerr=errs, color=ENTITY_COLOR[m],
                   label=NICE[m], edgecolor="white", lw=1, error_kw={"ecolor": INK2, "lw": 1})
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(["clean", "char noise 5%", "char noise 10%", "word drop 25%", "30% train", "10% train"],
                           fontsize=9, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(f"{NICE[d]}: accuracy at full K under stress")
        ax.set_ylabel("In-scope accuracy")
    for ax in axes:
        ax.set_ylim(0, 1.15)
    axes[0].legend(fontsize=9, loc="upper center", ncol=3)
    savefig(fig, FIGURES / f"fig09_robustness{Q}.png")


def fig_general():
    p = RESULTS / f"generalization{Q}.csv"
    if not p.exists():
        return
    ge = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for setting, ls in [("holdout_unseen_only", "-"), ("holdout_mixed", "--")]:
        for m in ["bpdl", "prototype"]:
            g = ge[(ge.setting == setting) & (ge.method == m)]
            a = agg(g, ["K"], "acc_in_scope").sort_values("K")
            if a.empty:
                continue
            ax.plot(a.K, a["mean"], ls, marker="o", color=ENTITY_COLOR[m],
                    label=f"{NICE[m]} — {'unseen-only options' if 'only' in setting else 'all 150 options'}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 30, 64, 150])
    ax.set_xticklabels(["2", "4", "8", "16", "30", "64", "150"])
    ax.set_title("CLINC150: 30 intents never seen in training")
    ax.set_xlabel("Option-set size K")
    ax.set_ylabel("Accuracy on held-out intents")
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[1]
    cr = ge[ge.setting.isin(["cross_all"])]
    if not cr.empty:
        cr = cr[cr.K == 2]
        pairs = cr[cr.method == "bpdl"][["source", "target"]].drop_duplicates().values.tolist()
        x = np.arange(len(pairs))
        for mi, m in enumerate(["bpdl", "prototype"]):
            vals, errs = [], []
            for s, t in pairs:
                g = cr[(cr.method == m) & (cr.source == s) & (cr.target == t)]
                mu, sd, lo, hi = mean_ci(g.acc_in_scope.values)
                vals.append(mu)
                errs.append(0 if np.isnan(lo) else mu - lo)
            ax.bar(x + (mi - 0.5) * 0.38, vals, 0.38, yerr=errs, color=ENTITY_COLOR[m], label=NICE[m],
                   edgecolor="white", lw=1, error_kw={"ecolor": INK2, "lw": 1})
        ax.set_xticks(x)
        ax.set_xticklabels([f"{NICE[s]}\n→ {NICE[t]}" for s, t in pairs], fontsize=6.5)
        ax.axhline(0.5, color=INK2, lw=1, ls=":", label="chance (1/K)")
        ax.set_ylim(0, 1)
        ax.set_title("Zero-shot transfer to another dataset (K = 2)")
        ax.set_ylabel("Accuracy at K = 2")
        ax.legend(fontsize=7, loc="upper right")
    savefig(fig, FIGURES / f"fig10_generalization{Q}.png")


def fig_reliability():
    try:
        b = load_bundle("bpdl", "clinc150", seeds_for("bpdl")[0])
    except FileNotFoundError:
        return
    cal = load_json(RESULTS / f"calibrators{Q}.json").get(f"bpdl|clinc150|{seeds_for('bpdl')[0]}")
    y = b["y_test"]
    N = b["S_test"].shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, K in zip(axes, [2, N]):
        sets = option_sets("clinc150_test_random", y, N, K, "random")
        Ss = np.take_along_axis(b["S_test"], sets, 1)
        Ts = np.take_along_axis(b["T_test"], sets, 1)
        j = Ss.argmax(1)
        pred = sets[np.arange(len(j)), j]
        corr = (pred == y) & (y >= 0)
        sigs = {"choice_ts": softmax(Ss, cal["T"]).max(1),
                "noul_platt": sigmoid(cal["platt"][0] * Ts[np.arange(len(j)), j] + cal["platt"][1])}
        bins = np.linspace(0, 1, 11)
        for name, c in sigs.items():
            idx = np.clip(np.digitize(c, bins[1:-1]), 0, 9)
            xs, ys = [], []
            for k in range(10):
                m = idx == k
                if m.sum() >= 10:
                    xs.append(c[m].mean())
                    ys.append(corr[m].mean())
            ax.plot(xs, ys, "-o", color=ENTITY_COLOR[name], label=NICE[name])
        ax.plot([0, 1], [0, 1], ":", color=INK2, lw=1)
        ax.set_title(f"CLINC150 (all test items incl. OOS), K={K}")
        ax.set_xlabel("Acceptance score")
        ax.set_ylabel("Fraction correct")
    axes[0].legend(fontsize=7)
    savefig(fig, FIGURES / f"fig11_reliability{Q}.png")


def fig_data():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    axes = axes.flatten()
    for ax, d in zip(axes, DS):
        ds, _, _ = get_data(d)
        y = ds["splits"]["train"]["y"]
        cnt = np.bincount(y[y >= 0], minlength=len(ds["labels"]))
        ax.bar(range(len(cnt)), np.sort(cnt)[::-1], color=PALETTE[0], width=1.0)
        ax.set_title(f"{NICE[d]}: {len(cnt)} labels, {len(y)} training items")
        ax.set_xlabel("label (sorted)")
        ax.set_ylabel("training items")
    savefig(fig, FIGURES / f"fig12_dataset_distribution{Q}.png")


def fig_training():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    axes = axes.flatten()
    for ax, d in zip(axes, DS):
        for i, s in enumerate(seeds_for("bpdl")):
            p = common.bundle_path("bpdl", d, s).with_suffix(".json")
            if not p.exists():
                continue
            h = load_json(p)["hist"]
            ax.plot([x["epoch"] for x in h], [x["val_acc_fullset"] for x in h], color=PALETTE[i], lw=1.4,
                    label=f"seed {s}")
        ax.set_title(f"{NICE[d]}: BPDL validation accuracy")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val. accuracy (full K)")
    axes[0].legend(fontsize=7)
    savefig(fig, FIGURES / f"fig13_training_curves{Q}.png")


def fig_confusion():
    p = Path(str(FIGURES).replace("figures", "tables")) / f"error_confusions_clinc150{Q}.csv"
    try:
        b = load_bundle("bpdl", "clinc150", seeds_for("bpdl")[0])
    except FileNotFoundError:
        return
    ds, _, _ = get_data("clinc150")
    y = b["y_test"]
    pred = b["S_test"].argmax(1)
    m = y >= 0
    err = m & (pred != y)
    labs = pd.Series(np.r_[y[err], pred[err]]).value_counts().index[:14].tolist()
    M = np.zeros((len(labs), len(labs)))
    for i, g in enumerate(labs):
        for j, h in enumerate(labs):
            M[i, j] = ((y == g) & (pred == h)).sum()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(M, cmap="Blues")
    names = [ds["labels"][k].replace("_", " ") for k in labs]
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(names, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(names, fontsize=7)
    ax.grid(False)
    for i in range(len(labs)):
        for j in range(len(labs)):
            if M[i, j] > 0:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > M.max() / 2 else INK)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title("CLINC150: most-confused intents (BPDL, full K)")
    savefig(fig, FIGURES / f"fig14_confusion_top{Q}.png")


def fig_risk_coverage():
    try:
        b = load_bundle("bpdl", "clinc150", seeds_for("bpdl")[0])
    except FileNotFoundError:
        return
    cal = load_json(RESULTS / f"calibrators{Q}.json").get(f"bpdl|clinc150|{seeds_for('bpdl')[0]}")
    y = b["y_test"]
    N = b["S_test"].shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, K in zip(axes, [2, N]):
        sets = option_sets("clinc150_test_random", y, N, K, "random")
        Ss = np.take_along_axis(b["S_test"], sets, 1)
        Ts = np.take_along_axis(b["T_test"], sets, 1)
        j = Ss.argmax(1)
        corr = (sets[np.arange(len(j)), j] == y) & (y >= 0)
        for name, c in {"choice_ts": softmax(Ss, cal["T"]).max(1), "noul_platt": Ts[np.arange(len(j)), j]}.items():
            o = np.argsort(-c)
            risk = np.cumsum(~corr[o]) / np.arange(1, len(o) + 1)
            ax.plot(np.arange(1, len(o) + 1) / len(o), risk, color=ENTITY_COLOR[name], label=NICE[name], lw=1.6)
        ax.set_title(f"CLINC150 (incl. all OOS), K={K}")
        ax.set_xlabel("coverage")
        ax.set_ylabel("selective risk")
    axes[0].legend(fontsize=7)
    savefig(fig, FIGURES / f"fig15_risk_coverage{Q}.png")


def fig_backbone():
    p = RESULTS / f"backbone_replication{Q}.csv"
    if not p.exists():
        return
    br = pd.read_csv(p)
    sub = br[(br.method == "bpdl") & (br.eps == 0.05) & (br.K_cal == 150) & (br.regime == "random")]
    a = agg(sub, ["signal", "K"], "risk")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    line_by(ax, a, "signal", SIGS)
    ax.axhline(0.05, color=INK, lw=1, ls="--")
    ax.set_ylabel("Realised selective risk")
    ax.set_title("Replication with static word vectors (CLINC150, τ fitted at K=150)")
    ax.legend(fontsize=7)
    savefig(fig, FIGURES / f"fig16_backbone_replication{Q}.png")


RULES = ["choice_ts_single", "setinv_single", "perK_noguard", "guard_singleK", "gate_perK", "gate_interp_heldoutK"]
RULE_NICE = {"choice_ts_single": "Choice+TS, one τ (K=N)", "setinv_single": "Noul/max-logit, one τ (K=N)",
             "perK_noguard": "Choice+TS, τ(K) per K", "guard_singleK": "Noul guard + one τ (K=N)",
             "gate_perK": "Noul guard + τ(K) per K", "gate_interp_heldoutK": "Noul guard + interpolated τ(K), held-out K"}
RULE_COL = dict(zip(RULES, [PALETTE[3], PALETTE[2], PALETTE[4], PALETTE[5], PALETTE[0], PALETTE[6]]))


def fig_gate():
    p = RESULTS / f"gate_results{Q}.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    panels = [("clinc150", "matched", "random"), ("clinc150", "oos_heavy", "random"), ("banking77", "all", "random"),
              ("hwu64", "all", "hard")]
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 7))
    for j, (d, pool, reg) in enumerate(panels):
        sub = g[(g.dataset == d) & (g.pool == pool) & (g.regime == reg) & (g.eps == 0.05) & (g.method == "bpdl")]
        for i, met in enumerate(["risk", "coverage"]):
            ax = axes[i, j]
            for r in RULES:
                a = agg(sub[sub.rule == r], ["K"], met).sort_values("K")
                if a.empty:
                    continue
                ls = ":" if r == "gate_interp_heldoutK" else "-"
                ax.plot(a.K, a["mean"], ls, marker="o", ms=4, color=RULE_COL[r], label=RULE_NICE[r])
            if met == "risk":
                ax.axhline(0.05, color=INK, lw=1, ls="--")
            ax.set_xscale("log", base=2)
            ks = sorted(sub.K.unique())
            ax.set_xticks(ks)
            ax.set_xticklabels([str(int(k)) for k in ks])
            ax.set_xlabel("Option-set size K")
            ax.set_ylabel("Realised selective risk" if met == "risk" else "Coverage")
            ttl = f"{NICE[d]}\n{'OOS-heavy' if pool == 'oos_heavy' else ('prior-matched' if pool == 'matched' else 'in-scope')}, {reg} distractors"
            ax.set_title(ttl, fontsize=10)
    fig.tight_layout()
    top_legend(fig, axes[0, 0], ncol=3)
    savefig(fig, FIGURES / f"fig17_gate_exploratory{Q}.png")


def main(quick=False):
    global Q
    Q = "_quick" if quick else ""
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    rr = pd.read_csv(RESULTS / f"raw_results{Q}.csv")
    for f in [fig_concept, lambda: fig_accuracy(rr), lambda: fig_transfer(rr, 0.05), lambda: fig_transfer(rr, 0.10),
              lambda: fig_ece(rr), fig_oos_conf, fig_llm, lambda: fig_ablation(rr), fig_robust, fig_general,
              fig_reliability, fig_data, fig_training, fig_confusion, fig_risk_coverage, fig_backbone, fig_gate]:
        try:
            f()
        except Exception as e:  # keep going; report which figure failed
            print("figure failed:", getattr(f, "__name__", "lambda"), repr(e))


if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    main("--quick" in sys.argv)
