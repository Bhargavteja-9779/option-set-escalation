"""Matplotlib style + helpers. Static journal figures (no interaction layer).

Categorical colours: validated reference palette (fixed slot order, never cycled);
thin 2px lines, >=8px markers, recessive grid, legend always present for >= 2 series.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

# fixed entity -> colour mapping (colour follows the entity everywhere)
ENTITY_COLOR = {
    "choice_msp": PALETTE[1], "choice_ts": PALETTE[3], "choice_kts": PALETTE[4], "maxlogit": PALETTE[6],
    "noul": PALETTE[2], "noul_platt": PALETTE[0], "energy": PALETTE[7],
    "bpdl": PALETTE[0], "feat_lr": PALETTE[1], "mlp": PALETTE[2], "tfidf_lr": PALETTE[3], "knn": PALETTE[4],
    "feat_ovr": PALETTE[5], "prototype": PALETTE[6], "gen": PALETTE[7], "lik": PALETTE[4], "noulq": PALETTE[5],
    "bpdl_uncached": PALETTE[2], "bpdl_fullset": PALETTE[1], "bpdl_no_noul": PALETTE[3], "bpdl_no_choice": PALETTE[4], "bpdl_no_oos": PALETTE[5],
    "bpdl_dot": PALETTE[6], "bpdl_learned": PALETTE[7],
}
NICE = {
    "choice_msp": "Choice conf. (raw)", "choice_ts": "Choice conf. + TS", "choice_kts": "Choice conf. + K-aware TS",
    "maxlogit": "Max logit", "energy": "Energy", "noul": "Noul prob. (raw)", "noul_platt": "Noul prob. + Platt",
    "bpdl": "BPDL (Jev-style)", "feat_lr": "LR head", "mlp": "MLP head", "tfidf_lr": "TF-IDF LR", "knn": "kNN",
    "feat_ovr": "One-vs-rest (DOC-style)", "prototype": "Prototype (zero-shot)", "gen": "LLM generation",
    "lik": "LLM option likelihood", "noulq": "LLM prompted Noul",
    "bpdl_uncached": "BPDL, options encoded per request", "bpdl_fullset": "− episodic K (full-set training)", "bpdl_no_noul": "− Noul head", "bpdl_no_choice": "− Choice head",
    "bpdl_no_oos": "− OOS negatives", "bpdl_dot": "− interaction MLP (dot)", "bpdl_learned": "− option text (learned labels)",
    "clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "metatool": "MetaTool (tool selection)",
}


def style():
    plt.rcParams.update({
        "font.size": 10.5, "axes.titlesize": 10.5, "axes.labelsize": 10.5, "legend.fontsize": 9.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0, "lines.markersize": 5, "savefig.dpi": 300,
        "figure.dpi": 110, "legend.frameon": False, "font.family": "DejaVu Sans",
    })


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
