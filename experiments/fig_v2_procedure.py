"""Figure 7 (revision): deployment procedure for confidence-based escalation with runtime option sets."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / "figures" / "fig_v2_procedure.png"
fig, ax = plt.subplots(figsize=(11, 5.0), dpi=300)
ax.set_xlim(0, 110); ax.set_ylim(0, 62); ax.axis("off")

COL = {"off": "#E8EEF7", "on": "#EAF4EA", "hum": "#FBEFE3", "edge": "#333333"}


def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=COL["edge"], lw=0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=9.2, weight="bold")
    ax.text(x + 1.4, y + h - 6.0, "\n".join(lines), ha="left", va="top", fontsize=7.9, linespacing=1.35)


def arrow(x1, y1, x2, y2, text=None, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.0, color="#333333",
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, text, ha="center", va="bottom", fontsize=7.3, style="italic")


for x, lab in [(1, "1  Offline: fit"), (38, "2  Online: decide"), (75, "3  Human review and monitoring")]:
    ax.text(x, 57, lab, fontsize=10.5, weight="bold", va="top")

box(1, 36, 33, 17, "Calibration data", [
    "• production-like requests, including",
    "  out-of-scope traffic at its real rate",
    "• kept apart from model selection",
    "• replay each request at the option-set",
    "  sizes K used in production"], COL["off"])
box(1, 12, 33, 20, "Per-K threshold table", [
    "• fit one threshold per K band",
    "  (never transfer from another K)",
    "• guarantee needed → K-matched LTT",
    "• costs known → K-matched cost rule",
    "  with ρ = error cost / review cost",
    "• record expected escalations per K"], COL["off"])
box(38, 36, 33, 17, "Request + runtime option set", [
    "• K options offered at run time",
    "• score each option: Choice (relative)",
    "  and Noul (per-option fit)",
    "• look up the threshold for this K"], COL["on"])
box(38, 12, 33, 20, "Accept or escalate", [
    "• accept if confidence ≥ τ(K)",
    "• optional guard: escalate if no",
    "  option's Noul score passes",
    "• flag the reason: 'low confidence'",
    "  or 'no option fits'"], COL["on"])
box(75, 36, 34, 17, "Reviewer queue", [
    "• present out-of-scope candidates",
    "  without a pre-selected suggestion",
    "• budget reviewer time from the",
    "  expected escalations per K",
    "• tell reviewers when K or τ changes"], COL["hum"])
box(75, 12, 34, 20, "Monitor per K band", [
    "• realised risk of accepted decisions",
    "  (audit sample of accepted cases)",
    "• escalation volume and the share",
    "  of needless escalations",
    "• out-of-scope rate",
    "→ refit when any indicator drifts"], COL["hum"])

arrow(17.5, 35.6, 17.5, 32.6)
arrow(34.4, 22, 37.6, 42, "τ(K)", rad=0.0)
arrow(54.5, 35.6, 54.5, 32.6)
arrow(71.4, 25, 74.6, 42, "escalated", rad=0.0)
arrow(71.4, 17, 74.6, 17, "accepted")
arrow(92, 35.6, 92, 32.6)
ax.add_patch(FancyArrowPatch((92, 11.4), (17.5, 11.4), arrowstyle="-|>", mutation_scale=11, lw=1.0, color="#555555",
                             linestyle=(0, (4, 3)), connectionstyle="arc3,rad=-0.12"))
ax.text(55, 4.6, "drift detected: refresh calibration data and refit", ha="center", fontsize=7.6, style="italic", color="#444444")
ax.set_ylim(2.5, 58)
plt.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
