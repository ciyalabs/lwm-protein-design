"""Generate every figure in paper/mlbio2027/figures/ from committed result files.

Run:  .venv/bin/python scripts/paper_figures.py

Design constraints applied deliberately:
  * No figure uses two y-scales. The intervention figure reports precision and the anchor's
    own accuracy in SEPARATE PANELS, because they are different quantities on different
    scales and overlaying them on twin axes invites the reader to compare slopes that are
    not comparable.
  * Two series colours only, checked for colour-vision deficiency separation
    (OKLab dE 21.9 protan / 30.9 tritan, normal-vision 31.2) before use:
    vermillion = the gradient reaches the encoder / the prediction failed,
    blue       = the gradient is cut / the prediction held.
    Every use is also carried by a text label or a glyph, so nothing is colour-alone.
  * Grey is reserved for reference lines and text, never for a series.
  * Nothing is drawn that the backing file does not contain.
"""
from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "mlbio2027" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

HARM = "#D55E00"   # the gradient reaches the encoder; the prediction failed
CUT = "#0072B2"    # the gradient is cut; the prediction held
INK = "#1A1A1A"
MUTE = "#595959"
GRID = "#D9D9D9"
BAND = "#F0F0F0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": MUTE,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTE,
    "ytick.color": MUTE,
    "axes.linewidth": 0.7,
    "axes.grid": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def tidy(ax, which=("top", "right")):
    for s in which:
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- figure 1
def fig_intervention() -> None:
    """E5. Paired delta in precision@100, and the inverse head's own held-out accuracy."""
    rows: list[dict] = []
    for f in sorted(glob.glob(str(ROOT / "results" / "wm_detach_s[0-9].json"))):
        rows += json.load(open(f))
    by = {(r["arm"], r["d"], r["seed"]): r for r in rows}
    cells = sorted({(r["d"], r["seed"]) for r in rows})
    arms = ["inv", "inv-detach", "inv-pp", "inv-pp-detach"]
    cut = {"inv": False, "inv-pp": False, "inv-detach": True, "inv-pp-detach": True}
    # Two blocks, pooled head then residue-level head, with a gap between them so the
    # attached/detached pair in each block reads as one comparison.
    ypos = {"inv": 0.0, "inv-detach": 1.0, "inv-pp": 2.35, "inv-pp-detach": 3.35}

    deltas = {a: [by[(a, d, s)]["precision_at_k"] - by[("direct", d, s)]["precision_at_k"]
                  for d, s in cells] for a in arms}
    res = {a: [by[(a, d, s)]["inv_acc_res"] for d, s in cells] for a in arms}
    chance_res = rows[0]["inv_chance_res"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True,
                                   gridspec_kw={"wspace": 0.08})

    def strip(ax, values, y, col):
        """One row of per-cell points with a mean marker.

        Coincident cells are drawn once and carry a count, rather than being stacked
        vertically: the vertical direction holds no quantity in this panel.
        """
        tally = Counter(round(v, 6) for v in values)
        for v, n in sorted(tally.items()):
            ax.scatter([v], [y], s=17, facecolor="white", edgecolor=col,
                       linewidth=0.9, zorder=3)
            # A row whose cells are all equal is described by its annotation, so the
            # count would only repeat it.
            if n > 1 and len(tally) > 1:
                ax.annotate(f"{n}", (v, y), textcoords="offset points", xytext=(4.0, 3.0),
                            ha="left", va="bottom", fontsize=6.5, color=col, zorder=4)
        m = sum(values) / len(values)
        ax.plot([m, m], [y - 0.30, y + 0.30], color=col, lw=2.0,
                solid_capstyle="round", zorder=2)
        return m

    # ---- panel (a): change in precision@100 against the reward-only reference
    axA.axvline(0.0, color=MUTE, lw=0.8, zorder=1)
    for a in arms:
        col = CUT if cut[a] else HARM
        m = strip(axA, deltas[a], ypos[a], col)
        if not cut[a]:
            axA.annotate(f"mean {m:+.3f}", (m, ypos[a] - 0.42), ha="center",
                         va="bottom", fontsize=7.6, color=INK)
    axA.annotate("every cell identical\nto the reference", (0.0, ypos["inv-detach"]),
                 textcoords="offset points", xytext=(7, 0), va="center", ha="left",
                 fontsize=7.2, color=MUTE, linespacing=1.25)
    axA.set_xlim(-0.105, 0.062)
    axA.set_xticks([-0.10, -0.05, 0.0, 0.05])
    axA.set_xlabel("Change in precision@100")
    axA.set_title("(a)  against the reward-only reference", loc="left", fontsize=8.6,
                  color=INK, pad=5)
    axA.xaxis.grid(True, color=GRID, lw=0.6)

    # ---- panel (b): the inverse head's own held-out task
    axB.axvline(chance_res, color=MUTE, lw=0.8, zorder=1)
    for a in arms:
        strip(axB, res[a], ypos[a], CUT if cut[a] else HARM)
    axB.annotate("chance", (chance_res, -0.62), textcoords="offset points", xytext=(3, 0),
                 fontsize=7.2, color=MUTE, va="center")
    axB.set_xlim(0, 1.0)
    axB.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axB.set_xlabel("Held-out residue accuracy")
    axB.set_title("(b)  of the inverse head itself", loc="left", fontsize=8.6,
                  color=INK, pad=5)
    axB.xaxis.grid(True, color=GRID, lw=0.6)

    for ax in (axA, axB):
        ax.set_ylim(3.9, -0.78)
        ax.set_axisbelow(True)
        tidy(ax, ("top", "right", "left"))
        ax.tick_params(axis="y", length=0)
    axA.set_yticks([ypos[a] for a in arms])
    axA.set_yticklabels(arms, family="monospace", fontsize=7.8)

    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                      markeredgecolor=c, markeredgewidth=1.0, markersize=4.5, label=t)
               for c, t in ((HARM, "gradient reaches the encoder"),
                            (CUT, "gradient detached"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.54, -0.17), handletextpad=0.5, columnspacing=2.4)
    fig.savefig(OUT / "fig_intervention.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"fig_intervention.pdf  cells={len(cells)}  "
          f"deltas={{{', '.join(f'{a}:{sum(deltas[a])/len(deltas[a]):+.4f}' for a in arms)}}}")


# ---------------------------------------------------------------- figure 2
def fig_composition() -> None:
    """Mutation-order census over the 68 usable ProteinGym substitution assays."""
    comp = json.load(open(ROOT / "results" / "assay_composition.json"))
    usable = {k: v for k, v in comp.items() if v["n"] >= 5000}
    counts = Counter(v["order_max"] for v in usable.values())
    assert sum(counts.values()) == 68, sum(counts.values())

    fig, ax = plt.subplots(figsize=(6.6, 2.35))
    lo, hi = 5, 9
    ax.axvspan(lo - 0.5, hi + 0.5, color=BAND, zorder=0, linewidth=0)
    ax.annotate("no assay in this range", ((lo + hi) / 2, 28), ha="center", va="center",
                rotation=90, fontsize=7.2, color=MUTE, zorder=2)

    orders = sorted(counts)
    ax.bar(orders, [counts[o] for o in orders], width=1.1, color=CUT, zorder=3)
    # Every bar is labelled because seven of the nine are one or two assays tall and
    # cannot be read off the axis at this scale.
    for o in orders:
        ax.annotate(str(counts[o]), (o, counts[o]), textcoords="offset points",
                    xytext=(0, 3.5), ha="center", fontsize=7.4, color=INK)

    ax.set_xlabel("Maximum mutation order present in the assay")
    ax.set_ylabel("Assays")
    ax.set_xlim(-0.5, 45)
    ax.set_ylim(0, 56)
    ax.set_xticks(orders)
    ax.set_xticklabels([str(o) for o in orders], fontsize=8)
    ax.set_yticks([0, 20, 40])
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_composition.pdf")
    plt.close(fig)
    print(f"fig_composition.pdf   orders={dict(sorted(counts.items()))}")


# ---------------------------------------------------------------- figure 4
ADVANTAGE_TABLE = ROOT / "results" / "crossover_real.md"


def _advantage_by_budget() -> list[tuple[int, int, float]]:
    """Read the budget / cells / median-ratio table out of its committed result file.

    The figure must not carry numbers that the result file does not state, so the row
    values are parsed rather than transcribed.
    """
    header = "| budget | cells | median ratio |"
    rows: list[tuple[int, int, float]] = []
    seen_header = False
    for line in ADVANTAGE_TABLE.read_text().splitlines():
        if line.startswith(header):
            seen_header = True
            continue
        if not seen_header:
            continue
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells[0].replace(",", "").isdigit():
            continue
        rows.append((int(cells[0].replace(",", "")),
                     int(cells[1]),
                     float(cells[2].rstrip("×x*").strip("*"))))
    assert len(rows) == 4, rows
    return rows


def fig_accounting() -> None:
    """Median advantage over budget-matched screening, against the read budget."""
    table = _advantage_by_budget()
    budgets = [b for b, _, _ in table]
    ncells = [n for _, n, _ in table]
    ratios = [r for _, _, r in table]

    fig, ax = plt.subplots(figsize=(3.6, 2.7))

    # A threshold, not a gridline: at parity the model buys nothing over screening.
    ax.axhline(1.0, color=MUTE, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
    ax.annotate("parity", (budgets[-1], 1.0), textcoords="offset points",
                xytext=(0, 7), ha="right", fontsize=7.4, color=MUTE)
    ax.plot(budgets, ratios, color=CUT, lw=2.0, marker="o", markersize=6.5,
            markerfacecolor="white", markeredgewidth=1.6, zorder=3, clip_on=False)
    for b, n, r in table:
        ax.annotate(f"{r}$\\times$", (b, r), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7.8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b:,}\n$n={n}$" for b, n in zip(budgets, ncells)], fontsize=7.6)
    ax.minorticks_off()
    ax.set_xlim(72, 8200)
    ax.set_ylim(0, 6.2)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Budget (distinct oracle reads)")
    ax.set_ylabel("Median advantage over\nbudget-matched screening")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_accounting.pdf")
    plt.close(fig)
    print(f"fig_accounting.pdf    {list(zip(budgets, ncells, ratios))}")


if __name__ == "__main__":
    fig_intervention()
    fig_composition()
    fig_accounting()
    print(f"\n-> {OUT}")
