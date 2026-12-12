"""Figures for Hope at Home, drawn from the tables analysis.py writes.
Usage: python3 figures.py <output folder> <figure folder>"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(OUT, f))
BLUE, INK, MUTED, GRID = "#2a78d6", "#1a1a19", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

NAMES = [("any_viol", "Any violent discipline"), ("psych", "Psychological aggression"),
         ("physical", "Physical punishment"), ("severe", "Severe physical punishment")]

# Figure 1: adjusted predicted probability (M2) by expectation, one panel per outcome
a = rd("AME_M2.csv")
fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.2), sharex=True, sharey=True)
for ax, (y, lab) in zip(axs.flat, NAMES):
    r2, r3 = (a[(a.outcome == y) & (a.term == t)].iloc[0] for t in ("LS4_2", "LS4_3"))
    p = 100 * np.array([r2.pred_ref, r2.pred_level, r3.pred_level])
    se = 100 * np.array([r2.pred_ref_se, r2.pred_level_se, r3.pred_level_se])
    ax.errorbar(range(3), p, yerr=1.96 * se, fmt="o", color=BLUE, ms=7, lw=2, capsize=0, zorder=3)
    for i in range(3):
        ax.annotate(f"{p[i]:.1f}", (i, p[i] + 1.96 * se[i]), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=.3))
    ax.set_title(lab, fontsize=9, loc="left"); ax.set_xticks(range(3), ["Better", "Same", "Worse"])
    ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 108); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)
fig.supylabel("Adjusted probability, %", fontsize=9)
fig.supxlabel("Mother's expectation for her life one year from now", fontsize=9)
fig.tight_layout(w_pad=1.5); save(fig, "figure1_predicted_probability")

def forest(ax, rows, xlim, ticks):
    """rows: (label, OR, lo, hi)"""
    n = len(rows); yy = np.arange(n)[::-1]
    ax.axvline(1, color=MUTED, lw=1, zorder=1)
    for y0, (lab, o, lo, hi) in zip(yy, rows):
        ax.plot([lo, hi], [y0, y0], color=BLUE, lw=2, zorder=2, solid_capstyle="round")
        ax.plot(o, y0, "o", color=BLUE, ms=7, zorder=3)
        ax.annotate(f"{o:.2f} ({lo:.2f}–{hi:.2f})", (1.02, y0), xycoords=("axes fraction", "data"), va="center", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlim(*xlim); ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_yticks(yy, [r[0] for r in rows]); ax.set_ylim(-.6, n - .4)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)

# Figure 2: the two time frames across outcomes (M2)
t = rd("odds_ratios.csv"); t = t[t.model == "M2"]
get = lambda y, term: tuple(t[(t.outcome == y) & (t.term == term)].iloc[0][["OR", "lo", "hi"]])
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), sharey=True)
for ax, term, ttl in ((axs[0], "LS3_3", "Life worsened (vs. improved)"),
                      (axs[1], "LS4_3", "Expects worse (vs. better)")):
    forest(ax, [(lab, *get(y, term)) for y, lab in NAMES], (.5, 3.6), [.5, 1, 2, 3])
    ax.set_title(ttl, fontsize=9, loc="left"); ax.set_xlabel("Adjusted odds ratio")
fig.tight_layout(w_pad=1.5); save(fig, "figure2_two_time_frames")

# Figure 3: sensitivity analyses, severe physical punishment
r, ml = rd("robustness_LS4.csv"), rd("multilevel_M2.csv")
DIV = {10: "Barishal", 20: "Chattogram", 30: "Dhaka", 40: "Khulna", 45: "Mymensingh", 50: "Rajshahi", 55: "Rangpur", 60: "Sylhet"}
def rob(model, lv):
    x = r[(r.outcome == "severe") & (r.model == model) & r.term.str.endswith(f"_{lv}")].iloc[0]
    return x.OR, x.lo, x.hi
fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.8), sharey=True)
for ax, lv, ttl in ((axs[0], 2, "Expects no change (vs. better)"), (axs[1], 3, "Expects worse (vs. better)")):
    m = ml[(ml.outcome == "severe") & (ml.term == f"LS4_{lv}")].iloc[0]
    rows = [("Main model (M2)", *get("severe", f"LS4_{lv}")),
            ("All caretakers", *rob("R2 all caretakers, 5-14", lv)),
            ("No response kept as category", *rob("R3 LS4 no-response as category", lv)),
            ("Adjusted for child disability", *rob("R7 + child functional difficulty", lv)),
            ("Multilevel model (unweighted)", m.OR, m.lo, m.hi)]
    rows += [(f"Without {DIV[c]}", *rob(f"R6 drop division {c}", lv)) for c in DIV]
    forest(ax, rows, (.9, 4.2), [1, 2, 3, 4])
    ax.set_title(ttl, fontsize=9, loc="left"); ax.set_xlabel("Adjusted odds ratio")
fig.tight_layout(w_pad=1.5); save(fig, "figure3_sensitivity")
