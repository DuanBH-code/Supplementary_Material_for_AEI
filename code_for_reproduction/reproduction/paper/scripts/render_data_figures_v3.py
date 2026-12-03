"""Render the revised data figures of the EAAI manuscript (Figs. 4, 5, 7-11).

Reads only derived, source-linked tables; never retrains or recomputes results.
Version02 copy: all inputs are local copies listed in Version02/DEPENDENCIES.md:
  data/paper_data/*.json            (Figs. 4, 5, 7, 8, 9; from Version01/data/)
  data/agent_logs/baseline_heuristic.json (Fig. 4; from <repo>/agent_logs/)
  data/ablation_analysis/*.csv      (Fig. 10; from Version01/algorithm_ablation_20260920/analysis/)
  data/generalization/statistics.json (Fig. 11; from results_of_other_runs/generalization_paper_section_v1/data/)
Outputs: Version02/figures/ (same file names as the Version01 originals).

Style: Arial, 7 pt body / 6.5 pt ticks / 8 pt bold panel labels at final size;
Okabe-Ito colours with redundant markers; full-page width 160 mm, half-page 80 mm;
1000 dpi PNG at the exact physical size (no tight bounding box).

Run: python3 paper/Version02/scripts/render_data_figures_v3.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/quake_paper_mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Version02 paths (2026-10-19 migration): inputs are local copies under
# Version02/data/, outputs go to Version02/figures/. Nothing is written to Version01.
ROOT = Path(__file__).resolve().parents[1]          # paper/Version02
DATA = ROOT / "data" / "paper_data"                 # copy of Version01/data/*.json
FIG = Path(os.environ.get("V2_FIG_OUT", ROOT / "figures"))   # override for regression checks
ABL = ROOT / "data" / "ablation_analysis"           # copy of Version01/algorithm_ablation_20260920/analysis/
GEN = ROOT / "data" / "generalization"              # copy of results_of_other_runs/generalization_paper_section_v1/data/
LOGS = ROOT / "data" / "agent_logs"                 # copy of <repo>/agent_logs/

MM = 1 / 25.4
FULL, HALF = 160 * MM, 80 * MM
DPI = 1000

BLUE, SKY, ORANGE, VERMILION = "#0072B2", "#56B4E9", "#E69F00", "#D55E00"
GREEN, PURPLE, YELLOW = "#009E73", "#CC79A7", "#F0E442"
GRAY, LIGHT, INK = "#8C8C8C", "#D9D9D9", "#222222"
C_ROOT, C_HEUR, C_PARENT, C_SEL = GRAY, ORANGE, SKY, BLUE

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "axes.labelpad": 3,
    "axes.titlepad": 4,
    "lines.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    "mathtext.default": "regular",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel_label(ax, s, x=-0.02, y=1.0, dx_pt=-22, dy_pt=4):
    ax.annotate(s, xy=(x, y), xycoords="axes fraction", xytext=(dx_pt, dy_pt),
                textcoords="offset points", fontsize=8, fontweight="bold", ha="left", va="bottom")


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def episode_arrays():
    rows = read(DATA / "paired_episode_results.json")
    arrays, heur = {}, np.zeros((5, 20))
    for r in rows:
        arrays.setdefault(r["trial_id"], np.zeros((5, 20)))[r["training_seed"], r["episode_index"]] = r["rescue_ratio"]
        heur[r["training_seed"], r["episode_index"]] = r["heuristic_rescue_ratio"]
    return arrays, heur


# ---------------------------------------------------------------------------
# Fig. 4  Recorded optimization trajectory
# ---------------------------------------------------------------------------

def fig_trajectory():
    trials = {r["trial_id"]: r for r in read(DATA / "all_trials.json")}
    lineage = [r["trial_id"] for r in read(DATA / "winning_lineage.json")]
    failed = read(DATA / "failed_rounds.json")
    heur = read(LOGS / "baseline_heuristic.json")["mean_rescue_ratio"] * 100

    fig, ax = plt.subplots(figsize=(FULL, 72 * MM))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.14, top=0.97)

    for r in trials.values():
        p = r["parent_trial_id"]
        if p:
            ax.plot([trials[p]["round"], r["round"]], [trials[p]["mean_rescue_ratio"] * 100, r["mean_rescue_ratio"] * 100],
                    color="#C9C9C9", lw=0.5, zorder=1, solid_capstyle="round")
    others = [r for t, r in trials.items() if t not in lineage]
    ax.scatter([r["round"] for r in others], [r["mean_rescue_ratio"] * 100 for r in others], s=11, color="#A6A6A6",
               edgecolor="white", linewidth=0.3, zorder=2)
    lin = [trials[t] for t in lineage]
    ax.plot([r["round"] for r in lin], [r["mean_rescue_ratio"] * 100 for r in lin], "-o", color=BLUE, ms=3.2,
            mec="white", mew=0.4, lw=1.2, zorder=4)
    best = trials["trial_0029"]
    ax.scatter([best["round"]], [best["mean_rescue_ratio"] * 100], marker="*", s=70, color=BLUE, edgecolor="white",
               linewidth=0.4, zorder=5)
    ax.axhline(heur, color=C_HEUR, ls=(0, (4, 2)), lw=1.0, zorder=3)
    ax.text(60.6, heur - 1.4, f"Expert heuristic {heur:.2f}%", color="#9A6A00", ha="right", va="top", fontsize=6.5)

    fy = -4.0
    ax.axhline(fy, color=VERMILION, lw=0.4, ls=(0, (1, 2)), alpha=0.6, zorder=1)
    ax.scatter([f["round_num"] for f in failed], [fy] * len(failed), marker="x", s=14, color=VERMILION, lw=0.9, zorder=3)
    ax.text(-0.8, fy, "Failed", color=VERMILION, ha="right", va="center", fontsize=6.5)

    notes = {0: (2, -9, "left"), 3: (2, 5, "left"), 12: (-3, 6, "right"), 13: (1, 8, "left"), 29: (0, 7, "center"),
             31: (4, 0, "left"), 60: (0, 6, "right")}
    for rnd, (dx, dy, ha) in notes.items():
        r = next(x for x in trials.values() if x["round"] == rnd)
        v = r["mean_rescue_ratio"] * 100
        ax.annotate(f"{rnd:04d}: {v:.2f}%", (rnd, v), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=6, color=BLUE if r["trial_id"] in lineage else "#555555")

    ax.set_xlim(-3.5, 61.5)
    ax.set_ylim(-7, 55)
    ax.set_yticks(range(0, 51, 10))
    ax.set_xticks(range(0, 61, 10))
    ax.spines["left"].set_bounds(0, 55)
    ax.set_xlabel("Optimisation round")
    ax.set_ylabel("Mean rescue rate (%)")
    handles = [
        Line2D([], [], color=BLUE, marker="o", ms=3.2, mec="white", mew=0.4, lw=1.2, label="Ancestry of trial_0029"),
        Line2D([], [], color="#A6A6A6", marker="o", ms=3.2, mec="white", mew=0.3, lw=0, label="Other validated node"),
        Line2D([], [], color="#C9C9C9", lw=0.8, label="Code-parent edge"),
        Line2D([], [], color=C_HEUR, lw=1.0, ls=(0, (4, 2)), label="Expert heuristic"),
        Line2D([], [], color=VERMILION, marker="x", ms=3.5, lw=0, mew=0.9, label="Failed round (no score)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.12), ncol=2, columnspacing=1.4)
    save(fig, FIG / "01_optimization_trajectory_v4.png")


# ---------------------------------------------------------------------------
# Fig. 5  Sequential gains along the ancestry (half-page)
# ---------------------------------------------------------------------------

LINEAGE_LABELS = {
    "trial_0002": "Unit–building attention", "trial_0003": "1M steps + cosine LR",
    "trial_0008": "2M steps + selection", "trial_0010": "Passivity penalty",
    "trial_0012": "Attention to logits", "trial_0013": "Extra context features*",
    "trial_0015": "Peer-logit suppression", "trial_0017": "Extra building features*",
    "trial_0019": "Backlog shaping", "trial_0024": "Urgency bias (inactive)*",
    "trial_0025": "Auxiliary heads*", "trial_0027": "Prediction bias (inactive)*",
    "trial_0029": "Distance bias (small, fixed)*",
}


def fig_lineage():
    lin = read(DATA / "winning_lineage.json")[1:]
    deltas = np.array([r["delta_vs_parent_pp"] for r in lin])
    fig, ax = plt.subplots(figsize=(HALF, 72 * MM))
    fig.subplots_adjust(left=0.49, right=0.95, bottom=0.13, top=0.98)
    y = np.arange(len(lin))
    hl = {"trial_0012"}
    colors = [BLUE if r["trial_id"] in hl else "#9CC3E0" for r in lin]
    ax.barh(y, deltas, height=0.68, color=colors, edgecolor="none")
    for yy, v, r in zip(y, deltas, lin):
        ax.text(v + 0.15, yy, f"+{v:.2f}", va="center", fontsize=6,
                fontweight="bold" if r["trial_id"] in hl else "normal")
    ax.set_yticks(y, [f"{r['trial_id'][-4:]}  {LINEAGE_LABELS[r['trial_id']]}" for r in lin], fontsize=6.3)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 10.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Gain over parent (pp)")
    ax.text(10.4, len(lin) - 0.6, f"Cumulative +{deltas.sum():.2f} pp", ha="right", va="bottom", fontsize=6,
            color="#444444")
    save(fig, FIG / "02_lineage_gains_v3.png")


# ---------------------------------------------------------------------------
# Fig. 7  Performance comparison and matched episodes
# ---------------------------------------------------------------------------

def fig_performance():
    arrays, h = episode_arrays()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 66 * MM), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.17, top=0.93, wspace=0.28)

    sets = [("Initial RL\n(trial_0000)", arrays["trial_0000"], C_ROOT),
            ("Expert\nheuristic", h, C_HEUR),
            ("Parent\n(trial_0027)", arrays["trial_0027"], C_PARENT),
            ("Selected\n(trial_0029)", arrays["trial_0029"], C_SEL)]
    offsets = np.linspace(-0.17, 0.17, 5)
    for i, (lab, arr, col) in enumerate(sets):
        g = arr.mean(axis=1) * 100
        a.bar(i, g.mean(), width=0.62, color=col, edgecolor="none", zorder=1)
        a.errorbar(i, g.mean(), yerr=g.std(ddof=0), color=INK, capsize=2.5, elinewidth=0.8, capthick=0.8, zorder=3)
        a.scatter(i + offsets, g, s=7, color="white", edgecolor=INK, linewidth=0.5, zorder=4)
        a.text(i, g.max() + 2.0, f"{g.mean():.2f}%", ha="center", va="bottom", fontsize=6.5,
               fontweight="bold" if i == 3 else "normal")
    a.set_xticks(range(4), [s[0] for s in sets])
    a.tick_params(axis="x", length=0)
    a.set_ylim(0, 70)
    a.set_yticks(range(0, 61, 10))
    a.spines["left"].set_bounds(0, 60)
    a.set_ylabel("Rescue rate (%)")
    a.legend(handles=[Line2D([], [], color=INK, marker="_", ms=6, lw=0.8, label="Mean ± population SD"),
                      Line2D([], [], color=INK, marker="o", ms=3, mfc="white", mew=0.5, lw=0, label="Group mean (n = 5)")],
             loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, columnspacing=1.2)
    panel_label(a, "(a)", dx_pt=-26)

    markers = ["o", "s", "^", "D", "v"]
    gcol = [BLUE, ORANGE, GREEN, PURPLE, VERMILION]
    sel = arrays["trial_0029"]
    for s in range(5):
        b.scatter(h[s] * 100, sel[s] * 100, s=11, marker=markers[s], facecolor="none", edgecolor=gcol[s],
                  linewidth=0.7, label=f"Group {s}", zorder=3)
    lo, hi = 20, 70
    b.plot([lo, hi], [lo, hi], color="#666666", ls=(0, (4, 2)), lw=0.7, zorder=1, label="y = x")
    b.set_xlim(lo, hi)
    b.set_ylim(lo, hi)
    b.set_aspect("equal", adjustable="box")
    b.set_xticks(range(20, 71, 10))
    b.set_yticks(range(20, 71, 10))
    b.set_xlabel("Expert heuristic rescue rate (%)")
    b.set_ylabel("trial_0029 rescue rate (%)")
    d = sel - h
    w, t, l = int((d > 1e-9).sum()), int((np.abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())
    b.text(0.03, 0.97, f"{w} wins, {t} ties, {l} losses\n(100 matched episodes)", transform=b.transAxes,
           ha="left", va="top", fontsize=6.5)
    b.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
    panel_label(b, "(b)", dx_pt=-26)
    save(fig, FIG / "03_performance_comparison_v3.png")


# ---------------------------------------------------------------------------
# Fig. 8  Paired group gains
# ---------------------------------------------------------------------------

def fig_paired_groups():
    stats = read(DATA / "paired_statistics.json")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 60 * MM), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.27, top=0.89, wspace=0.12)
    for ax, key, title, lab in [(axes[0], "trial_0029_vs_heuristic", "trial_0029 vs. expert heuristic", "(a)"),
                                (axes[1], "trial_0029_vs_trial_0027", "trial_0029 vs. parent trial_0027", "(b)")]:
        st = stats[key]
        g = np.array(st["group_deltas"]) * 100
        mean = st["mean_delta_pp"]
        lo, hi = np.array(st["group_t95_ci"]) * 100
        x = np.arange(5)
        ax.axhspan(lo, hi, color="#BFBFBF", alpha=0.35, lw=0, zorder=0)
        ax.bar(x, g, width=0.6, color=[BLUE if v > 0 else VERMILION for v in g], edgecolor="none", zorder=2)
        ax.axhline(0, color=INK, lw=0.6, zorder=3)
        ax.axhline(mean, color=INK, ls=(0, (4, 2)), lw=0.8, zorder=3)
        for i, v in enumerate(g):
            if abs(v) >= 0.9:
                half = 0.25
                spans = [(v / 2, "center"), (v - np.sign(v) * (0.12 + half), "center")]
                yy = next((y for y, _ in spans if abs(y - mean) > half + 0.1), spans[0][0])
                ax.text(i, yy, f"{v:+.2f}", ha="center", va="center", fontsize=6, color="white",
                        fontweight="bold", zorder=4)
            else:
                ax.text(i, v + (0.12 if v >= 0 else -0.12), f"{v:+.2f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=6, zorder=4)
        ax.text(0.98, 0.97, f"Mean {mean:+.2f} pp\n95% t CI [{lo:+.2f}, {hi:+.2f}]", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5)
        ax.set_xticks(x, [str(i) for i in x])
        ax.set_xlabel("Paired group (training seed / scenario set)")
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_ylim(-2, 6)
        ax.set_xlim(-0.6, 4.6)
        panel_label(ax, lab, dx_pt=-24 if lab == "(a)" else -10, dy_pt=8)
    axes[0].set_ylabel("Mean paired gain (pp)")
    axes[1].tick_params(axis="y", labelleft=True)
    handles = [Patch(color=BLUE, label="Positive group gain"), Patch(color=VERMILION, label="Negative group gain"),
               Line2D([], [], color=INK, ls=(0, (4, 2)), lw=0.8, label="Mean of five groups"),
               Patch(color="#BFBFBF", alpha=0.35, label="95% t interval (df = 4)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.0), columnspacing=1.6)
    save(fig, FIG / "04_paired_group_gains_v2.png")


# ---------------------------------------------------------------------------
# Fig. 9  Behavioural diagnostics
# ---------------------------------------------------------------------------

def fig_mechanism():
    diag = {x["trial_id"]: x for x in read(DATA / "diagnostics.json")}
    r, s = diag["trial_0000"], diag["trial_0029"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 56 * MM), gridspec_kw={"width_ratios": [0.72, 1.25, 1.18]})
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.29, top=0.90, wspace=0.42)
    w = 0.36

    ax = axes[0]
    keys = [("discovery_ratio", "Discovery"), ("road_restoration_ratio", "Road\nrestoration")]
    for i, (k, _) in enumerate(keys):
        for j, (d, col) in enumerate([(r, C_ROOT), (s, C_SEL)]):
            v = d[k] * 100
            ax.bar(i + (j - 0.5) * w, v, width=w, color=col, edgecolor="none")
            ax.text(i + (j - 0.5) * w, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(range(2), [k[1] for k in keys])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Rate (%)")
    panel_label(ax, "(a)", dx_pt=-24, dy_pt=4)

    ax = axes[1]
    types = ["drone", "search", "rescue", "medical", "clearance"]
    for i, t in enumerate(types):
        for j, (d, col) in enumerate([(r, C_ROOT), (s, C_SEL)]):
            v = d["noop_" + t] * 100
            ax.bar(i + (j - 0.5) * w, v, width=w, color=col, edgecolor="none")
            if v < 0.05:
                ax.text(i + (j - 0.5) * w, 1.0, "0.0", ha="center", va="bottom", fontsize=5.8, color=BLUE)
    ax.set_xticks(range(5), [t.capitalize() for t in types], rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Conditional no-op rate (%)")
    panel_label(ax, "(b)", dx_pt=-24, dy_pt=4)

    ax = axes[2]
    xpos = np.arange(5, 100, 10)
    br, bs = np.array(r["backlog_curve_deciles"]), np.array(s["backlog_curve_deciles"])
    ax.fill_between(xpos, bs, br, where=bs < br, interpolate=True, color=SKY, alpha=0.25, lw=0)
    ax.plot(xpos, br, "-s", color=C_ROOT, ms=3, mec="white", mew=0.4)
    ax.plot(xpos, bs, "-o", color=C_SEL, ms=3, mec="white", mew=0.4)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Normalised episode progress (%)")
    ax.set_ylabel("Discovered, rescuable,\nunrescued survivors")
    handles = [
        Line2D([], [], color=C_ROOT, marker="s", ms=3.5, lw=1.0, mec="white", mew=0.4, label="Initial RL (trial_0000)"),
        Line2D([], [], color=C_SEL, marker="o", ms=3.5, lw=1.0, mec="white", mew=0.4, label="Best discovered (trial_0029)"),
        Patch(facecolor=SKY, alpha=0.25, edgecolor="none", label="trial_0029 lower"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=5.8, handlelength=1.4, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.2)
    panel_label(ax, "(c)", dx_pt=-30, dy_pt=4)

    fig.text(0.5, 0.015, f"End-of-episode backlog: trial_0000 {r['final_backlog_mean']:.2f}, "
             f"trial_0029 {s['final_backlog_mean']:.2f} survivors per episode", ha="center", va="bottom",
             fontsize=6.5, color="#444444")
    save(fig, FIG / "08_mechanism_comparison_v3.png")


# ---------------------------------------------------------------------------
# Fig. 10  Controlled training ablation
# ---------------------------------------------------------------------------

def fig_ablation():
    an = ABL
    train = pd.read_csv(an / "paper_training_summary.csv")
    heur = float(pd.read_csv(an / "paper_heuristic_summary.csv")["mean_rescue_ratio"].iloc[0]) * 100
    pairs = pd.read_csv(an / "training_paired_effects.csv")
    g = train.groupby("variant")["mean_rescue_ratio"]
    assert (g.count() == 10).all()
    means = (g.mean() * 100).sort_values(ascending=False)
    sd = (g.std(ddof=1) * 100).reindex(means.index)

    fig = plt.figure(figsize=(FULL, 100 * MM))
    a = fig.add_axes([0.105, 0.125, 0.30, 0.82])
    b = fig.add_axes([0.635, 0.125, 0.29, 0.82])

    y = np.arange(len(means))
    a.axvline(heur, color=C_HEUR, ls=(0, (4, 2)), lw=0.9, zorder=1)
    a.errorbar(means.values, y, xerr=sd.values, fmt="o", ms=3.2, color=BLUE, mec="white", mew=0.4, ecolor="#7F7F7F",
               elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
    a.set_yticks(y, means.index, fontsize=6.3)
    a.tick_params(axis="y", length=0)
    a.invert_yaxis()
    a.set_ylim(len(means) - 0.4, -0.9)
    a.set_xlim(28, 54)
    a.set_xlabel("Rescue rate (%)")
    a.grid(axis="x", color="#EBEBEB", lw=0.5, zorder=0)
    a.text(heur + 0.4, len(means) - 0.75, f"Expert heuristic\n{heur:.2f}%", color="#9A6A00", ha="left", va="bottom",
           fontsize=6)
    for yi, m in zip(y, means.values):
        a.text(1.02, yi, f"{m:.2f}", transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=6)
    a.text(1.02, -0.9, "Mean", transform=a.get_yaxis_transform(), va="bottom", ha="left", fontsize=6,
           fontweight="bold")
    a.set_title("Variant mean ± across-seed SD", loc="left", fontsize=7)
    panel_label(a, "(a)", dx_pt=-44, dy_pt=4)

    yb = np.arange(len(pairs))
    sig = pairs["holm_significant_0_05"].astype(bool).values
    b.axvline(0, color=INK, lw=0.6, zorder=1)
    b.grid(axis="x", color="#EBEBEB", lw=0.5, zorder=0)
    for i, row in pairs.iterrows():
        col = BLUE if sig[i] else "#7F7F7F"
        b.errorbar(row.mean_delta_pp, i, xerr=[[row.mean_delta_pp - row.ci95_low_pp], [row.ci95_high_pp - row.mean_delta_pp]],
                   fmt="o" if sig[i] else "o", ms=3.4 if sig[i] else 3.0, color=col, mfc=col if sig[i] else "white",
                   mew=0.7, ecolor=col, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
        b.text(1.02, i, f"{row.mean_delta_pp:+.2f}" + ("*" if sig[i] else ""), transform=b.get_yaxis_transform(),
               va="center", ha="left", fontsize=6, fontweight="bold" if sig[i] else "normal",
               color=BLUE if sig[i] else INK)
    b.text(1.02, -0.9, "Δ (pp)", transform=b.get_yaxis_transform(), va="bottom", ha="left", fontsize=6,
           fontweight="bold")
    b.set_yticks(yb, [f"{r.variant} − {r.reference}" for r in pairs.itertuples()], fontsize=6.3)
    b.tick_params(axis="y", length=0)
    b.invert_yaxis()
    b.set_ylim(len(pairs) - 0.4, -0.9)
    b.set_xlim(-7, 13)
    b.set_xticks([-5, 0, 5, 10])
    b.set_xlabel("Paired rescue-rate difference (pp)")
    b.set_title("Paired effect, 95% crossed-bootstrap CI", loc="left", fontsize=7)
    panel_label(b, "(b)", dx_pt=-66, dy_pt=4)

    handles = [Line2D([], [], color=BLUE, marker="o", ms=3.4, lw=0.8, label="Holm-adjusted p < 0.05 (*)"),
               Line2D([], [], color="#7F7F7F", marker="o", mfc="white", ms=3.0, lw=0.8, label="Not significant")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.70, 0.0), columnspacing=1.6)
    fig.text(0.02, 0.018, "10 paired model seeds × 100 shared test scenarios", ha="left", va="bottom", fontsize=6,
             color="#444444")
    save(fig, FIG / "training_ablation_summary_v2.png")


# ---------------------------------------------------------------------------
# Fig. 11  Training-seed stability and paired outcomes (generalization)
# ---------------------------------------------------------------------------

def fig_generalization():
    d = read(GEN / "statistics.json")
    cells = [c["id"] for c in d["test_cells"]]
    names = [c.replace("_load", "") for c in cells]
    mat = np.array([d["cells"][c]["paired"]["H1"]["seed_mean_deltas"] for c in cells]) * 100
    assert mat.shape == (10, 5) and (mat > 0).all()

    fig = plt.figure(figsize=(FULL, 76 * MM))
    a = fig.add_axes([0.085, 0.23, 0.355, 0.66])
    cax = fig.add_axes([0.45, 0.23, 0.012, 0.66])
    b = fig.add_axes([0.575, 0.23, 0.41, 0.66])
    im = a.imshow(mat, cmap="Blues", vmin=0, vmax=2.5, aspect="auto", interpolation="none")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            a.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                   color="white" if mat[i, j] > 1.6 else INK)
    a.set_xticks(range(5), [str(s) for s in d["training_seeds"]], rotation=30, ha="right", rotation_mode="anchor")
    a.set_yticks(range(10), names)
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    a.set_xlabel("Training seed")
    a.set_ylabel("Test condition")
    a.set_title("Gain over heuristic per trained model (pp)", loc="left", fontsize=7)
    panel_label(a, "(a)", dx_pt=-36, dy_pt=4)
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.set_label("Rescue-rate gain over heuristic (pp)", fontsize=6.5, labelpad=3)

    colors = {"win": BLUE, "tie": "#C8C8C8", "loss": VERMILION}
    left = np.zeros(10)
    for key in ["win", "tie", "loss"]:
        vals = np.array([d["cells"][c]["paired"]["H1"][key] for c in cells]) / 5
        b.barh(np.arange(10), vals, left=left, height=0.68, color=colors[key], edgecolor="white", linewidth=0.4,
               label=key.capitalize())
        for i, v in enumerate(vals):
            if v >= 6:
                b.text(left[i] + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=5.8,
                       color="white" if key != "tie" else INK)
        left += vals
    assert np.allclose(left, 100)
    b.set_yticks(range(10), names)
    b.tick_params(axis="y", length=0)
    b.set_ylim(9.5, -0.5)
    b.set_xlim(0, 100)
    b.set_xticks(range(0, 101, 20))
    b.set_xlabel("Matched model–scenario comparisons (%)")
    b.set_title("Paired outcomes against heuristic", loc="left", fontsize=7)
    b.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1.0, columnspacing=1.0,
             borderaxespad=0.1)
    panel_label(b, "(b)", dx_pt=-22, dy_pt=4)
    fig.text(0.5, 0.015, "Each row: 5 models × 100 shared scenarios; model–scenario comparisons are correlated.",
             ha="center", va="bottom", fontsize=6, color="#444444")
    save(fig, FIG / "fig2_training_seed_stability_v3.png")  # v3 (2026-10-19): "H1" labels -> "heuristic"


if __name__ == "__main__":
    fig_trajectory()
    fig_lineage()
    fig_performance()
    fig_paired_groups()
    fig_mechanism()
    fig_ablation()
    fig_generalization()
