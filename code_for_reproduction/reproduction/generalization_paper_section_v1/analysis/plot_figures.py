"""Publication figures from audited statistics; 180 mm wide, PDF/SVG/600 dpi PNG."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/generalization-paper-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data/statistics.json").read_text())
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#B8B8B8"
WIDTH = 180 / 25.4
font_manager.findfont("Times New Roman", fallback_to_default=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.labelsize": 10,
    "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 9, "axes.linewidth": .65, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})


def save(fig, stem):
    (ROOT / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(ROOT / "figures" / f"{stem}.{ext}", dpi=600)
    plt.close(fig)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=.6, length=3)


def effects():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.25), gridspec_kw={"width_ratios": [1.0, .95]})
    fig.subplots_adjust(left=.217, right=.982, bottom=.17, top=.88, wspace=.19)
    labels = [f"{c['id'].replace('_load', '')}   {c['buildings']}/{sum(c['resources'])}/{c['survivors']}" for c in DATA["test_cells"]] + ["All conditions"]
    rows = [DATA["cells"][c["id"]]["paired"] for c in DATA["test_cells"]] + [DATA["aggregates"]["all_10_equal_cells"]["paired"]]
    y = np.arange(len(labels))
    for a, ax in enumerate(axes):
        clean(ax)
        for lo, hi in [(4.5, 7.5), (8.5, 9.5)]:
            ax.axhspan(lo, hi, color="#F2F2F2", zorder=0)
        ax.axhline(9.5, color="#777777", linewidth=.65)
        ax.axvline(0, color="#555555", linewidth=.7)
        ax.grid(axis="x", linewidth=.4, alpha=.25)
        for h, color, offset, marker in [("H1", BLUE, -.15, "o"), ("H0", ORANGE, .15, "s")]:
            values = np.array([100*r[h]["mean_delta"] if a == 0 else r[h]["relative_gain_pct"] for r in rows])
            limits = np.array([np.array(r[h]["ci95"])*100 if a == 0 else r[h]["relative_ci95_pct"] for r in rows])
            ax.errorbar(values, y+offset, xerr=np.stack([values-limits[:,0], limits[:,1]-values]),
                        fmt=marker, color=color, markersize=4, capsize=2, elinewidth=1, label=f"vs {h}")
        ax.set_ylim(10.65, -.65)
        ax.set_yticks(y, labels if a == 0 else [""]*len(y))
        ax.tick_params(axis="y", length=0)
        ax.set_xlim((-.3, 9.4) if a == 0 else (-.8, 29))
        ax.set_xticks([0, 2, 4, 6, 8] if a == 0 else [0, 5, 10, 15, 20, 25])
        ax.set_xlabel("Paired rescue-rate gain (pp)" if a == 0 else "Relative rescue-rate gain (%)")
        ax.set_title("(a) Absolute improvement" if a == 0 else "(b) Relative improvement", loc="left", pad=11, fontweight="bold")
    axes[0].text(-.02, 1.025, "Condition   B/U/N", transform=axes[0].transAxes, ha="right", fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.59, 1.0))
    fig.text(.5, .066, "Five training seeds; 100 paired scenarios per condition; crossed bootstrap 95% CIs", ha="center", fontsize=8.5)
    fig.text(.5, .034, "Shading: T5-T7 size extrapolation and T9 size/load shift. Aggregate: equal condition weights.", ha="center", fontsize=8)
    save(fig, "fig1_paired_generalization_gains")


def stability():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.55), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.07, right=.97, bottom=.32, top=.84, wspace=.28)
    cell_names = [c["id"] for c in DATA["test_cells"]]
    mat = np.array([DATA["cells"][c]["paired"]["H1"]["seed_mean_deltas"] for c in cell_names])*100
    im = axes[0].imshow(mat, cmap="YlGnBu", vmin=0, vmax=2.5, aspect="auto", interpolation="none")
    axes[0].set_xticks(np.arange(5), [str(s) for s in DATA["training_seeds"]], rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(np.arange(10), [c.replace("_load", "") for c in cell_names])
    axes[0].set_xlabel("Training seed", labelpad=4)
    axes[0].set_title("(a) Gains for individual trained models", loc="left", pad=25, fontweight="bold")
    axes[0].tick_params(length=0)
    for i in range(10):
        for j in range(5):
            axes[0].text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", color="white" if mat[i,j]>1.55 else "#111111", fontsize=8.5)
    cax = fig.add_axes([.07, .10, .4, .021])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, .5, 1, 1.5, 2, 2.5])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label("Rescue-rate gain over H1 (pp)", fontsize=9, labelpad=3)
    ax = axes[1]
    clean(ax)
    ax.set_title("(b) Paired outcomes against H1", loc="left", pad=25, fontweight="bold")
    bottom = np.zeros(10)
    colors = {"win": BLUE, "tie": GRAY, "loss": ORANGE}
    for key in ["win", "tie", "loss"]:
        values = np.array([DATA["cells"][c]["paired"]["H1"][key] for c in cell_names])/5
        ax.barh(np.arange(10), values, left=bottom, color=colors[key], height=.7, edgecolor="white", linewidth=.35)
        for i, value in enumerate(values):
            ax.text(bottom[i]+value/2, i, f"{value:.1f}", ha="center", va="center", fontsize=7.5, color="white" if key != "tie" else "#111111")
        bottom += values
    ax.set_ylim(9.6, -.6)
    ax.set_yticks(np.arange(10), [c.replace("_load", "") for c in cell_names])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Model-scenario comparisons (%)")
    ax.legend(handles=[Patch(color=colors[k], label=k.title()) for k in colors], ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.006), frameon=False, fontsize=8,
              columnspacing=.85, handlelength=1)
    fig.text(.5, .015, "Each row: 5 models × 100 shared scenarios. Model-scenario comparisons are correlated.", ha="center", fontsize=8)
    save(fig, "fig2_training_seed_stability")


def absolute():
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    fig.subplots_adjust(left=.1, right=.98, bottom=.25, top=.83)
    clean(ax)
    x = np.arange(10)
    for h, color, marker, ls in [("H0", GRAY, "^", "--"), ("H1", ORANGE, "s", "--"), ("FUSION", BLUE, "o", "-")]:
        vals = [100*(DATA["cells"][c["id"]]["FUSION_mean"] if h == "FUSION" else DATA["cells"][c["id"]]["baselines"][h]) for c in DATA["test_cells"]]
        ax.plot(x, vals, marker=marker, markersize=4.5, linestyle=ls, color=color, label=h)
    ax.set_xticks(x, [c["id"].replace("_load", "") for c in DATA["test_cells"]])
    ax.set_ylim(0, 70)
    ax.set_ylabel("Mean final rescue rate (%)")
    ax.set_xlabel("Test condition")
    ax.grid(axis="y", alpha=.25, linewidth=.5)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.27))
    ax.text(.01, .03, "Equal-condition means: FUSION 49.862%; H1 48.377%; H0 44.576%", transform=ax.transAxes, fontsize=9)
    fig.text(.5, .043, "Lines connect discrete test conditions for readability; they do not indicate a continuous scale.", ha="center", fontsize=8)
    save(fig, "figS1_absolute_rescue_rates")


if __name__ == "__main__":
    effects()
    stability()
    absolute()
    (ROOT / "reports/figure_specification.json").write_text(json.dumps({"width_mm": 180, "font": "Times New Roman", "font_size_pt": 9,
        "png_dpi": 600, "formats": ["pdf", "svg", "png"], "pdf_fonttype": 42, "svg_text_editable": True,
        "palette": "Okabe-Ito blue/orange with gray; distinct marker shapes; zero reference lines for effects and a raw-rate axis starting at zero",
        "figure_1_error_bars": "crossed paired bootstrap percentile 95% CI; pointwise, unadjusted",
        "figure_2_heatmap_limits_pp": [0, 2.5]}, indent=2)+"\n")
    print("Generated three figures in PDF, SVG and 600 dpi PNG.")
