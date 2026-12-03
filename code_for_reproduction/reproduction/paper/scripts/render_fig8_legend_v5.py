"""Redraw only Fig. 8, moving the legend below panel b without changing data."""
from pathlib import Path
import importlib.util
import os
SOURCE=Path(__file__).resolve().parent / 'render_data_figures_v3.py'
spec=importlib.util.spec_from_file_location('original_plot',SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUTPUT=Path(os.environ.get('FIG8_OUTPUT_DIR',Path(__file__).resolve().parents[1] / 'figures'))
OUTPUT.mkdir(parents=True,exist_ok=True)
m.FIG=OUTPUT
# Retain original dimensions, fonts, data and plotting commands.
def save_local(fig,path):
    fig.set_dpi(m.DPI)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    left,right=fig.axes[0],fig.axes[2]
    legend=right.get_legend()
    label_box=left.xaxis.label.get_window_extent(renderer)
    text_box=legend.get_texts()[0].get_window_extent(renderer)
    shift=((label_box.y0+label_box.y1)-(text_box.y0+text_box.y1))/2
    legend.set_bbox_to_anchor((0.5,-0.20+shift/right.bbox.height),transform=right.transAxes)
    fig.savefig(path,dpi=m.DPI,facecolor='white')
    m.plt.close(fig)
    print(path)
m.save=save_local

exec('def fig_generalization():\n    d = read(GEN / "statistics.json")\n    cells = [c["id"] for c in d["test_cells"]]\n    names = [c.replace("_load", "") for c in cells]\n    mat = np.array([d["cells"][c]["paired"]["H1"]["seed_mean_deltas"] for c in cells]) * 100\n    assert mat.shape == (10, 5) and (mat > 0).all()\n\n    fig = plt.figure(figsize=(FULL, 76 * MM))\n    a = fig.add_axes([0.085, 0.23, 0.355, 0.66])\n    cax = fig.add_axes([0.45, 0.23, 0.012, 0.66])\n    b = fig.add_axes([0.575, 0.23, 0.41, 0.66])\n    im = a.imshow(mat, cmap="Blues", vmin=0, vmax=2.5, aspect="auto", interpolation="none")\n    for i in range(mat.shape[0]):\n        for j in range(mat.shape[1]):\n            a.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,\n                   color="white" if mat[i, j] > 1.6 else INK)\n    a.set_xticks(range(5), [str(s) for s in d["training_seeds"]], rotation=30, ha="right", rotation_mode="anchor")\n    a.set_yticks(range(10), names)\n    a.tick_params(length=0)\n    for sp in a.spines.values():\n        sp.set_visible(True)\n        sp.set_linewidth(0.5)\n    a.set_xlabel("Training seed")\n    a.set_ylabel("Test condition")\n    a.set_title("Gain over calibrated H1 per trained model (pp)", loc="left", fontsize=7)\n    panel_label(a, "(a)", dx_pt=-36, dy_pt=4)\n    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5])\n    cb.outline.set_linewidth(0.5)\n    cb.ax.tick_params(labelsize=6, length=2, width=0.5)\n    cb.set_label("Rescue-rate gain over H1 (pp)", fontsize=6.5, labelpad=3)\n\n    colors = {"win": BLUE, "tie": "#C8C8C8", "loss": VERMILION}\n    left = np.zeros(10)\n    for key in ["win", "tie", "loss"]:\n        vals = np.array([d["cells"][c]["paired"]["H1"][key] for c in cells]) / 5\n        b.barh(np.arange(10), vals, left=left, height=0.68, color=colors[key], edgecolor="white", linewidth=0.4,\n               label=key.capitalize())\n        for i, v in enumerate(vals):\n            if v >= 5:\n                b.text(left[i] + v / 2, i, f"{v:.1f}", ha="center", va="center",\n                       fontsize=5.3 if v < 7 else 5.8,\n                       color="white" if key != "tie" else INK)\n        left += vals\n    assert np.allclose(left, 100)\n    b.set_yticks(range(10), names)\n    b.tick_params(axis="y", length=0)\n    b.set_ylim(9.5, -0.5)\n    b.set_xlim(0, 100)\n    b.set_xticks(range(0, 101, 20))\n    b.set_xlabel("Matched model–scenario comparisons (%)")\n    b.set_title("Paired outcomes against calibrated H1", loc="left", fontsize=7)\n    b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.20), handlelength=1.0, columnspacing=1.0,\n             borderaxespad=0.1)\n    panel_label(b, "(b)", dx_pt=-22, dy_pt=4)\n    fig.text(0.5, 0.015, "Each row: 5 models × 100 shared scenarios; model–scenario comparisons are correlated.",\n             ha="center", va="bottom", fontsize=6, color="#444444")\n    save(fig, FIG / "fig2_training_seed_stability_v5.png")',m.__dict__)
m.fig_generalization()
