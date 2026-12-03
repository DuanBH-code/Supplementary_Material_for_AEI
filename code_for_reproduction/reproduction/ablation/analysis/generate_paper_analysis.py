#!/usr/bin/env python3
"""Rebuild the paper-facing algorithm-ablation analysis from frozen results.

The training matrix is analysed at the model-seed level (10 paired seeds) and
the inference intervention matrix at the model-scenario level (5 x 100
paired observations).  The script never re-runs training and never edits the
frozen JSON snapshots in ``analysis/``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import difflib
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
ANALYSIS = BASE / "analysis"
FIGURES = BASE / "figures" / "paper_analysis"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.55,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

BLUE = "#1f5a7a"
ORANGE = "#c26a35"
GREEN = "#2f7655"
GRAY = "#8993a0"
RED = "#a5403e"
INK = "#20252b"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def group_episode_metrics(episodes: list[dict[str, Any]]) -> dict[str, float]:
    keys = [
        "rescue_ratio", "death_ratio", "alive_unrescued_ratio", "discovery_ratio",
        "mean_response_time_hours", "mean_travel_distance", "backlog_mean",
        "backlog_final", "duplicate_excess_rate", "invalid_assignments",
        "road_restoration_ratio",
    ]
    out: dict[str, float] = {}
    for key in keys:
        vals = []
        for ep in episodes:
            value = ep.get(key)
            if value is None and key == "alive_unrescued_ratio":
                value = 1.0 - float(ep["rescue_ratio"]) - float(ep["death_ratio"])
            if value is not None:
                vals.append(float(value))
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def load_training() -> tuple[pd.DataFrame, pd.DataFrame]:
    model_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    for path in sorted((BASE / "results" / "train").glob("*/seed_*/result.json")):
        data = read_json(path)
        row = {
            "variant": data["variant"], "seed": int(data["seed"]),
            "mean_rescue_ratio": float(data["mean_rescue_ratio"]),
            "selected_step": int(data.get("selected_step", 0)),
            "requested_steps": int(data.get("requested_steps", 0)),
            "actual_steps": int(data.get("actual_steps", 0)),
            "train_wall_time_s": float(data.get("train_wall_time_s", np.nan)),
            "parameter_count": int(data.get("parameter_count", 0)),
            "omitted_trainable_parameters": len(data.get("omitted_trainable_parameters", [])),
        }
        row.update(group_episode_metrics(data.get("episodes", [])))
        model_rows.append(row)
        for ep in data.get("episodes", []):
            episode_rows.append({"variant": data["variant"], "seed": int(data["seed"]), **ep})
    return pd.DataFrame(model_rows), pd.DataFrame(episode_rows)


def load_inference() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    for path in sorted((BASE / "results" / "inference").glob("*/seed_*/result.json")):
        data = read_json(path)
        row = {"condition": data["intervention"], "seed": int(data["seed"]),
               "mean_rescue_ratio": float(data["mean_rescue_ratio"])}
        row.update(group_episode_metrics(data.get("episodes", [])))
        model_rows.append(row)
        for ep in data.get("episodes", []):
            episode_rows.append({"condition": data["intervention"], "seed": int(data["seed"]), **ep})
    hdata = read_json(BASE / "results" / "heuristic" / "result.json")
    hrow = {"condition": "heuristic", "seed": -1,
            "mean_rescue_ratio": float(hdata["mean_rescue_ratio"])}
    hrow.update(group_episode_metrics(hdata.get("episodes", [])))
    episode_rows.extend({"condition": "heuristic", "seed": -1, **ep} for ep in hdata.get("episodes", []))
    return pd.DataFrame(model_rows), pd.DataFrame(episode_rows), pd.DataFrame([hrow])


def save_tables(train: pd.DataFrame, train_ep: pd.DataFrame, inf: pd.DataFrame,
                inf_ep: pd.DataFrame, heuristic: pd.DataFrame) -> list[Path]:
    tables = {
        "paper_training_summary.csv": train.sort_values(["mean_rescue_ratio", "variant"], ascending=[False, True]),
        "paper_training_episode_metrics.csv": train_ep,
        "paper_inference_summary.csv": inf.sort_values(["condition", "seed"]),
        "paper_inference_episode_metrics.csv": inf_ep,
        "paper_heuristic_summary.csv": heuristic,
    }
    out = []
    for name, frame in tables.items():
        path = ANALYSIS / name
        frame.to_csv(path, index=False, float_format="%.9g")
        out.append(path)
    return out


def paired_seed_deltas(train: pd.DataFrame, variant: str, reference: str) -> np.ndarray:
    a = train[train.variant == variant].set_index("seed")["mean_rescue_ratio"]
    b = train[train.variant == reference].set_index("seed")["mean_rescue_ratio"]
    seeds = sorted(set(a.index) & set(b.index))
    return (a.loc[seeds] - b.loc[seeds]).to_numpy(float) * 100.0


def crossed_bootstrap(delta: np.ndarray, seed: int = 20260920, reps: int = 2000) -> tuple[float, float]:
    """Match summarize.py: resample model rows and scenario columns independently."""
    arr = np.asarray(delta, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for i in range(reps):
        rows = rng.integers(0, arr.shape[0], arr.shape[0])
        cols = rng.integers(0, arr.shape[1], arr.shape[1])
        means[i] = arr[np.ix_(rows, cols)].mean()
    return tuple(np.quantile(means, [0.025, 0.975]))


def exact_signflip_p(delta_pp: np.ndarray) -> float:
    """Two-sided exact sign-flip p-value at the model-seed unit."""
    d = np.asarray(delta_pp, dtype=float)
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=len(d))))
    null = (signs * d).mean(axis=1)
    return float(np.mean(np.abs(null) >= abs(float(d.mean())) - 1e-12))


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted_sorted = np.maximum.accumulate(np.asarray([p_values[i] * (len(p_values) - j) for j, i in enumerate(order)]))
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    out = np.empty(len(p_values))
    out[order] = adjusted_sorted
    return [float(x) for x in out]


def save_paired_contrasts(train: pd.DataFrame, summary: dict[str, Any]) -> Path:
    rows = []
    raw_deltas = []
    for c in summary["training_contrasts"]:
        d = paired_seed_deltas(train, c["variant"], c["reference"])
        raw_deltas.append(d)
        lo, hi = [100 * x for x in c["crossed_bootstrap_95_ci"]]
        rows.append({
            "variant": c["variant"], "reference": c["reference"], "paired_seeds": len(d),
            "mean_delta_pp": float(np.mean(d)), "ci95_low_pp": lo, "ci95_high_pp": hi,
            "positive_seed_count": int(np.sum(d > 0)), "negative_seed_count": int(np.sum(d < 0)),
            "zero_seed_count": int(np.sum(d == 0)),
            "positive_seed_fraction": float(np.mean(d > 0)),
            "exact_signflip_p": exact_signflip_p(d),
            "interval_excludes_zero": bool(lo > 0 or hi < 0),
            "direction": "positive" if np.mean(d) > 0 else "negative",
        })
    adjusted = holm_adjust([x["exact_signflip_p"] for x in rows])
    for row, p in zip(rows, adjusted):
        row["holm_p_16_contrasts"] = p
        row["holm_significant_0_05"] = bool(p < 0.05)
    # Leave-one-out ranges are useful for the prose and do not enter the p-value.
    for row, d in zip(rows, raw_deltas):
        loo = (d.sum() - d) / (len(d) - 1)
        row["leave_one_seed_out_min_pp"] = float(loo.min())
        row["leave_one_seed_out_max_pp"] = float(loo.max())
    path = ANALYSIS / "training_paired_effects.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.9g")
    return path


def episode_matrix(frame: pd.DataFrame, group_key: str, group: str, metric: str = "rescue_ratio") -> np.ndarray:
    data = frame[frame[group_key] == group]
    if metric == "alive_unrescued_ratio" and metric not in data.columns:
        data = data.copy()
        data[metric] = 1.0 - data["rescue_ratio"] - data["death_ratio"]
    pivot = data.pivot(index="seed", columns="episode_seed", values=metric).sort_index().sort_index(axis=1)
    assert not pivot.isna().any().any(), f"Incomplete {group} {metric}"
    return pivot.to_numpy(float)


def supplementary_tables(train: pd.DataFrame, train_ep: pd.DataFrame,
                         inf_ep: pd.DataFrame, registry: dict[str, Any]) -> list[Path]:
    seed_rows = []
    for a, b in registry["contrasts"]:
        for seed, value in enumerate(paired_seed_deltas(train, a, b)):
            seed_rows.append({"variant": a, "reference": b, "seed": seed, "delta_pp": value})
    seeds = ANALYSIS / "training_paired_seed_deltas.csv"
    pd.DataFrame(seed_rows).to_csv(seeds, index=False, float_format="%.10g")
    # These contrasts were added after the protocol and remain explicitly exploratory.
    rows = []
    for a, b in [("A0", "B1"), ("A1", "B1"), ("A3_correct", "A2")]:
        d = episode_matrix(train_ep, "variant", a) - episode_matrix(train_ep, "variant", b)
        lo, hi = crossed_bootstrap(d)
        rows.append({"variant": a, "reference": b, "mean_delta_pp": d.mean()*100,
                     "ci95_low_pp": lo*100, "ci95_high_pp": hi*100,
                     "status": "post-hoc exploratory; excluded from 16-pair Holm family"})
    exploratory = ANALYSIS / "training_exploratory_effects.csv"
    pd.DataFrame(rows).to_csv(exploratory, index=False, float_format="%.10g")
    inference_rows = []
    original = episode_matrix(inf_ep, "condition", "original")
    for c in ["no_attention", "no_distance", "no_peer"]:
        d = episode_matrix(inf_ep, "condition", c) - original
        for seed, value in enumerate(d.mean(axis=1)):
            inference_rows.append({"condition": c, "seed": seed, "delta_pp": value*100,
                                   "equal_rescue_episodes": int(np.sum(np.isclose(d[seed], 0, atol=1e-12, rtol=0)))})
    ipath = ANALYSIS / "inference_paired_seed_deltas.csv"
    pd.DataFrame(inference_rows).to_csv(ipath, index=False, float_format="%.10g")
    aggregate = train.groupby("variant").agg(
        rescue_mean=("mean_rescue_ratio", "mean"), rescue_sd=("mean_rescue_ratio", "std"),
        selected_step_min=("selected_step", "min"), selected_step_median=("selected_step", "median"),
        selected_step_max=("selected_step", "max"), requested_steps=("requested_steps", "first"),
        actual_steps=("actual_steps", "first"), parameter_count=("parameter_count", "first"),
        training_hours_mean=("train_wall_time_s", lambda x: np.mean(x)/3600),
    ).reset_index()
    aggregate["operational_definition"] = aggregate.variant.map(lambda v: registry["variants"][v]["label"])
    apath = ANALYSIS / "training_variant_overview.csv"
    aggregate.to_csv(apath, index=False, float_format="%.10g")
    return [seeds, exploratory, ipath, apath]


def save_fig(fig: plt.Figure, name: str) -> list[Path]:
    out = []
    for ext in ("png", "pdf", "svg"):
        path = FIGURES / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        out.append(path)
    plt.close(fig)
    return out


def fig_training_overview(train: pd.DataFrame, heuristic_value: float) -> list[Path]:
    order = train.groupby("variant")["mean_rescue_ratio"].mean().sort_values().index.tolist()
    means = train.groupby("variant")["mean_rescue_ratio"].mean().reindex(order) * 100
    sd = train.groupby("variant")["mean_rescue_ratio"].std().reindex(order) * 100
    fig, ax = plt.subplots(figsize=(7.2, 5.7))
    y = np.arange(len(order))
    ax.errorbar(means, y, xerr=sd, fmt="none", ecolor="#4d5661", elinewidth=0.9, capsize=2)
    color = [BLUE if v in {"B1", "A1", "A2", "A3_correct", "R2_counter", "R3_observed"} else GRAY for v in order]
    ax.scatter(means, y, c=color, s=28, edgecolor="white", linewidth=.4, zorder=3)
    ax.axvline(heuristic_value * 100, color=ORANGE, ls="--", lw=1.0)
    ax.text(heuristic_value * 100 + .25, .4, f"heuristic {heuristic_value*100:.2f}%", color=ORANGE, fontsize=7)
    ax.set_yticks(y, order)
    ax.set_xlabel("Mean rescue rate (%)")
    ax.set_title("All 19 retrained variants")
    ax.set_xlim(28, 51)
    ax.grid(axis="x")
    fig.text(.01, .01, "Points: mean across 10 model seeds; error bars: across-seed SD (not a paired test).", fontsize=7.3, color="#555")
    fig.tight_layout(rect=(0, .04, 1, 1))
    return save_fig(fig, "training_rescue_overview")


def fig_training_effects(summary: dict[str, Any]) -> list[Path]:
    rows = pd.read_csv(ANALYSIS / "training_paired_effects.csv")
    rows = rows.sort_values("mean_delta_pp").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.25, 6.7))
    y = np.arange(len(rows))
    lo = rows.mean_delta_pp - rows.ci95_low_pp
    hi = rows.ci95_high_pp - rows.mean_delta_pp
    colors = [GREEN if x else GRAY for x in rows.holm_significant_0_05]
    ax.errorbar(rows.mean_delta_pp, y, xerr=np.vstack([lo, hi]), fmt="none", ecolor="#4b5563", elinewidth=.9, capsize=2)
    ax.scatter(rows.mean_delta_pp, y, c=colors, s=30, edgecolor="white", linewidth=.4, zorder=3)
    ax.axvline(0, color=INK, lw=.8)
    labels = [f"{v} − {r}" for v, r in zip(rows.variant, rows.reference)]
    ax.set_yticks(y, labels)
    ax.set_xlabel("Paired rescue-rate difference (percentage points)")
    ax.set_title("Complete predefined retraining contrasts")
    ax.set_xlim(-7, 12)
    for yi, row in rows.iterrows():
        mark = "*" if row.holm_significant_0_05 else ""
        ax.text(1.025, yi, f"{int(row.positive_seed_count)}/10{mark}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.3, color="#4b5563")
    ax.text(1.025, 1.025, "Positive\nseeds", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3)
    fig.text(.02, .025, "95% crossed bootstrap CI. * Holm-adjusted exact sign-flip p < 0.05 (16 predefined pairs).", fontsize=7.2, color="#555")
    fig.subplots_adjust(left=.31, right=.88, bottom=.12, top=.90)
    return save_fig(fig, "training_paired_effects")


def load_lineage() -> list[dict[str, Any]]:
    return json.loads((BASE.parent / "data" / "winning_lineage.json").read_text(encoding="utf-8"))


def build_optimization_mapping(summary: dict[str, Any], inference_phase: dict[str, Any], train: pd.DataFrame) -> list[dict[str, Any]]:
    lineage = {x["trial_id"]: x for x in load_lineage()}
    p = pd.read_csv(ANALYSIS / "training_paired_effects.csv").set_index(["variant", "reference"])
    exploratory = pd.read_csv(ANALYSIS / "training_exploratory_effects.csv").set_index(["variant", "reference"])
    inf = {(x["condition"], x["metric"]): x for x in inference_phase["effects"] if x["reference"] == "original"}
    def pair(name: str) -> str:
        a, b = name.split("-")
        x = p.loc[(a, b)]
        return f"{name}: {x.mean_delta_pp:+.3f} pp [{x.ci95_low_pp:+.3f}, {x.ci95_high_pp:+.3f}]"
    def intervention(condition: str) -> str:
        x = inf[(condition, "rescue_ratio")]
        return f"{condition}: {x['mean_delta']*100:+.3f} pp [{x['ci95'][0]*100:+.3f}, {x['ci95'][1]*100:+.3f}]"
    specs = [
        ("0002", "unit-building attention", "trial_0002", None, "A0-B1 (exploratory bundle: attention + capacity + passivity; not an isolated test)", None, "indirect / bundled"),
        ("0003", "1M steps + cosine LR", "trial_0003", "B1-B0", "long-budget + cosine LR + validation selection", None, "direct compound proxy"),
        ("0012", "attention to logits", "trial_0012", "A1-A0", "A1-A0; A0/A1 are capacity matched", "no_attention", "convergent"),
        ("0029", "distance bias", "trial_0029", "D1-D0", "D1-D0; source diff adds distance path and scalar", "no_distance", "retraining / inference discordance"),
    ]
    rows = []
    hist_ci = read_json(BASE.parent / "data" / "paired_statistics.json")
    for node, change, trial, formal, formal_label, intervention_name, evidence in specs:
        item = lineage[trial]
        key = f"{trial}_vs_{item['parent_trial_id']}" if item["parent_trial_id"] else ""
        old = hist_ci.get(key, {})
        hist_delta = float(item["delta_vs_parent_pp"])
        rows.append({
            "node": node, "historical_change": change, "historical_delta_pp": hist_delta,
            "historical_ci_low_pp": old.get("group_t95_ci", [None, None])[0] * 100 if old else None,
            "historical_ci_high_pp": old.get("group_t95_ci", [None, None])[1] * 100 if old else None,
            "formal_pair": formal or "none", "formal_pair_detail": pair(formal) if formal else formal_label,
            "exploratory_pair": "A0-B1" if node == "0002" else "none",
            "exploratory_delta_pp": float(exploratory.loc[("A0", "B1")].mean_delta_pp) if node == "0002" else None,
            "inference_intervention": intervention(intervention_name) if intervention_name else "none",
            "evidence_level": evidence,
            "historical_commit_subject": item["commit_subject"],
            "interpretation": formal_label,
        })
    return rows


def save_optimization_mapping(mapping: list[dict[str, Any]]) -> Path:
    path = ANALYSIS / "optimization_ablation_mapping.csv"
    pd.DataFrame(mapping).to_csv(path, index=False, float_format="%.9g")
    return path


def fig_optimization_ablation_bridge(mapping: list[dict[str, Any]]) -> list[Path]:
    """Three aligned panels: lineage, retraining pair, and saved-policy intervention."""
    rows = pd.DataFrame(mapping)
    pair = pd.read_csv(ANALYSIS / "training_paired_effects.csv").set_index(["variant", "reference"])
    exploratory = pd.read_csv(ANALYSIS / "training_exploratory_effects.csv").set_index(["variant", "reference"])
    pair_names = ["A0-B1", "B1-B0", "A1-A0", "D1-D0"]
    formal = [exploratory.loc[("A0", "B1")]] + [pair.loc[tuple(x.split("-"))] for x in pair_names[1:]]
    inf = read_json(ANALYSIS / "inference_phase.json")
    ie = {(x["condition"], x["metric"]): x for x in inf["effects"] if x["reference"] == "original"}
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 4.55), sharey=True, gridspec_kw={"wspace": .10})
    y = np.arange(4)
    labels = ["0002\nUnit-building\nattention", "0003\nBudget +\ncosine LR", "0012\nAttention\nto logits", "0029\nDistance bias"]
    # Historical sequential gains (the CI is the historical five-group t interval).
    ax = axes[0]
    vals = rows.historical_delta_pp.to_numpy(float)
    lo = vals - rows.historical_ci_low_pp.to_numpy(float)
    hi = rows.historical_ci_high_pp.to_numpy(float) - vals
    ax.errorbar(vals, y, xerr=np.vstack([lo, hi]), fmt="o", color=ORANGE, ecolor=ORANGE, capsize=2, ms=4)
    ax.axvline(0, color=INK, lw=.7); ax.set_title("(a) Lineage")
    ax.set_xlabel("Sequential gain (pp)"); ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(-7, 18)
    # Formal retraining: positive direction is variant minus reference.
    ax = axes[1]
    vals = np.array([x.mean_delta_pp for x in formal]); low = np.array([x.ci95_low_pp for x in formal]); high = np.array([x.ci95_high_pp for x in formal])
    ax.errorbar(vals, y, xerr=np.vstack([vals-low, high-vals]), fmt="o", color=BLUE, ecolor=BLUE, capsize=2, ms=4)
    ax.axvline(0, color=INK, lw=.7); ax.set_title("(b) Retraining")
    ax.set_xlabel("Variant − reference (pp)"); ax.set_xlim(-7, 18); ax.tick_params(axis="y", labelleft=False)
    for i, name in enumerate(pair_names):
        ax.text(.02, i+.29, name + (" [bundle]" if i == 0 else ""), transform=ax.get_yaxis_transform(), fontsize=7, va="center", color=BLUE)
    # Inference removal: orient as original minus intervention so positive means the module helps.
    ax = axes[2]
    vals = np.array([np.nan, np.nan, -ie[("no_attention", "rescue_ratio")]["mean_delta"]*100, -ie[("no_distance", "rescue_ratio")]["mean_delta"]*100])
    los = np.array([np.nan, np.nan, -ie[("no_attention", "rescue_ratio")]["ci95"][1]*100, -ie[("no_distance", "rescue_ratio")]["ci95"][1]*100])
    his = np.array([np.nan, np.nan, -ie[("no_attention", "rescue_ratio")]["ci95"][0]*100, -ie[("no_distance", "rescue_ratio")]["ci95"][0]*100])
    mask = ~np.isnan(vals)
    ax.errorbar(vals[mask], y[mask], xerr=np.vstack([vals[mask]-los[mask], his[mask]-vals[mask]]), fmt="o", color=GREEN, ecolor=GREEN, capsize=2, ms=4)
    ax.axvline(0, color=INK, lw=.7); ax.set_title("(c) Saved-policy removal")
    ax.set_xlabel("Original − ablated (pp)"); ax.set_xlim(-7, 18); ax.tick_params(axis="y", labelleft=False)
    for i, text in [(0, "No isolated test"), (1, "Not applicable"), (2, "attention skip removed"), (3, "distance bias removed")]:
        if i < 2: ax.text(.08, i, text, transform=ax.get_yaxis_transform(), fontsize=7, color=GRAY)
        else: ax.text(.02, i+.29, text, transform=ax.get_yaxis_transform(), fontsize=7, va="center", color=GREEN)
    axes[0].set_ylim(3.62, -.32)
    fig.text(.02, .015, "Historical: 5-group t CI. Retraining/removal: crossed bootstrap CI. A0−B1 is an exploratory bundled comparison.", fontsize=7, color="#555")
    fig.subplots_adjust(left=.18, right=.99, top=.9, bottom=.19)
    return save_fig(fig, "optimization_ablation_bridge")


def fig_seed_stability(train: pd.DataFrame) -> list[Path]:
    order = train.groupby("variant")["mean_rescue_ratio"].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7.2, 5.7))
    for yi, variant in enumerate(order):
        vals = train[train.variant == variant].sort_values("seed").mean_rescue_ratio.to_numpy() * 100
        ax.scatter(vals, np.full(len(vals), yi) + np.linspace(-.15, .15, len(vals)), s=17, color=BLUE, edgecolor="white", linewidth=.3)
        ax.plot([vals.mean(), vals.mean()], [yi-.22, yi+.22], color=ORANGE, lw=1.6)
    ax.set_yticks(np.arange(len(order)), order); ax.set_xlabel("Rescue rate (%)"); ax.set_title("Seed-level stability")
    ax.set_xlim(28, 53); fig.text(.01, .01, "Dots are individual model seeds; orange mark is their mean.", fontsize=7.2, color="#555")
    fig.tight_layout(rect=(0, .04, 1, 1)); return save_fig(fig, "training_seed_stability")


def fig_complete_summary(train: pd.DataFrame, heuristic_value: float) -> list[Path]:
    means = train.groupby("variant").mean_rescue_ratio.mean().sort_values(ascending=False) * 100
    sd = train.groupby("variant").mean_rescue_ratio.std().reindex(means.index) * 100
    p = pd.read_csv(ANALYSIS / "training_paired_effects.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.25, 10.2), gridspec_kw={"height_ratios": [19, 16]})
    ax = axes[0]; y = np.arange(19)
    ax.errorbar(means, y, xerr=sd, fmt="o", color=BLUE, ecolor=GRAY, capsize=2, ms=3.4)
    ax.axvline(heuristic_value*100, color=ORANGE, ls="--", lw=.9)
    ax.set_yticks(y, means.index); ax.invert_yaxis(); ax.set_xlim(28, 54)
    ax.set_xlabel("Rescue rate (%)"); ax.set_title("(a) All 19 variants: mean ± across-seed SD", loc="left")
    ax.text(.01, .02, f"Dashed line: heuristic {heuristic_value*100:.2f}%", transform=ax.transAxes, fontsize=7, color=ORANGE)
    ax.text(1.01, 1.03, "Mean (%)", transform=ax.transAxes, fontsize=7)
    for i, value in enumerate(means):
        ax.text(1.01, i, f"{value:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax = axes[1]; y = np.arange(16)
    for i, row in p.iterrows():
        color = GREEN if row.holm_significant_0_05 else GRAY
        ax.errorbar(row.mean_delta_pp, i, xerr=[[row.mean_delta_pp-row.ci95_low_pp], [row.ci95_high_pp-row.mean_delta_pp]], fmt="o", color=color, ecolor=GRAY, capsize=2, ms=3.4)
        ax.text(1.01, i, f"{row.mean_delta_pp:+.2f}" + ("*" if row.holm_significant_0_05 else ""), transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.axvline(0, color=INK, lw=.7); ax.set_xlim(-7, 13); ax.set_yticks(y, [f"{r.variant} − {r.reference}" for r in p.itertuples()]); ax.invert_yaxis()
    ax.set_xlabel("Paired rescue-rate difference (pp)"); ax.set_title("(b) All 16 predefined pairs: 95% crossed bootstrap CI", loc="left")
    ax.text(1.01, 1.03, "Delta (pp)", transform=ax.transAxes, fontsize=7)
    fig.subplots_adjust(left=.31, right=.86, top=.96, bottom=.07, hspace=.28)
    fig.text(.02, .018, "10 paired model seeds × 100 shared test scenes. * Holm-adjusted exact seed sign-flip p < 0.05 (16 pairs).", fontsize=7)
    return save_fig(fig, "training_ablation_summary")


def fig_key_seed_effects(train: pd.DataFrame) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.4), sharex=True, sharey=True)
    specs = [("A0", "B1", "0002: bundled proxy (exploratory)"), ("B1", "B0", "0003: training-system proxy"),
             ("A1", "A0", "0012: attention-to-logit path"), ("D1", "D0", "0029: historical distance path")]
    for ax, (a, b, label) in zip(axes.flat, specs):
        d = paired_seed_deltas(train, a, b)
        ax.axhline(0, color=INK, lw=.7)
        ax.plot(np.arange(10), d, color=GRAY, lw=.7, zorder=1)
        ax.scatter(np.arange(10), d, color=BLUE, s=22, edgecolor="white", linewidth=.3, zorder=2)
        ax.axhline(d.mean(), color=ORANGE, lw=1, ls="--")
        ax.set_title(label, fontsize=8.7, loc="left")
        ax.text(.02, .94, f"{a}−{b}: mean {d.mean():+.3f} pp", transform=ax.transAxes, va="top", fontsize=7)
        ax.set_xticks([0, 2, 4, 6, 8, 9]); ax.set_xlim(-.4, 9.4); ax.set_ylim(-15, 17)
    for ax in axes[-1]: ax.set_xlabel("Matched model seed")
    for ax in axes[:, 0]: ax.set_ylabel("Rescue-rate difference (pp)")
    fig.text(.02, .015, "Each dot averages 100 shared scenarios. Orange dashed line: 10-seed mean; connecting lines only identify seed order.", fontsize=7)
    fig.tight_layout(rect=(0, .035, 1, 1))
    return save_fig(fig, "key_optimization_seed_effects")


def fig_inference_effects(inference_phase: dict[str, Any]) -> list[Path]:
    metrics = [("rescue_ratio", "Rescue", 100), ("discovery_ratio", "Discovery", 100),
               ("death_ratio", "Death", 100), ("backlog_final", "Final backlog", 1),
               ("duplicate_excess_rate", "Duplicate excess", 100)]
    conditions = ["no_attention", "no_distance", "no_peer"]
    labels = {"no_attention": "no attn", "no_distance": "no dist", "no_peer": "no peer"}
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 5.25))
    effect = {(x["condition"], x["metric"]): x for x in inference_phase["effects"] if x["reference"] == "original"}
    for ax, (metric, title, scale) in zip(axes.flat, metrics):
        vals = np.array([effect[(c, metric)]["mean_delta"] * scale for c in conditions])
        low = np.array([effect[(c, metric)]["ci95"][0] * scale for c in conditions]); high = np.array([effect[(c, metric)]["ci95"][1] * scale for c in conditions])
        x = np.arange(3); ax.errorbar(x, vals, yerr=[vals-low, high-vals], fmt="o", color=BLUE, ecolor="#4b5563", capsize=2, ms=4)
        ax.axhline(0, color=INK, lw=.7); ax.set_xticks(x, [labels[c] for c in conditions], rotation=35, ha="right"); ax.set_title(title); ax.set_ylabel("delta vs original" + (" (pp)" if scale == 100 else " (people)"))
    axes[-1, -1].axis("off")
    axes[-1, -1].text(.02, .8, "Saved trial_0029 policies\n5 models × 100 shared scenes\n\nNo-attn removes the direct skip;\nfused attention remains active.\n\nPoints: intervention − original\nError bars: 95% crossed CI", transform=axes[-1, -1].transAxes, va="top", fontsize=8)
    fig.text(.01, .01, "Inference intervention intervals are exploratory and unadjusted across metrics.", fontsize=7.2, color="#555")
    fig.tight_layout(rect=(0, .06, 1, 1)); return save_fig(fig, "inference_component_effects")


def fig_inference_tradeoffs(inf: pd.DataFrame, heuristic: pd.DataFrame) -> list[Path]:
    means = inf.groupby("condition").mean(numeric_only=True); h = heuristic.iloc[0]
    conditions = ["heuristic", "original", "no_attention", "no_distance", "no_peer"]
    metrics = [("mean_rescue_ratio", "Rescue rate", 100), ("discovery_ratio", "Discovery rate", 100), ("death_ratio", "Death rate", 100), ("backlog_final", "Final backlog", 1), ("mean_response_time_hours", "Response time (h)", 1), ("mean_travel_distance", "Travel distance (m)", 1)]
    colors = {"heuristic": ORANGE, "original": BLUE, "no_attention": RED, "no_distance": GRAY, "no_peer": GREEN}
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 5.8))
    for ax, (key, title, scale) in zip(axes.flat, metrics):
        vals = [float(h[key])*scale if c == "heuristic" else float(means.loc[c, key])*scale for c in conditions]
        ax.bar(np.arange(5), vals, color=[colors[c] for c in conditions], width=.72); ax.set_title(title); ax.set_xticks(np.arange(5), ["heur", "orig", "no-attn", "no-dist", "no-peer"], rotation=38, ha="right")
        for i, v in enumerate(vals): ax.text(i, v, f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    fig.text(.01, .01, "Descriptive means on the independent 100-scenario evaluation; metrics have different desirable directions.", fontsize=7.2, color="#555")
    fig.tight_layout(rect=(0, .05, 1, 1)); return save_fig(fig, "inference_behavior_tradeoffs")


def fig_training_cost(train: pd.DataFrame) -> list[Path]:
    agg = train.groupby("variant").agg(rescue=("mean_rescue_ratio", "mean"), runtime_h=("train_wall_time_s", lambda x: np.mean(x)/3600)).reset_index()
    agg = agg.sort_values("runtime_h").reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 5.6), sharey=True)
    axes[0].barh(np.arange(19), agg.runtime_h, color=GRAY, height=.65)
    axes[0].set_yticks(np.arange(19), agg.variant); axes[0].set_xlabel("Training wall time (h/model)"); axes[0].set_title("(a) Cost")
    axes[1].scatter(agg.rescue*100, np.arange(19), s=23, color=BLUE)
    axes[1].set_xlabel("Mean rescue rate (%)"); axes[1].set_title("(b) Performance")
    fig.text(.02, .015, "Descriptive means only: machines, budgets, checkpoint selection and parameter counts differ.", fontsize=7.2, color="#555")
    fig.tight_layout(rect=(0, .04, 1, 1)); return save_fig(fig, "training_cost_tradeoff")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256();
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def verify_data(train: pd.DataFrame, train_ep: pd.DataFrame, inf: pd.DataFrame,
                inf_ep: pd.DataFrame, summary: dict[str, Any], phase: dict[str, Any]) -> Path:
    registry = read_json(BASE / "configs" / "variants.json")
    protocol = read_json(BASE / "configs" / "protocol.json")
    expected_scenes = list(range(3000000, 3000100))
    assert len(train) == 190 and train.variant.nunique() == 19 and len(train_ep) == 19000
    assert set(train.variant) == set(registry["variants"])
    assert len(inf) == 20 and len(inf_ep[inf_ep.condition != "heuristic"]) == 2000
    assert len(inf_ep[inf_ep.condition == "heuristic"]) == 100
    assert [tuple(x) for x in registry["contrasts"]] == [(x["variant"], x["reference"]) for x in summary["training_contrasts"]]
    for (_, _), frame in train_ep.groupby(["variant", "seed"]):
        assert sorted(frame.episode_seed.tolist()) == expected_scenes
    for (_, _), frame in inf_ep.groupby(["condition", "seed"]):
        assert sorted(frame.episode_seed.tolist()) == expected_scenes
    for v, data in train.groupby("variant"):
        assert sorted(data.seed.tolist()) == list(range(10))
        assert data.actual_steps.unique().tolist() == ([262144] if v == "B0" else [2000896])
        assert data.requested_steps.unique().tolist() == ([262144] if v == "B0" else [2000000])
        for seed, row in data.set_index("seed").iterrows():
            arr = train_ep[(train_ep.variant == v) & (train_ep.seed == seed)]
            assert np.isclose(arr.rescue_ratio.mean(), row.mean_rescue_ratio, atol=1e-12)
    for row in summary["completed_result_hashes"]:
        assert file_sha256(BASE / row["path"]) == row["sha256"], row["path"]
    # Verify source and protocol against every training result's frozen provenance.
    for path in (BASE / "results" / "train").glob("*/seed_*/result.json"):
        data = read_json(path)
        assert data["source_sha256"] == file_sha256(BASE / registry["variants"][data["variant"]]["source_path"])
        canonical_protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        assert data["protocol_sha256"] == canonical_protocol_hash
    assert file_sha256(BASE / "configs" / "protocol.json") == read_json(BASE / "configs" / "frozen_run_manifest.json")["configs/protocol.json"]
    max_mean_err = 0.; max_ci_err = 0.
    for c in summary["training_contrasts"]:
        d = episode_matrix(train_ep, "variant", c["variant"]) - episode_matrix(train_ep, "variant", c["reference"])
        ci = crossed_bootstrap(d)
        max_mean_err = max(max_mean_err, abs(d.mean()*100-c["mean_delta_pp"]))
        max_ci_err = max(max_ci_err, float(np.max(np.abs(np.asarray(ci)-c["crossed_bootstrap_95_ci"]))))
    assert max_mean_err < 1e-10 and max_ci_err < 1e-10
    for c in ["original", "no_attention", "no_distance", "no_peer"]:
        for metric in phase["means"][c]:
            if metric in inf_ep:
                assert np.isclose(inf_ep[inf_ep.condition == c][metric].mean(), phase["means"][c][metric], atol=1e-10)
    max_inference_ci_err = 0.
    for effect in phase["effects"]:
        metric = effect["metric"]
        a = episode_matrix(inf_ep, "condition", effect["condition"], metric)
        b = episode_matrix(inf_ep, "condition", effect["reference"], metric)
        d = a-b
        assert np.isclose(d.mean(), effect["mean_delta"], atol=1e-10)
        err = float(np.max(np.abs(np.asarray(crossed_bootstrap(d))-effect["ci95"])))
        max_inference_ci_err = max(max_inference_ci_err, err)
        assert err < 1e-8
    distance_delta = episode_matrix(inf_ep, "condition", "no_distance") - episode_matrix(inf_ep, "condition", "original")
    paired = pd.read_csv(ANALYSIS / "training_paired_effects.csv")
    output = {
        "status": "passed", "training_models": 190, "training_episodes": 19000,
        "inference_jobs": 20, "inference_episodes": 2000, "heuristic_episodes": 100,
        "checked_result_sha256_count": len(summary["completed_result_hashes"]),
        "training_source_and_protocol_hashes_verified": True,
        "protocol_hash_rule": "Training results use sha256(json.dumps(protocol, sort_keys=True)); frozen manifest uses raw-file SHA-256. Both verified.",
        "all_shared_scenarios": expected_scenes, "all_training_seeds": list(range(10)),
        "predefined_pairs_count": 16, "bootstrap_seed": 20260920, "bootstrap_replicates": 2000,
        "max_recomputed_delta_discrepancy_pp": max_mean_err,
        "max_recomputed_ci_discrepancy_ratio": max_ci_err,
        "inference_phase_means_reproduced": True,
        "inference_effects_verified": len(phase["effects"]),
        "max_inference_ci_discrepancy_metric_units": max_inference_ci_err,
        "no_distance_equal_rescue_pairs": int(np.sum(np.isclose(distance_delta, 0, atol=1e-12, rtol=0))),
        "holm_surviving_pairs": [f"{r.variant}-{r.reference}" for r in paired[paired.holm_significant_0_05].itertuples()],
        "source_hashes": {str(p.relative_to(BASE)) if p.is_relative_to(BASE) else "../data/"+p.name: file_sha256(p) for p in [ANALYSIS/"summary.json", ANALYSIS/"inference_phase.json", BASE/"configs"/"variants.json", BASE/"configs"/"protocol.json", BASE.parent/"data"/"winning_lineage.json", BASE.parent/"data"/"paired_statistics.json"]},
    }
    path = ANALYSIS / "paper_analysis_validation.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return path


def source_audit() -> Path:
    lines = ["# Source-difference audit of key contrasts", "", "This file compares frozen variant sources without changing their implementations.", "",
             "| Contrast | Audit finding | Attribution boundary |", "| --- | --- | --- |",
             "| A1−A0 | `attn_logit_scale` changes from fixed zero to trainable with initial value 0.1; tensor capacity is matched | Retraining effect of the direct attention-to-logit path |",
             "| D1−D0 | Adds `DIST_MAX_NORM=2000`, a distance cache, `dist_skip_scale=0.5` and a negative-distance logit skip | Effect of the historical distance implementation, including its scalar omitted from the optimizer |",
             "| A0−B1 | Simultaneous changes to the attention family, capacity (256→384), passivity penalty and other details | Post-hoc bundled comparison; does not isolate attention introduced in 0002 |",
             "| B1−B0 | Identical policy network; the runner switches budget, cosine schedule and validation checkpoint selection according to the registry | Combined training-system effect; does not separate steps, learning rate or checkpoint selection |", ""]
    for a, b in [("A1", "A0"), ("D1", "D0")]:
        pa = BASE/"sources"/"variants"/f"{a}.py"; pb = BASE/"sources"/"variants"/f"{b}.py"
        diff = "".join(difflib.unified_diff(pb.read_text().splitlines(keepends=True), pa.read_text().splitlines(keepends=True), fromfile=f"{b}.py", tofile=f"{a}.py"))
        lines += [f"## {a}−{b}", "", f"SHA-256: {b} `{file_sha256(pb)}`; {a} `{file_sha256(pa)}`.", "", "```diff", diff.rstrip(), "```", ""]
    audit = read_json(BASE.parent / "data" / "model_audit.json")
    lines += ["## Distance scale in saved weights", "", f"The historical model audit bounds the pre-peer-coordination distance skip by {audit['maximum_pre_coordination_distance_bias_bound']:.5f}. `dist_skip_scale` remains 0.5 and is omitted from the optimizer. Observations are already normalized to [0,1], then the cache is divided by 2000 again, making the skip very small. This is a plausible explanation for the near-zero inference effect, not proof of the mechanism causing negative retraining effects.", "", "Sources: `../data/model_audit.json`, `sources/variants/`, `configs/variants.json` and `README.md`."]
    path = ANALYSIS / "source_pair_audit.md"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return path


def report_text(train: pd.DataFrame, inf: pd.DataFrame, heuristic: pd.DataFrame, summary: dict[str, Any], inference_phase: dict[str, Any], holdout: dict[str, Any], mapping: list[dict[str, Any]]) -> str:
    t = train.groupby("variant").mean(numeric_only=True).sort_values("mean_rescue_ratio", ascending=False)
    h = float(heuristic.iloc[0].mean_rescue_ratio)
    p = pd.read_csv(ANALYSIS / "training_paired_effects.csv").set_index(["variant", "reference"])
    ex = pd.read_csv(ANALYSIS / "training_exploratory_effects.csv").set_index(["variant", "reference"])
    history = read_json(BASE.parent / "data" / "paired_statistics.json")
    def pair(name: str) -> str:
        a, b = name.split("-"); x = p.loc[(a, b)]
        return f"{x.mean_delta_pp:+.3f} pp, 95% CI [{x.ci95_low_pp:+.3f}, {x.ci95_high_pp:+.3f}], Holm p={x.holm_p_16_contrasts:.4f}"
    lines = [
        "# Algorithm Ablation Study: structural optimization results",
        "",
        "> This report reads completed formal results in `results/`, `analysis/summary.json`, `analysis/inference_phase.json` and historical lineage records. It does not retrain models.",
        "",
        "## Main findings",
        "",
        f"The full matrix contains 19 actual variants × 10 model seeds (190 models), each evaluated on the same 100 new scenarios, plus four inference conditions for five saved models. The highest formal training mean is `{t.index[0]}` at {t.iloc[0].mean_rescue_ratio*100:.2f}%; the heuristic achieves {h*100:.2f}%.",
        "",
        f"The strongest predefined training evidence is B1−B0 ({pair('B1-B0')}) and A1−A0 ({pair('A1-A0')}). Both are positive in all 10 matched model seeds and retain significance at 0.05 under exact sign-flip tests with Holm adjustment across 16 predefined contrasts. They support benefits from the combined training system and the direct attention-to-logit structure beyond seed variation.",
        "",
        f"A1−A0 is a capacity-matched architectural contrast. Removing the attention-to-logit skip from saved models decreases rescue rate by 14.408 pp (95% CI [−16.647, −12.258]) and discovery by 19.400 pp. Thus retraining and inference removal provide directionally consistent attention evidence.",
        "",
        f"The D1−D0 retraining difference is {pair('D1-D0')}. Source differences are concentrated in the distance skip, so the contrast directly examines the historical 0029 implementation. However, saved-policy no_distance changes rescue rate by only −0.002 pp, with identical rescue scores in 499/500 model–scenario episodes. The appropriate conclusion is a negative retraining result alongside near-zero inference dependence of saved policies; the historical +1.62 pp is not a confirmed final benefit of the distance branch.",
        "",
        "## 1. Data and statistical definitions",
        "",
        "| Level | Sample | Estimand |",
        "| --- | ---: | --- |",
        "| Formal training | 19 × 10 = 190 models | Paired differences across 10 model seeds, each averaged over 100 shared scenarios |",
        "| Inference interventions | 5 × 4 = 20 jobs | Five saved models × 100 shared scenarios; dependence of existing weights on modules |",
        "| Heuristic | 100 episodes | Separate diagnostic baseline, not independent training-seed replications |",
        "",
        "Training-pair intervals retain the formal summary's 2000 crossed-bootstrap replicates, independently resampling model seeds and scenarios with random seed 20260920. Two-sided exact sign-flip tests over 10 seed units and Holm adjustment are also applied to the 16 predefined training contrasts. The 1000 episodes are not treated as independent model replications. Rescue rate is the primary endpoint; all differences use percentage points (pp).",
        "",
        "For each matched model seed, first average the difference over 100 scenarios, then enumerate all 2^10=1024 sign assignments and calculate the fraction with an absolute mean at least as large as observed. The exact test assumes sign exchangeability under the null, commonly expressed as symmetry of paired differences, and uses independent model seeds as replications. Its p values condition on these 100 fixed test scenarios. Crossed-bootstrap intervals also reflect scenario variation and therefore have a different estimand. Intervals have no simultaneous-coverage adjustment; asterisks denote Holm-adjusted p<0.05 only. Unadjusted intervals cannot label every contrast significant.",
        "",
        "The 16 comparisons come from frozen `configs/variants.json`. The additional test method was selected after inspecting results, so it is retrospective robustness evidence rather than a preregistered confirmatory test. Added A0−B1, A1−B1 and A3_correct−A2 comparisons are post-hoc exploratory contrasts in `training_exploratory_effects.csv`, outside the frozen comparison family.",
        "",
        "Training seeds are 0–9; initial training-environment seeds are 1000000+100×model_seed+rank; validation seeds are 2000000–2000009; test seeds are 3000000–3000099. B0 actually uses 262144 steps; other models use 2000896. Tests use validation-selected checkpoints, except B0 uses its final model. The map stays fixed: these are new disaster scenarios, not new-map generalization. R1/R2_none reuse A3_correct, H0 reuses R3_observed and O0 reuses D1; aliases add no independent models.",
        "",
        "## 2. All variants and paired references",
        "",
        "`figures/paper_analysis/training_rescue_overview` shows means and across-seed standard deviations for 19 variants. `training_paired_effects` shows all 16 predefined contrasts, 95% crossed-bootstrap intervals, positive-seed counts and Holm markers. Details are in `analysis/training_paired_effects.csv`.",
        "",
        "| Rank | Variant | Mean rescue rate | Across-seed SD | Difference from heuristic |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for i, (v, row) in enumerate(t.iterrows(), 1):
        lines.append(f"| {i} | {v} | {row.mean_rescue_ratio*100:.2f}% | {train[train.variant==v].mean_rescue_ratio.std()*100:.2f} pp | {(row.mean_rescue_ratio-h)*100:+.2f} pp |")
    lines += ["", "### Complete results for all 16 predefined pairs", "", "Positive values favor the left-hand variant over the right-hand reference. All results are retained, including intervals crossing zero, without selecting only high scores.", "", "| Variant − reference | Variant/reference means (%) | Difference and 95% CI (pp) | Positive seeds | Exact p | Holm p |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for (a, b), x in p.iterrows():
        lines.append(f"| {a} − {b} | {t.loc[a].mean_rescue_ratio*100:.3f} / {t.loc[b].mean_rescue_ratio*100:.3f} | {x.mean_delta_pp:+.3f} [{x.ci95_low_pp:+.3f}, {x.ci95_high_pp:+.3f}] | {int(x.positive_seed_count)}/10 | {x.exact_signflip_p:.6f} | {x.holm_p_16_contrasts:.6f} |")
    lines += ["", "`training_ablation_summary` combines absolute performance of all 19 variants and the 16 pairs; `training_paired_effects` provides a standalone forest plot. Absolute-mean error bars are SD; paired bars are CI, and they are not interchangeable. A0 and B1 are both below the heuristic, indicating that fused attention alone or longer training alone does not recover the complete architectural benefit. A1 raises the mean from 35.824% to 45.413%, highlighting how information enters decision logits."]
    lines += ["", "## 3. Relation to the optimization trajectory and lineage gains", "", "Values in `01_optimization_trajectory.png` and `02_lineage_gains.png` come from the historical development lineage and sequential candidate selection. This training matrix instead uses matched retraining under a fixed protocol. Interpret them alongside one another; historical sequential differences are not independent causal estimates from this matrix.", "", "| Node | Historical sequential gain | Corresponding retraining contrast | Saved-model inference contrast | Evidence assessment |", "| --- | ---: | --- | --- | --- |"]
    for r in mapping:
        lines.append(f"| {r['node']} {r['historical_change']} | {r['historical_delta_pp']:+.2f} pp | {r['formal_pair_detail']} | {r['inference_intervention']} | {r['evidence_level']} |")
    lines += [
        "", "### 0002: unit-building attention",
        "Source comparison confirms that 0002 is a real architectural addition. The `QuakeFeatureExtractor` in 0000/B0/B1 flattens and encodes building, unit and distance observations separately, without unit-conditioned building attention. The 0002/0012 family adds building embeddings, unit queries, scaled dot-product attention, softmax context and attention projection. This attention mechanism is therefore absent from the baseline. Historical 0002 improves over 0000 by +1.20 pp, but the current matrix has no strict pair changing only this attention mechanism.",
        f"The closest available comparisons are A0−B1 at {ex.loc[('A0','B1')].mean_delta_pp:+.3f} pp, 95% CI [{ex.loc[('A0','B1')].ci95_low_pp:+.3f}, {ex.loc[('A0','B1')].ci95_high_pp:+.3f}], and A1−B1 at {ex.loc[('A1','B1')].mean_delta_pp:+.3f} pp, 95% CI [{ex.loc[('A1','B1')].ci95_low_pp:+.3f}, {ex.loc[('A1','B1')].ci95_high_pp:+.3f}]. A0−B1 approximates fused attention without direct logits versus flat PPO under the same long budget and checkpoint-selection regime, but also changes capacity (256→384) and passivity penalty. A1−B1 compares the complete attention decision family with flat PPO and additionally includes the later 0012 attention-to-logit skip; its +8.658 pp cannot be attributed to 0002 alone. A0−B0 differs by +3.440 pp, but B0 has only 262,144 steps and no checkpoint selection, adding confounding. The evidence supports 0002 as an architectural introduction without identifying its independent increment; A0−B1 and A1−B1 are approximate support, while A1−A0 is the strict capacity-matched test of 0012 direct logits.",
        "", "### 0003: 1M steps + cosine LR",
        f"B1−B0 is {pair('B1-B0')}, positive in 10/10 seeds, with per-seed gains of +1.92 to +8.62 pp. Leaving out any one seed leaves means of +3.899 to +4.643 pp. This supports the combined longer budget, cosine learning rate and validation checkpoint selection, not separate effects of step count or learning-rate shape. Historical 0003 used a 1M budget with attention, whereas B1 uses 2M-budget flat PPO; this is evidence for a related training regime, not a bitwise reproduction of that node.",
        "", "### 0012: attention to logits",
        f"A1−A0 is {pair('A1-A0')}. Attention capacity is matched; the main difference changes the direct attention scale from fixed zero to a trainable parameter initialized at 0.1. All 10 seeds improve by +3.63 to +13.36 pp, with leave-one-seed-out means of +9.170 to +10.251 pp. Historical 0012 at +8.94 pp and this +9.589 pp are similar in direction and scale, but different training and evaluation protocols cannot be pooled or establish equivalence.",
        "",
        "Inference-time `no_attention` removes only the attention-to-logit skip, retaining fused attention. All five saved models have negative mean rescue differences: overall −14.408 pp, discovery −19.400 pp, death +2.360 pp and final backlog +4.876 people. Travel also decreases by about 2.67 km, consistent with changed discovery and dispatch, but causal mediation was not tracked separately. This does not prove a causal search-chain mechanism. Removal measures post-training dependence; retraining measures benefits of learning the structure, so their numerical effects can differ.",
        "", "### 0029: distance bias",
        f"D1−D0 is {pair('D1-D0')}. Nine of 10 seeds are negative; leave-one-seed-out means remain −3.704 to −2.152 pp. Source differences add a distance cache, scale and negative-distance logit skip, directly testing the historical 0029 implementation. Its historical +1.62 pp lineage gain (five-group t CI [−0.923, +4.163] pp) is not positively reproduced by formal retraining. The unadjusted CI excludes zero and raw exact p=0.021484, but Holm p=0.300781. This is a consistent negative trend and exploratory negative effect, not evidence of equal strength to the two adjusted positive findings.",
        "",
        "The no_distance inference difference is only −0.002 pp, 95% CI [−0.012, 0], with identical rescue scores in 499/500 model–scenario episodes. Historical observations are normalized to [0,1], the cache divides by 2000 again, and the fixed 0.5 scale is omitted from the optimizer; the pre-peer-coordination bias bound is only 0.00025 (see the source audit). This explains a plausible near-zero inference effect. A tiny skip could still alter training trajectories, but these data do not identify the cause of the negative effect or show that distance modeling generally fails. D1_fixed, D2, D3 and O1 are adjacent repair or redesign contrasts; none passes the adjusted test.",
        "",
        "### Evidential strength of the historical figures", "",
        "Historical five-group t intervals for 0002, 0003, 0012 and 0029 are [−4.157,+6.557], [−1.413,+10.013], [+4.853,+13.027] and [−0.923,+4.163] pp. Each historical group combines one model seed with its 20 scenarios, and the lineage underwent candidate selection. Those intervals describe recorded variation without selection adjustment. The 10×100 crossed design improves comparability of model seeds and scenarios. Its main contribution is identifying which historical changes have independent support, rather than validating every historical increase as an effective module.",
        "",
        "The historical initial-to-final improvement is 18.59 pp. The sequential gains at 0003 and 0012 sum to 13.24 pp, approximately 71.2%. This is a descriptive summary of the historical trajectory, not a decomposition of component contributions. Stable B1−B0 and A1−A0 results support material roles of key training and structural decisions, while the limits for 0002/0029 show that not every round can be attributed independently.",
        "", "## 4. Limits of the remaining contrasts",
        f"**Peer suppression (0015):** A2−A1 is {pair('A2-A1')}, without established rescue-rate gains. Inference removal changes rescue rate by +0.160 pp but increases duplicate-excess dispatch by about 1.891 pp, indicating an effect on same-type coordination redundancy. Duplicate-dispatch intervals remain exploratory across multiple metrics.",
        "",
        f"**Additional features (0013/0017):** A3_original−A2 is {pair('A3_original-A2')}, bundling historical context and additional building features without isolating their benefits. Corrected indexing gives A3_correct−A3_original at {pair('A3_correct-A3_original')}; post-hoc A3_correct−A2 is only +0.371 pp, CI [−2.950,+3.570]. Historical indexing errors do not implement the intended features, so higher means cannot validate the intended design. They do not automatically establish hidden-information leakage or systematic score inflation either. Correct additional features include observed discovered counts, damage, reachability and combined scores, not waiting times.",
        "",
        f"**Passivity penalty (0010):** A3_correct−R0 is {pair('A3_correct-R0')}. R0 has SD about 4.96 pp versus 3.49 pp for A3_correct, but variance was not independently tested. This describes stability differences without establishing reduced variance or rescue-rate improvement.",
        "",
        f"**Backlog shaping (0019):** R2_counter−A3_correct is {pair('R2_counter-A3_correct')}. Eight of 10 seeds are positive, but seed 4 contributes +11.68 pp; excluding it leaves a mean of +0.752 pp, showing sensitivity to individual training trajectories. R3_observed−R2_counter is {pair('R3_observed-R2_counter')}, testing a counter-to-observed-count replacement rather than a predefined direct comparison against no backlog shaping. High absolute R2_counter/R3_observed scores do not replace paired component evidence.",
        "",
        f"**Auxiliary heads (historical 0025):** H1_original−R3_observed is {pair('H1_original-R3_observed')}; H1_isolated−H1_original is {pair('H1_isolated-H1_original')}; H2_future−H1_isolated is {pair('H2_future-H1_isolated')}. There is no stable evidence of improved final rescue rate. Future labels supervise completed training trajectories only and are absent from test observations. Intervals crossing zero do not establish equivalence or non-inferiority.",
        "",
        f"**Distance repairs and optimizer:** D1_fixed−D1 is {pair('D1_fixed-D1')}, D2−D1_fixed is {pair('D2-D1_fixed')}, D3−D2 is {pair('D3-D2')}, and O1−D1 is {pair('O1-D1')}. D1_fixed fixes three omitted parameters, D2 removes repeated normalization, D3 learns the distance scale and O1 adds three parameters to the optimizer. Repairs do not automatically improve performance. H/R groups use the corrected-feature implementation context, while D groups retain the historical context; H2 versus D0 is not a single-component contrast.",
        "",
        "## 5. Inference-time behavioral tradeoffs",
        "",
        f"The original saved models achieve rescue rate {inference_phase['means']['original']['rescue_ratio']*100:.2f}%, versus {inference_phase['means']['heuristic']['rescue_ratio']*100:.2f}% for the heuristic, a difference of +{holdout['gain_pp']:.3f} pp (95% CI [{holdout['crossed_bootstrap_95_ci_pp'][0]:.3f}, {holdout['crossed_bootstrap_95_ci_pp'][1]:.3f}] pp). Original has discovery +7.156 pp, final backlog −1.544 people and invalid dispatches −3.09, but response time +1.817 h, travel +4.141 km, death +0.968 pp and road recovery approximately −0.830 pp. Report these as performance and mobility-cost tradeoffs. Response time covers rescued people only, not waiting times of all affected people.",
        "",
        "Keep saved-policy original=48.954% separate from formal retraining D1=44.112%. They share new test scenarios but differ in model-seed counts, model development, checkpoints and training infrastructure; they are not a frozen retraining pair. Historical weights outperforming the heuristic on new scenarios does not establish that the full implementation reliably does so when retrained from scratch; D1 is actually 1.198 pp lower here. Focus conclusions on structures supported by matched training and inference interventions, rather than claiming all final implementation details reproduced positive gains.",
        "",
        "| Condition | Rescue rate | Discovery rate | Death rate | Response time | Final backlog | Duplicate-excess dispatch rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    means = inference_phase["means"]
    for cond in ["heuristic", "original", "no_attention", "no_distance", "no_peer"]:
        x = means[cond]
        lines.append(f"| {cond} | {x['rescue_ratio']*100:.2f}% | {x['discovery_ratio']*100:.2f}% | {x['death_ratio']*100:.2f}% | {x['mean_response_time_hours']:.2f} h | {x['backlog_final']:.2f} | {x['duplicate_excess_rate']*100:.2f}% |")
    lines += ["", "## 6. Strength of evidence for manuscript claims", "", "- **Supported after adjustment:** the B1−B0 training-system combination, the A1−A0 direct attention-to-logit structure, and directionally consistent attention retraining and inference-removal evidence.", "- **Directional but unconfirmed:** negative D1−D0 distance-skip retraining results, backlog shaping, and implementation audits of corrected features.", "- **Behavioral effects rather than primary-task gains:** peer-suppression effects on duplicate dispatches.", "- **Do not claim independent benefits:** historical 0002 gains, the bundled A0/B1 comparison, A3_original indexing errors, or auxiliary-head and distance-repair contrasts with intervals crossing zero.", "", "## 7. Outputs and reproduction", "", "For manuscript presentation, use `training_ablation_summary` for complete results and `optimization_ablation_bridge` for historical alignment, with `key_optimization_seed_effects` for seed stability and `inference_component_effects` for module dependence. `PAPER_RESULTS_AND_CAPTIONS.md` supplies English result text and captions.", "", "All manuscript figures are exported as PNG (600 dpi), PDF and SVG. Fonts, colors, units, error bars and data levels are consistent; PDF embeds TrueType fonts and SVG retains editable text. Figures are approximately double-column width and should be sized to the journal requirements. The tall overview can be supplementary, with standalone forest plots used when main-text space is limited.", "", "From the code package, run `python -B release_tools/run_with_data.py reproduction/ablation/analysis/generate_paper_analysis.py` to rebuild outputs from frozen JSON and per-model records. `paper_analysis_validation.json` checks original result hashes, model/scenario pairing, step counts and training/inference effects; `source_pair_audit.md` records key source differences. No models are retrained and frozen results are not modified.", "", "## 8. Questions the matrix does not answer", "", "The matrix does not isolate the original 0002 attention contribution, separate budget/learning-rate/checkpoint effects, establish equivalence or no effect from non-significance, or test new-map generalization. Retain these limits. The supported claim is that key training and decision structures in the multi-round optimization have repeated-seed and intervention evidence, not that every round of improvement is independently established."]
    return "\n".join(lines) + "\n"


def paper_captions() -> Path:
    text = """# Paper Results and Figure Captions

## Recommended Results Paragraph (English)

The matched ablation study evaluated 19 training variants with 10 model seeds per variant on the same 100 held-out scenarios. The historical 0002 change is a genuine architectural addition: the flat baseline has no unit-conditioned building attention, whereas the 0002/0012 family adds building embeddings, unit queries, scaled dot-product attention and projected contexts. The current matrix does not contain a pure on/off retraining pair for that layer. The closest exploratory comparisons are A0−B1 (−0.931 percentage points, 95% CI [−2.620, 0.693]), which keeps the long training protocol but also changes capacity and passivity shaping, and A1−B1 (+8.658 points, CI [6.521, 10.843]), which additionally includes the later attention-to-logit skip. Therefore the latter cannot be attributed to 0002 alone. Two predefined contrasts showed consistent improvements across all ten seeds: the longer-budget training system (B1 versus B0; +4.371 percentage points, 95% crossed-bootstrap CI [2.805, 6.197]) and the direct attention-to-logit connection (A1 versus capacity-matched A0; +9.589 points, CI [7.357, 11.837]). Both had a two-sided exact seed-level sign-flip p value of 0.001953 and a Holm-adjusted p value of 0.03125 across the 16 predefined rescue-rate contrasts. These checks support material contributions from the training system and the decision-level structural connection, subject to the sign-exchangeability assumption and the fixed evaluation scenarios. They were added as a retrospective robustness analysis rather than a preregistered test. Removing the attention-to-logit skip from five saved policies reduced rescue rate by 14.408 points, providing convergent evidence of policy dependence. In contrast, the historical distance branch did not reproduce its positive sequential gain: D1 versus D0 was negative (−3.108 points, CI [−5.616, −0.809]), with an adjusted p value of 0.300781, while inference-time distance removal was nearly null. Thus, the ablations identify consequential optimization decisions without attributing every historical increase to an effective component.

## Figure 1: Complete Ablation Overview

**Files:** `figures/paper_analysis/training_ablation_summary.{pdf,svg,png}`

Complete algorithm ablation overview. (a) Rescue-rate means for all 19 actual training variants, with error bars showing the sample standard deviation across 10 model seeds. The dashed line is the heuristic mean on the same 100 test scenarios. (b) All 16 predefined variant-minus-reference rescue-rate contrasts, with 95% crossed-bootstrap confidence intervals obtained by independently resampling matched model seeds and shared scenario seeds (2,000 replicates). Positive values favour the variant. An asterisk indicates a two-sided exact seed-level sign-flip test with Holm-adjusted p<0.05 across the 16 contrasts; the intervals themselves are unadjusted. Four reference aliases reuse existing runs and do not add independent observations. B0 trained for 262,144 steps; the other variants trained for 2,000,896 actual steps. CI and SD bars describe different quantities.


## Figure 2: Historical Optimization and Ablation Evidence

**Files:** `figures/paper_analysis/optimization_ablation_bridge.{pdf,svg,png}`

Alignment of four key historical optimization rounds with the controlled evidence. (a) Sequential gains relative to each historical parent, corresponding to the optimization trajectory and lineage-gain figures; error bars are the recorded five-group t intervals. (b) Matched retraining effects: A0−B1 is the closest long-protocol proxy for 0002 but bundles attention with capacity and passivity; A1−B1 shows the full attention family but also includes the later attention-to-logit skip; B1−B0 tests a longer-budget/cosine-learning-rate/checkpoint-selection combination; A1−A0 isolates the capacity-matched direct attention-to-logit path; and D1−D0 tests the historical distance implementation. (c) Saved-policy intervention effects, oriented as original minus ablated so positive values indicate a rescue-rate decrease after removal. Only the attention-to-logit and distance paths have corresponding saved-policy interventions. Panels estimate different quantities under different training and evaluation protocols, and their intervals must not be pooled. The original unit-building attention component has no isolated test in this matrix.


## Figure 3: Paired Model-Seed Effects

**Files:** `figures/paper_analysis/key_optimization_seed_effects.{pdf,svg,png}`

Seed-level paired rescue-rate differences for the four key comparisons. Each point is the variant-minus-reference difference averaged over 100 shared scenarios for one model seed. Connecting lines identify the seed order and do not depict a temporal trajectory. The orange dashed line is the ten-seed mean. B1−B0 and A1−A0 improve in all ten seeds; the historical distance implementation decreases in nine of ten seeds. A0−B1 remains a post-hoc bundled comparison and cannot establish the independent effect of the original attention component.


## Figure 4: Inference Interventions and Behaviour

**Files:** `figures/paper_analysis/inference_component_effects.{pdf,svg,png}`

Behavioural effects of inference-only module removal on five saved trial_0029 policies evaluated on 100 shared scenarios. Points are intervention-minus-original differences; error bars are exploratory, unadjusted 95% crossed-bootstrap intervals. The rescue, discovery, death and duplicate-excess axes use percentage points; final backlog uses people. No-attn removes only the direct attention-to-logit skip and retains attention in the fused features. These effects measure dependence of saved policies and are not effects of retraining the ablated architecture. The duplicate-excess metric counts excess same-type assignments to the same building and excludes cross-type cooperation.


## Supplementary Figures

| Filename | Caption / use |
| --- | --- |
| `training_paired_effects` | Standalone forest plot of all 16 predefined pairs; counts on the right show positive model seeds out of ten. Error bars and asterisks follow Figure 1b. |
| `training_rescue_overview` | Standalone view of all 19 training means ± across-seed SD; the heuristic line is descriptive and does not replace a paired test. |
| `training_seed_stability` | Each dot is an individual trained model seed averaged over 100 scenarios; the orange mark is the ten-seed mean. |
| `inference_behavior_tradeoffs` | Descriptive means for heuristic, original saved policies and three interventions; response time covers rescued individuals only, and travel distance is per unit. |
| `training_cost_tradeoff` | Mean training wall time and rescue rate for all 19 variants. Cost is descriptive because machines, budgets, parameter counts and checkpoint evaluation differ. |

## Production and Statistical Notes

Figures use a restrained colour-blind-friendly palette and explicit zero/reference lines. Each is supplied as a 600-dpi PNG, editable SVG text and vector PDF with embedded TrueType fonts, at approximately double-column width. Use the vector file for manuscript composition and check text size against the selected journal at its final reproduction size. The tall complete overview can be supplementary when the standalone forest plot is preferred in the main text. All figures are rebuilt from the frozen result files by `analysis/generate_paper_analysis.py`; no new model training is performed. The exact sign-flip tests condition on the fixed test scenarios and require sign exchangeability of the paired seed differences. Historical intervals do not correct for adaptive candidate selection. Cross-zero intervals are not equivalence tests, and the data do not establish cross-map generalization.
"""
    path = BASE / "PAPER_RESULTS_AND_CAPTIONS.md"
    path.write_text(text, encoding="utf-8")
    return path


def make_manifest(generated: list[Path]) -> Path:
    descriptions = {
        "analysis": "Frozen summaries, paired statistics, derived tables and the analysis-generation script",
        "configs": "Experimental protocols, variant definitions and run manifests",
        "figures": "Original analysis figures and publication figures",
        "logs": "Execution logs and failure audit logs",
        "results": "Formal training, inference-intervention, heuristic and smoke-test results",
        "sources": "Environment, evaluation and 19 variant implementations",
    }
    lines = ["# Experiment file inventory and directory structure", "", "This inventory is updated by `analysis/generate_paper_analysis.py`; original JSON files and execution logs are audit inputs.", "", "## Top-level structure", "", "| Path | Type | Purpose |", "| --- | --- | --- |"]
    for p in sorted(BASE.iterdir()):
        if p.name.startswith(".") or p.name in {"FILE_LOG.md", "FILE_INDEX.json", "FILE_HISTORY.jsonl"}: continue
        lines.append(f"| `{p.name}{'/' if p.is_dir() else ''}` | {'Directory' if p.is_dir() else 'File'} | {descriptions.get(p.name, 'Supporting experimental materials')} |")
    lines += ["", "## Outputs of this analysis", "", "| Path | Purpose |", "| --- | --- |"]
    for p in sorted(set(generated)):
        if p.exists() and p.is_relative_to(BASE):
            rel = p.relative_to(BASE).as_posix()
            if rel.startswith("figures/paper_analysis/"): use = "Publication figure: 600-dpi PNG and vector PDF/SVG"
            elif rel.endswith(".csv"): use = "Derived model-level or episode-level records"
            elif rel.endswith("REPORT.md"): use = "English results analysis and manuscript interpretation"
            elif rel.endswith(".json"): use = "Analysis index or validation snapshot"
            else: use = "Analysis script or directory documentation"
            lines.append(f"| `{rel}` | {use} |")
    path = BASE / "FILE_MANIFEST.md"; path.write_text("\n".join(lines) + "\n", encoding="utf-8"); return path


def main() -> None:
    train, train_ep = load_training(); inf, inf_ep, heuristic = load_inference()
    summary = read_json(ANALYSIS / "summary.json"); inference_phase = read_json(ANALYSIS / "inference_phase.json"); holdout = read_json(ANALYSIS / "holdout_validation.json")
    generated: list[Path] = save_tables(train, train_ep, inf, inf_ep, heuristic)
    generated.append(save_paired_contrasts(train, summary))
    generated.extend(supplementary_tables(train, train_ep, inf_ep, read_json(BASE / "configs" / "variants.json")))
    generated.append(verify_data(train, train_ep, inf, inf_ep, summary, inference_phase))
    generated.append(source_audit())
    mapping = build_optimization_mapping(summary, inference_phase, train); generated.append(save_optimization_mapping(mapping))
    hv = float(heuristic.iloc[0].mean_rescue_ratio)
    for fig_paths in [fig_training_overview(train, hv), fig_training_effects(summary), fig_seed_stability(train), fig_inference_effects(inference_phase), fig_inference_tradeoffs(inf, heuristic), fig_training_cost(train), fig_optimization_ablation_bridge(mapping), fig_complete_summary(train, hv), fig_key_seed_effects(train)]: generated.extend(fig_paths)
    report_path = BASE / "ANALYSIS_REPORT.md"; report_path.write_text(report_text(train, inf, heuristic, summary, inference_phase, holdout, mapping), encoding="utf-8"); generated.append(report_path)
    generated.append(paper_captions())
    index_path = ANALYSIS / "paper_analysis_index.json"
    index = {"generated_at": "2026-10-05", "training_models": int(len(train)), "training_variants": int(train.variant.nunique()), "inference_models": int(len(inf)), "inference_conditions": sorted(inf.condition.unique().tolist()), "heuristic_episodes": int(len(read_json(BASE / "results" / "heuristic" / "result.json").get("episodes", []))), "optimization_mapping_rows": len(mapping), "paired_contrasts": 16, "holm_correction": "exact sign-flip over 10 model seeds, Holm across 16 predefined rescue-rate pairs", "figure_formats": ["png_600dpi", "pdf_vector", "svg_editable_text"], "artifacts": [p.relative_to(BASE).as_posix() for p in sorted(set(generated) | {index_path, BASE/'FILE_MANIFEST.md', Path(__file__).resolve()})]}
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"); generated.append(index_path)
    manifest = make_manifest(generated); generated.append(manifest); make_manifest(generated)
    print(json.dumps(index, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
