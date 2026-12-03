"""Recompute recorded results; never train, edit the algorithm, or overwrite sources.

Run from any directory: python3 paper/scripts/analyze_trials.py
Requires numpy, matplotlib and mpmath. JSON tables retain numeric values and
source paths; Markdown tables and PNG/SVG figures are generated from those data.
"""
from pathlib import Path
import hashlib
import itertools
import json
import os
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/quake_paper_mpl")
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis"
for folder in ("data", "figures", "evidence/diffs"):
    (OUT / folder).mkdir(parents=True, exist_ok=True)
SOURCES = set()


def read(path):
    path = ROOT / path
    SOURCES.add(path)
    return json.loads(path.read_text())


def dump(name, obj):
    (OUT / "data" / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def comparison_path(tid):
    return ("run/root_current_rl/comparison_full.json" if tid == "trial_0000"
            else f"run/agent_round_{tid[-4:]}/comparison_full.json")


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def paired_stats(a, b):
    """Five paired groups are the inferential unit, not 100 independent models."""
    d = a - b
    group = d.mean(axis=1)
    mean = float(group.mean())
    se = float(group.std(ddof=1) / np.sqrt(len(group)))
    assert len(group) == 5
    t = mean / se if se > 0 else None
    p = float(mp.betainc(2, .5, 0, 4 / (4 + t*t), regularized=True)) if t is not None else None
    permutations = np.array(list(itertools.product([-1, 1], repeat=5)))
    p_exact = float(np.mean(np.abs((permutations * group).mean(axis=1)) >= abs(mean) - 1e-12))
    half = 2.7764451051977987 * se  # two-sided t(.975), df=4
    return {"mean_delta": mean, "mean_delta_pp": 100*mean, "group_deltas": group.tolist(),
            "group_sample_sd": float(group.std(ddof=1)), "group_t95_ci": [mean-half, mean+half],
            "paired_t_df": 4, "paired_t_statistic": t, "paired_t_p_two_sided": p,
            "group_sign_flip_p_two_sided": p_exact,
            "episode_wins": int((d > 1e-9).sum()), "episode_ties": int((np.abs(d) <= 1e-9).sum()),
            "episode_losses": int((d < -1e-9).sum()),
            "scope": "Exploratory, conditional on recorded groups; no selection correction; groups mix model and scenario variation."}


graph = read("agent_logs/optimization_graph.json")
nodes = graph["nodes"]
sota = read("agent_logs/SOTA.json")
heur = read("agent_logs/baseline_heuristic.json")
chain = []
tid = "trial_0029"
while tid:
    chain.append(tid)
    tid = nodes[tid]["parent_trial_id"]
chain.reverse()
h = np.array([heur["per_seed_episode_rescue_ratios"][str(s)] for s in range(5)])
assert h.shape == (5, 20)
arrays, comparisons, rows, episodes, diag_rows = {}, {}, [], [], []
for tid, node in nodes.items():
    comp = read(comparison_path(tid))
    comparisons[tid] = comp
    by_seed = {int(x["seed"]): x for x in comp["rl"]["per_seed"]}
    a = np.array([by_seed[s]["episode_rescue_ratios"] for s in range(5)])
    assert a.shape == (5, 20), tid
    assert np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all(), tid
    assert abs(a.mean() - node["metrics"]["mean_rescue_ratio"]) < 5.1e-5, tid
    assert abs(a.mean(axis=1).std(ddof=0) - node["metrics"]["std_rescue_ratio"]) < 5.1e-5, tid
    assert comp["eval_protocol_hash"] == heur["eval_protocol_hash"], tid
    arrays[tid] = a
    subject = read("policy_index.json")[tid]["commit_subject"]
    parent = node["parent_trial_id"]
    row = {"trial_id": tid, "round": node["round_num"], "parent_trial_id": parent,
           "on_sota_ancestry": tid in chain, "intent": node.get("round_intent"),
           "mean_rescue_ratio": float(a.mean()), "group_population_sd": float(a.mean(1).std(ddof=0)),
           "delta_vs_heuristic_pp": float((a-h).mean()*100),
           "delta_vs_parent_pp": (node["metrics"]["mean_rescue_ratio"]-nodes[parent]["metrics"]["mean_rescue_ratio"])*100 if parent else None,
           "git_commit": node["git_commit"], "commit_subject": subject,
           "source": comparison_path(tid)}
    rows.append(row)
    for s in range(5):
        for ep in range(20):
            episodes.append({"trial_id": tid, "training_seed": s, "episode_seed": s*1000+ep,
                             "episode_index": ep, "rescue_ratio": float(a[s, ep]),
                             "heuristic_rescue_ratio": float(h[s, ep]), "delta_pp": float((a[s, ep]-h[s, ep])*100),
                             "source": row["source"]})
    diag = comp["diagnostics"]["mean"]
    dr = {"trial_id": tid, "source": row["source"],
          "discovery_ratio": diag["discovery_ratio"], "road_restoration_ratio": diag["road_restoration_ratio"],
          "agreement": diag["rl_heuristic_exact_action_agreement_when_assignable"],
          **diag["discovered_rescuable_unrescued_backlog"]}
    dr.update({"noop_"+k: v for k, v in diag["noop_while_assignable_rate_per_type"].items()})
    diag_rows.append(dr)

rows.sort(key=lambda r: r["round"])
lineage = [next(r for r in rows if r["trial_id"] == tid) for tid in chain]
stats = {"trial_0029_vs_heuristic": paired_stats(arrays["trial_0029"], h),
         "trial_0029_vs_trial_0000": paired_stats(arrays["trial_0029"], arrays["trial_0000"])}
for tid in chain[1:]:
    stats[tid+"_vs_"+nodes[tid]["parent_trial_id"]] = paired_stats(arrays[tid], arrays[nodes[tid]["parent_trial_id"]])
fail_path = ROOT / "agent_logs/failed_rounds.jsonl"
SOURCES.add(fail_path)
failures = [json.loads(s) for s in fail_path.read_text().splitlines() if s.strip()]
above = [r for r in rows if r["mean_rescue_ratio"] > h.mean()]
improved = [r for r in rows if r["delta_vs_parent_pp"] is not None and r["delta_vs_parent_pp"] > 1e-9]
summary = {"graph_revision": graph["graph_revision"], "sota": sota, "lineage": chain,
           "successful_nodes_including_root": len(nodes), "successful_optimization_rounds": len(nodes)-1,
           "failed_rounds": len(failures), "rounds_above_heuristic": len(above),
           "rounds_improving_parent": len(improved),
           "failed_status_counts": {s: sum(x["round_status"] == s for x in failures) for s in sorted({x["round_status"] for x in failures})},
           "equal_best_nodes": [r["trial_id"] for r in rows if abs(r["mean_rescue_ratio"]-sota["mean_rescue_ratio"]) < 1e-10],
           "trial_0060_identical_100_episode_scores_to_0029": bool(np.array_equal(arrays["trial_0060"], arrays["trial_0029"])),
           "relative_gain_vs_root_percent": float((arrays["trial_0029"].mean()/arrays["trial_0000"].mean()-1)*100),
           "relative_gain_vs_heuristic_percent": float((arrays["trial_0029"].mean()/h.mean()-1)*100),
           "checks": {"all_50_means_recomputed": True, "all_population_sds_recomputed": True, "protocol_hashes_match": True},
           "inference_warning": "Fixed suite used adaptively across rounds; seed 0 training/evaluation initial seeds overlap; no independent held-out confirmation."}

# Inspect per-seed metadata and final episode outcomes along the winning lineage.
metadata, outcome_rows = [], []
for tid in chain[1:]:
    for s in range(5):
        base = f"run/agent_round_{tid[-4:]}/seed_{s}"
        meta = read(base+"/training_meta.json")
        result = read(base+"/rl_eval_results.json")
        assert result["evaluation_episode_seeds"] == list(range(s*1000, s*1000+20))
        assert np.allclose(result["episode_rescue_ratios"], arrays[tid][s])
        assert result["rl_source_sha256"] == nodes[tid]["rl_code_hash"]
        metadata.append({"trial_id": tid, "seed": s, "requested_timesteps": meta["train_config"]["total_timesteps"],
                         "train_wall_time_s": meta["train_wall_time_s"], "source": base+"/training_meta.json"})
        for ep, em in enumerate(result["episode_metrics"]):
            outcome_rows.append({"trial_id": tid, "seed": s, "episode_seed": s*1000+ep,
                                 **{k: v for k, v in em.items() if isinstance(v, (int, float))},
                                 "source": base+"/rl_eval_results.json"})
outcome_summary = []
for tid in chain[1:]:
    rr = [x for x in outcome_rows if x["trial_id"] == tid]
    keys = ["death_ratio", "discovery_ratio", "mean_response_time_hours", "mean_travel_distance", "invalid_assignments", "road_restoration_ratio"]
    outcome_summary.append({"trial_id": tid, **{k: float(np.mean([x[k] for x in rr])) for k in keys}})

dump("all_trials.json", rows)
dump("winning_lineage.json", lineage)
dump("paired_episode_results.json", episodes)
dump("paired_statistics.json", stats)
dump("diagnostics.json", diag_rows)
dump("training_metadata.json", metadata)
dump("episode_outcomes_lineage.json", outcome_rows)
dump("outcome_summary.json", outcome_summary)
dump("summary.json", summary)
dump("failed_rounds.json", failures)

# Derived evidence for the expanded mechanism analysis in Section 5.
# Heuristic-side diagnostics were not persisted, so do not manufacture them.
diag_by_trial = {x["trial_id"]: x for x in diag_rows}
out_by_trial = {x["trial_id"]: x for x in outcome_summary}
root_diag, sota_diag = diag_by_trial["trial_0000"], diag_by_trial["trial_0029"]
root_out = out_by_trial.get("trial_0000")
sota_out = out_by_trial["trial_0029"]
root_cmp = comparisons["trial_0000"]["diagnostics"]["mean"]
sota_cmp = comparisons["trial_0029"]["diagnostics"]["mean"]
types = ["drone", "search", "rescue", "medical", "clearance"]
type_comparison = []
for typ in types:
    type_comparison.append({
        "unit_type": typ,
        "noop_rate_root": root_diag["noop_" + typ],
        "noop_rate_sota": sota_diag["noop_" + typ],
        "noop_delta_pp": (sota_diag["noop_" + typ] - root_diag["noop_" + typ]) * 100,
        "assignable_steps_root": root_cmp["assignable_unit_steps_per_type"][typ],
        "assignable_steps_sota": sota_cmp["assignable_unit_steps_per_type"][typ],
        "agreement_root": root_cmp["rl_heuristic_exact_action_agreement_when_assignable_by_type"][typ],
        "agreement_sota": sota_cmp["rl_heuristic_exact_action_agreement_when_assignable_by_type"][typ],
        "agreement_delta_pp": (sota_cmp["rl_heuristic_exact_action_agreement_when_assignable_by_type"][typ]
                               - root_cmp["rl_heuristic_exact_action_agreement_when_assignable_by_type"][typ]) * 100,
    })
backlog_root = np.asarray(root_diag["backlog_curve_deciles"], dtype=float)
backlog_sota = np.asarray(sota_diag["backlog_curve_deciles"], dtype=float)
paired = np.asarray(arrays["trial_0029"]) - h
mechanism = {
    "scope_note": "RL diagnostics are recorded for each RL policy while heuristic diagnostics were not persisted. Heuristic comparison therefore uses paired rescue outcomes plus RL-vs-heuristic action agreement, not fabricated heuristic-side backlog or discovery values.",
    "rl_baseline_to_trial_0029": {
        "discovery_ratio_delta_pp": (sota_diag["discovery_ratio"] - root_diag["discovery_ratio"]) * 100,
        "road_restoration_ratio_delta_pp": (sota_diag["road_restoration_ratio"] - root_diag["road_restoration_ratio"]) * 100,
        "mean_backlog_delta": sota_diag["mean_backlog"] - root_diag["mean_backlog"],
        "peak_backlog_delta": sota_diag["peak_backlog"] - root_diag["peak_backlog"],
        "final_backlog_delta": sota_diag["final_backlog_mean"] - root_diag["final_backlog_mean"],
        "backlog_curve_delta": (backlog_sota - backlog_root).tolist(),
        "agreement_delta_pp": (sota_diag["agreement"] - root_diag["agreement"]) * 100,
        "type_comparison": type_comparison,
        "outcome_delta": {
            "death_ratio_delta_pp": (sota_out["death_ratio"] - root_out["death_ratio"]) * 100 if root_out else None,
            "mean_response_time_hours_delta": sota_out["mean_response_time_hours"] - root_out["mean_response_time_hours"] if root_out else None,
            "mean_travel_distance_delta_m": sota_out["mean_travel_distance"] - root_out["mean_travel_distance"] if root_out else None,
            "invalid_assignments_delta": sota_out["invalid_assignments"] - root_out["invalid_assignments"] if root_out else None,
        },
    },
    "trial_0029_vs_heuristic": {
        "paired_group_mean_delta_pp": [float(x * 100) for x in paired.mean(axis=1)],
        "episode_delta_pp_quantiles": {str(q): float(np.quantile(paired * 100, q)) for q in [0, .1, .25, .5, .75, .9, 1]},
        "episode_wins": int((paired > 1e-9).sum()),
        "episode_ties": int((np.abs(paired) <= 1e-9).sum()),
        "episode_losses": int((paired < -1e-9).sum()),
        "positive_margin_mean_pp": float((paired[paired > 1e-9] * 100).mean()),
        "negative_margin_mean_pp": float((paired[paired < -1e-9] * 100).mean()),
        "rl_diagnostic_action_agreement": sota_cmp["rl_heuristic_exact_action_agreement_when_assignable_by_type"],
        "rl_diagnostic_noop_rate": sota_cmp["noop_while_assignable_rate_per_type"],
    },
}
dump("mechanism_comparison.json", mechanism)

tables = ["# Generated data tables\n\nValues are computed from episode records. pp denotes percentage points; SD is the population standard deviation of the five seed-group means (ddof=0). Rebuild this file with scripts/analyze_trials.py.\n",
          "## Winning ancestry chain\n",
          md_table(["Trial", "Parent", "Rescue rate (%)", "Between-group SD (pp)", "Difference from parent (pp)", "Difference from heuristic (pp)"],
                   [[r['trial_id'], r['parent_trial_id'] or '—', f"{r['mean_rescue_ratio']*100:.2f}", f"{r['group_population_sd']*100:.2f}",
                     f"{r['delta_vs_parent_pp']:+.2f}" if r['delta_vs_parent_pp'] is not None else '—', f"{r['delta_vs_heuristic_pp']:+.2f}"] for r in lineage]),
          "\n## Per-seed comparisons\n",
          md_table(["Seed group", "RL baseline (%)", "heuristic (%)", "trial_0027 (%)", "trial_0029 (%)", "0029−heuristic (pp)", "0029−0027 (pp)"],
                   [[s, *[f"{x.mean(1)[s]*100:.2f}" for x in [arrays['trial_0000'], h, arrays['trial_0027'], arrays['trial_0029']]],
                     f"{(arrays['trial_0029']-h).mean(1)[s]*100:+.2f}", f"{(arrays['trial_0029']-arrays['trial_0027']).mean(1)[s]*100:+.2f}"] for s in range(5)]),
          "\n## Paired statistics (exploratory; no adjustment for adaptive selection)\n",
          md_table(["Comparison", "Mean difference (pp)", "Group-mean t 95% CI (pp)", "Two-sided paired t p", "Two-sided group-level sign-flip p", "Episode wins/ties/losses"],
                   [[k, f"{v['mean_delta_pp']:+.2f}", '[%.2f, %.2f]' % tuple(np.array(v['group_t95_ci'])*100),
                     f"{v['paired_t_p_two_sided']:.6g}" if v['paired_t_p_two_sided'] is not None else 'n.a.',
                     f"{v['group_sign_flip_p_two_sided']:.4f}", f"{v['episode_wins']}/{v['episode_ties']}/{v['episode_losses']}"] for k, v in stats.items()]),
          "\n## All successful nodes\n",
          md_table(["Trial", "Parent", "On winning ancestry", "Rescue rate (%)", "Difference from parent (pp)", "Original commit subject"],
                   [[r['trial_id'], r['parent_trial_id'] or '—', 'yes' if r['on_sota_ancestry'] else 'no', f"{r['mean_rescue_ratio']*100:.2f}",
                     f"{r['delta_vs_parent_pp']:+.2f}" if r['delta_vs_parent_pp'] is not None else '—', r['commit_subject'].replace('|', '/') ] for r in rows])]
(OUT / "tables.md").write_text("\n\n".join(tables)+"\n")

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "normal",
    "svg.fonttype": "none",
})
C = {"root": "#667085", "sota": "#007F86", "heur": "#C7711B", "parent": "#7553A6", "blue": "#3167AE"}


def save(fig, name):
    for text in fig.findobj(Text):
        text.set_fontfamily("Times New Roman")
        text.set_fontsize(11)
    for ext in ("png", "svg"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(11.8, 5.2), layout="constrained")
for r in rows:
    p = r["parent_trial_id"]
    if p:
        ax.plot([nodes[p]['round_num'], r['round']], [nodes[p]['metrics']['mean_rescue_ratio']*100, r['mean_rescue_ratio']*100], color="#dce2e8", lw=.8, zorder=1)
ax.scatter([r['round'] for r in rows], [r['mean_rescue_ratio']*100 for r in rows], s=27, c="#aeb7c2", label="Other successful nodes", zorder=2)
ax.plot([r['round'] for r in lineage], [r['mean_rescue_ratio']*100 for r in lineage], "o-", color=C['sota'], label="Ancestry of trial_0029", zorder=3)
ax.axhline(h.mean()*100, color=C['heur'], ls="--", label="Heuristic 44.93%")
ax.scatter([x['round_num'] for x in failures], [-1]*len(failures), marker="x", c="#b94a48", label="Failed rounds (no score)")
for i, offset in [(0,(3,-17)),(3,(-10,-22)),(12,(-32,14)),(13,(0,27)),(29,(-2,16)),(31,(8,0)),(60,(-70,12))]:
    r = next(r for r in rows if r['round'] == i)
    ax.annotate(f"{i:04d}: {r['mean_rescue_ratio']*100:.2f}%", (i, r['mean_rescue_ratio']*100), xytext=offset, textcoords="offset points", fontsize=9)
ax.set(xlabel="Optimization round (edges connect actual parents)", ylabel="Mean rescue ratio (%)", ylim=(-3, 57), title="Recorded optimization graph: 50 successful nodes and 11 failed rounds")
ax.legend(loc="lower left", bbox_to_anchor=(0,.12), frameon=False, ncol=2)
save(fig, "01_optimization_trajectory")

short_labels = ["Unit-building attention", "1M steps + cosine LR", "2M steps + selection", "Passivity penalty", "Attention to logits", "Extra context features*", "Peer-logit suppression", "Extra building features*", "Backlog shaping", "Urgency bias (inactive)*", "Auxiliary heads*", "Prediction bias (inactive)*", "Distance bias (small, fixed)*"]
deltas = [r['delta_vs_parent_pp'] for r in lineage[1:]]
fig, ax = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
y = np.arange(len(deltas))
ax.barh(y, deltas, color=[C['sota'] if r['round'] in [12,29] else C['blue'] for r in lineage[1:]])
for yy, v in zip(y,deltas): ax.text(v+.10, yy, f"+{v:.2f}", va="center")
ax.set_yticks(y, [f"{r['round']:04d}  {lab}" for r,lab in zip(lineage[1:],short_labels)])
ax.invert_yaxis(); ax.set_xlim(0,10.3)
ax.set(xlabel="Observed difference from parent (percentage points)", title="Ancestral gains are sequential comparisons, not independent ablations")
fig.text(.02, -.035, "* Actual implementation differs from design comments; see implementation audit. Retraining and selection can change outcomes.", fontsize=9)
save(fig, "02_lineage_gains")

fig, axs = plt.subplots(1,2, figsize=(11.5,4.7), layout="constrained")
sel = [arrays['trial_0000'], h, arrays['trial_0027'], arrays['trial_0029']]
labels = ['RL baseline\n0000','Heuristic','Parent\n0027','Selected\n0029']
colors = [C['root'], C['heur'], C['parent'], C['sota']]
for i,(a,c) in enumerate(zip(sel,colors)):
    sm = a.mean(1)*100
    axs[0].bar(i, sm.mean(), yerr=sm.std(ddof=0), capsize=5, color=c, alpha=.8, width=.62)
    axs[0].scatter(i+np.linspace(-.16,.16,5), sm, color="#202b38", s=17, zorder=3)
    axs[0].text(i, sm.max()+1.7, f"{sm.mean():.2f}%", ha="center", weight="bold")
axs[0].set(xticks=range(4), xticklabels=labels, ylabel="Rescue ratio (%)", ylim=(0,61), title="Mean, population SD, and five group means")
axs[1].scatter(h.ravel()*100, arrays['trial_0029'].ravel()*100, c=np.repeat(np.arange(5),20), cmap="viridis", s=27, alpha=.75)
axs[1].plot([20,70],[20,70],ls="--",c=C['root'])
axs[1].set(xlabel="Heuristic rescue ratio (%)", ylabel="trial_0029 rescue ratio (%)", xlim=(20,70), ylim=(20,70), title="100 paired episodes: 76 wins, 8 ties, 16 losses")
save(fig,"03_performance_comparison")

fig, axs = plt.subplots(1,2,figsize=(11.5,4.3),layout="constrained")
for ax,ref,title in [(axs[0],h,'Versus heuristic'),(axs[1],arrays['trial_0027'],'Versus parent trial_0027')]:
    d=(arrays['trial_0029']-ref).mean(1)*100
    st=paired_stats(arrays['trial_0029'],ref); ci=np.array(st['group_t95_ci'])*100
    ax.bar(np.arange(5),d,color=[C['sota'] if x>0 else '#c76b61' for x in d])
    for i,v in enumerate(d):ax.text(i,v+(.13 if v>=0 else -.2),f"{v:+.2f}",ha='center',va='bottom' if v>=0 else 'top')
    ax.axhline(0,color='#666',lw=.8);ax.axhline(d.mean(),color=C['heur'],ls='--')
    ax.set(xlabel="Paired group (training seed / scenario set)",ylabel="Mean paired gain (pp)",xticks=range(5),ylim=(-2,6),title=title)
    ax.text(.03,.95,f"Mean {d.mean():+.2f} pp; t 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]\nExploratory; selection not corrected",transform=ax.transAxes,va='top',fontsize=9)
save(fig,'04_paired_group_gains')

dg={x['trial_id']:x for x in diag_rows}
fig,axs=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
for tid,c,label in [('trial_0000',C['root'],'0000'),('trial_0012',C['blue'],'0012'),('trial_0027',C['parent'],'0027'),('trial_0029',C['sota'],'0029')]:
    axs[0].plot(np.arange(5,100,10),dg[tid]['backlog_curve_deciles'],'o-',color=c,label=label,ms=4)
axs[0].set(xlabel='Normalized episode progress (%)',ylabel='Discovered, rescuable, unrescued people',title='Backlog at ten resampled positions');axs[0].legend(frameon=False)
types=['drone','search','rescue','medical','clearance']; x=np.arange(5)
for k,tid in enumerate(['trial_0000','trial_0029']):axs[1].bar(x+(k-.5)*.35,[dg[tid]['noop_'+t]*100 for t in types],width=.35,color=[C['root'],C['sota']][k],label=tid[-4:])
axs[1].set(xticks=x,xticklabels=types,ylabel='Macro-average no-op rate (%)',title='No-op while assignment is legal');axs[1].tick_params(axis='x',rotation=30);axs[1].legend(frameon=False)
for k,tid in enumerate(['trial_0000','trial_0029']):axs[2].bar(np.arange(3)+(k-.5)*.35,[dg[tid][m]*100 for m in ['discovery_ratio','road_restoration_ratio','agreement']],width=.35,color=[C['root'],C['sota']][k],label=tid[-4:])
axs[2].set(xticks=range(3),xticklabels=['Discovery','Road\nrestoration','Action\nagreement'],ylabel='Rate (%)',title='Observed behavioral outcomes');axs[2].legend(frameon=False)
save(fig,'05_behavioral_diagnostics')

# Mechanism view: upstream discovery and downstream queue behavior from the
# recorded RL diagnostics, with the two policies kept on a common scale.
fig, axs = plt.subplots(1, 3, figsize=(14.2, 4.6), layout='constrained')
labels = ['Discovery', 'Road\nrestoration']
root_vals = [root_diag['discovery_ratio'] * 100, root_diag['road_restoration_ratio'] * 100]
sota_vals = [sota_diag['discovery_ratio'] * 100, sota_diag['road_restoration_ratio'] * 100]
for i, (lab, rv, sv) in enumerate(zip(labels, root_vals, sota_vals)):
    axs[0].bar(i - .18, rv, width=.36, color=C['root'], label='RL baseline 0000' if i == 0 else None)
    axs[0].bar(i + .18, sv, width=.36, color=C['sota'], label='trial_0029' if i == 0 else None)
    axs[0].text(i - .18, rv + 1, f'{rv:.2f}', ha='center', fontsize=9)
    axs[0].text(i + .18, sv + 1, f'{sv:.2f}', ha='center', fontsize=9)
axs[0].set(xticks=range(2), xticklabels=labels, ylabel='Rate (%)', ylim=(0, 108), title='Discovery and road endpoints')
axs[0].legend(frameon=False, fontsize=9)
for typ in types:
    x = types.index(typ)
    axs[1].bar(x - .18, root_diag['noop_' + typ] * 100, width=.36, color=C['root'])
    axs[1].bar(x + .18, sota_diag['noop_' + typ] * 100, width=.36, color=C['sota'])
axs[1].set(xticks=range(5), xticklabels=types, ylabel='No-op while assignable (%)', title='Action availability response')
axs[1].tick_params(axis='x', rotation=30)
axs[0].text(0.02, -0.20, f'Final backlog: 0000={root_diag["final_backlog_mean"]:.2f}, 0029={sota_diag["final_backlog_mean"]:.2f} people',
            transform=axs[0].transAxes, fontsize=9)
axs[2].plot(np.arange(5, 100, 10), backlog_root, 'o-', color=C['root'], label='0000')
axs[2].plot(np.arange(5, 100, 10), backlog_sota, 'o-', color=C['sota'], label='0029')
axs[2].fill_between(np.arange(5, 100, 10), backlog_sota, backlog_root, where=backlog_sota < backlog_root,
                    color=C['sota'], alpha=.12, label='0029 lower')
axs[2].set(xlabel='Normalized episode progress (%)', ylabel='Discovered, rescuable, unrescued people',
           title='Queue trajectory')
axs[2].legend(frameon=False)
save(fig, '08_mechanism_comparison')

# Heuristic margin view: every point is one of the 100 paired scenarios.
fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.5), layout='constrained')
d = paired.ravel() * 100
axs[0].hist(d, bins=np.arange(-20.5, 20.6, 2), color=C['sota'], alpha=.82, edgecolor='white')
axs[0].axvline(0, color='#555', lw=.9)
axs[0].axvline(d.mean(), color=C['heur'], ls='--', label=f'Mean {d.mean():+.2f} pp')
axs[0].set(xlabel='trial_0029 minus heuristic rescue ratio (pp)', ylabel='Paired episodes',
           title='Margin distribution: 76 wins, 8 ties, 16 losses')
axs[0].legend(frameon=False)
group_d = paired.mean(axis=1) * 100
axs[1].bar(np.arange(5), group_d, color=[C['sota'] if x > 0 else '#c76b61' for x in group_d])
axs[1].axhline(0, color='#555', lw=.9)
for i, v in enumerate(group_d):
    axs[1].text(i, v + (.12 if v >= 0 else -.12), f'{v:+.2f}', ha='center', va='bottom' if v >= 0 else 'top')
axs[1].set(xticks=range(5), xlabel='Paired group (training seed / scenario set)', ylabel='Mean gain (pp)',
           title='All five paired groups favor trial_0029')
save(fig, '09_heuristic_margin')

# Training curves describe training episodes, not held-out policy quality.
fig,axs=plt.subplots(1,2,figsize=(11.6,4.6),layout='constrained')
for ax,tid in zip(axs,['trial_0027','trial_0029']):
    for s in range(5):
        p=ROOT/f'run/agent_round_{tid[-4:]}/seed_{s}/training_log.csv';SOURCES.add(p)
        a=np.genfromtxt(p,delimiter=',',names=True)
        ratio=a['rescue_ratio']; window=200
        curve=np.convolve(ratio,np.ones(window)/window,mode='valid')*100
        ax.plot(np.arange(window,len(ratio)+1),curve,label=f'Seed {s}',lw=1)
    ax.set(xlabel='Logged training episode index',ylabel='Rescue ratio (%), 200-episode moving mean',title=tid+' training episodes');ax.legend(frameon=False,ncol=3,fontsize=8)
save(fig,'06_training_curves')

fig,ax=plt.subplots(figsize=(13,6));ax.set_xlim(0,13);ax.set_ylim(0,6);ax.axis('off')
def box(x,y,w,h,text,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1',fc=color,ec='#c7d0d9',lw=1))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#526274','lw':1.5})
box(.2,3.4,2.3,1.3,'Normalized observations\n36 buildings, 12 units\nroads, distances, globals','#edf1f5')
box(3.2,3.4,2.8,1.3,'Entity encoders + attention\n384 fused features\n+ 72 auxiliary logits*','#e4f1f0')
box(6.7,3.4,2.1,1.3,'Actor MLP\n[256, 128]\n12 x 37 logits','#e4f1f0')
box(9.5,3.4,3,1.3,'Add biases, peer suppression\nLegal-action masks\nFactorized categorical policy','#e4f1f0')
arrow((2.6,4.05),(3.1,4.05));arrow((6.1,4.05),(6.6,4.05));arrow((8.9,4.05),(9.4,4.05))
box(3.2,1.1,2.8,1.25,'Direct attention logits\nLearned scale: 0.340-0.492\nBypasses fused feature bottleneck','#d7eee7')
box(6.7,1.1,2.1,1.25,'Distance bias\nFixed scale = 0.5\nMagnitude <= 0.00025','#fff0d9')
box(9.5,1.1,3,1.25,'Urgency / prediction biases\nWeights remain 0\nExcluded from PPO optimizer','#f6e4e3')
arrow((4.6,3.3),(4.6,2.45));arrow((6.1,1.75),(9.5,3.3));arrow((7.75,2.45),(10.5,3.3));arrow((11,2.45),(11,3.3))
ax.text(.2,5.45,'trial_0029: architecture verified against code and saved weights',fontsize=15,weight='bold')
ax.text(.2,.35,'* Auxiliary targets are estimated-trapped > 0 and discovered-rescuable > 0; extra context/urgency features have schema mismatches.\nTraining-only shaping: task events, passivity and an approximate backlog counter. No expert imitation loss.',fontsize=10)
save(fig,'07_verified_architecture')

manifest=[]
for p in sorted(SOURCES):
    manifest.append({'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes':p.stat().st_size})
dump('source_manifest.json',manifest)
print(json.dumps(summary,indent=2,ensure_ascii=False))
print('Generated 9 PNG/SVG figure pairs and source-linked JSON/Markdown tables.')
