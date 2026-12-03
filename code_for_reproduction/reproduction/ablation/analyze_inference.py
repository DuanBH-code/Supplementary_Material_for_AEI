"""Analyze the completed 5-model x 100-scenario inference experiment.

This secondary analysis never changes training, checkpoint selection, or protocol.
Run after all 20 inference jobs finish. Inputs and this script are hashed.
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from summarize import HERE, read, write, ci_crossed, table, plt


def main():
    protocol = read(HERE / 'configs/protocol.json')
    conditions = protocol['inference_interventions']
    seeds = protocol['inference_model_seeds']
    paths = [HERE / 'results/heuristic/result.json'] + [
        HERE / f'results/inference/{c}/seed_{s}/result.json'
        for c in conditions for s in seeds]
    missing = [str(p.relative_to(HERE)) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f'Wait for all completed results: {missing}')

    def episodes(p):
        rr = sorted(read(p)['episodes'], key=lambda r: r['episode_seed'])
        assert [r['episode_seed'] for r in rr] == protocol['test_seeds']
        for r in rr:
            r['alive_unrescued_ratio'] = 1 - r['rescue_ratio'] - r['death_ratio']
        return rr

    raw = {'heuristic': [episodes(paths[0])]}
    for c in conditions:
        raw[c] = [episodes(HERE / f'results/inference/{c}/seed_{s}/result.json') for s in seeds]
    metrics = ['rescue_ratio', 'death_ratio', 'alive_unrescued_ratio', 'discovery_ratio',
               'mean_response_time_hours', 'mean_travel_distance', 'backlog_mean',
               'backlog_final', 'duplicate_excess_rate', 'invalid_assignments',
               'road_restoration_ratio']
    arrays = {c: {m: np.array([[r[m] for r in rows] for rows in rr]) for m in metrics}
              for c, rr in raw.items()}
    pairs = [('original', 'heuristic')] + [(c, 'original') for c in conditions if c != 'original']
    effects = []
    for a, b in pairs:
        for m in metrics:
            delta = arrays[a][m] - arrays[b][m]
            effects.append({'condition': a, 'reference': b, 'metric': m,
                            'mean_delta': float(delta.mean()), 'ci95': ci_crossed(delta),
                            'positive_pairs': int((delta > 1e-10).sum()),
                            'equal_pairs': int((abs(delta) <= 1e-10).sum()),
                            'negative_pairs': int((delta < -1e-10).sum())})
    stats = {c: {m: float(a.mean()) for m, a in aa.items()} for c, aa in arrays.items()}
    sources = [{'path': str(p.relative_to(HERE)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in paths + [Path(__file__)]]
    result = {'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'scope': 'Completed inference intervention phase only; retraining remains separate.',
              'models': len(seeds), 'scenarios': len(protocol['test_seeds']),
              'bootstrap_replicates': 2000, 'bootstrap_seed': 20260920,
              'multiplicity': 'Exploratory unadjusted intervals, not confirmatory multiple-testing claims.',
              'means': stats, 'effects': effects, 'sources': sources}
    write(HERE / 'analysis/inference_phase.json', result)

    def effect(a, b, m='rescue_ratio'):
        return next(e for e in effects if (e['condition'], e['reference'], e['metric']) == (a, b, m))

    def ci(e, scale=100):
        return '[%.3f, %.3f]' % tuple(np.array(e['ci95']) * scale)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    ax = axes[0]
    x = arrays['heuristic']['rescue_ratio'][0] * 100
    y = arrays['original']['rescue_ratio'].mean(axis=0) * 100
    ax.scatter(x, y, s=25, alpha=.65, c='#23858b', edgecolors='none')
    lo, hi = min(x.min(), y.min()) - 2, max(x.max(), y.max()) + 2
    ax.plot([lo, hi], [lo, hi], '--', c='#8b9098', linewidth=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel='Heuristic rescue ratio (%)',
           ylabel='Original policy rescue ratio (%)', title='A  New-scenario comparison')
    ax.text(.03, .97, '100 scenarios; policy averaged over 5 models',
            transform=ax.transAxes, va='top', fontsize=8)
    ax = axes[1]
    rows = [('Original vs heuristic', 'original', 'heuristic'),
            ('No distance vs original', 'no_distance', 'original'),
            ('No attention skip vs original', 'no_attention', 'original'),
            ('No peer suppression vs original', 'no_peer', 'original')]
    for i, (label, a, b) in enumerate(rows):
        e = effect(a, b); center = e['mean_delta'] * 100
        lower, upper = np.array(e['ci95']) * 100
        ax.errorbar(center, i, xerr=[[center-lower], [upper-center]], fmt='o',
                    c='#23858b' if i == 0 else '#426db0', capsize=3)
        ax.annotate(f'{center:+.3f}', (center, i), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=9)
    ax.axvline(0, c='#8b9098', ls='--', lw=1)
    ax.set(yticks=range(4), yticklabels=[r[0] for r in rows], ylim=(3.65, -.7),
           xlabel='Paired rescue-rate change (pp)', title='B  Intervention effect and 95% CI')
    ax = axes[2]
    diagnostic = [('Rescued', 'rescue_ratio'), ('Discovered', 'discovery_ratio'),
                  ('Dead', 'death_ratio'), ('Alive, unrescued', 'alive_unrescued_ratio')]
    yy = [effect('original', 'heuristic', m)['mean_delta'] * 100 for _, m in diagnostic]
    ax.barh([d[0] for d in diagnostic], yy, color=['#23858b', '#23858b', '#b87328', '#426db0'])
    for i, v in enumerate(yy):
        ax.text(v + (.18 if v >= 0 else -.18), i, f'{v:+.2f}',
                ha='left' if v >= 0 else 'right', va='center')
    ax.axvline(0, c='#8b9098', lw=1)
    ax.set(xlabel='Original minus heuristic (pp)', title='C  Benefits and tradeoffs',
           xlim=(min(yy)-2, max(yy)+2))
    for ext in ['png', 'svg']:
        fig.savefig(HERE / f'figures/inference_evidence.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)

    o, h = stats['original'], stats['heuristic']
    attention = effect('no_attention', 'original')
    peer = effect('no_peer', 'original')
    distance = effect('no_distance', 'original')
    gain = effect('original', 'heuristic')
    report = ["# Completed inference-intervention phase: results and mechanisms",
              f"Snapshot (UTC): {result['generated_at_utc']}. This report covers all 20 saved-weight inference jobs and the heuristic, totaling 2100 episodes; **it does not imply that the 190 formal retraining jobs are complete**. See [RESULTS.md](RESULTS.md) for retraining results.",
              "## Quantitative results",
              table(["Condition", "Models × new scenarios", "Rescue rate (%)", "Difference from original (pp)", "Paired 95% CI (pp)"],
                    [['heuristic', '1 × 100', f"{h['rescue_ratio']*100:.3f}", '—', '—']] +
                    [[c, '5 × 100', f"{stats[c]['rescue_ratio']*100:.3f}",
                      '0' if c == 'original' else f"{effect(c,'original')['mean_delta']*100:+.3f}",
                      '—' if c == 'original' else ci(effect(c,'original'))] for c in conditions]),
              f"On new scenarios, original exceeds the heuristic by **{gain['mean_delta']*100:.3f} pp**, with a crossed paired-bootstrap 95% CI of **{ci(gain)} pp**. Wins/ties/losses across the 500 model–scenario pairs are {gain['positive_pairs']}/{gain['equal_pairs']}/{gain['negative_pairs']}. They share 100 scenarios and must not be described as 500 independent test scenarios.",
              "## Interpretation of the three interventions",
              f"**Distance bias:** Removal changes rescue rate by only {distance['mean_delta']*100:+.3f} pp, with identical rescue scores in {distance['equal_pairs']}/500 pairs. Direct deployment performance of these weights barely depends on this small distance term. This comparison covers rescue scores, not identical action trajectories, and does not exclude training-time representation changes or side effects of parameters omitted from gradient clipping. The D0/D1/D1_fixed/D2/D3/O1 retraining contrasts distinguish these possibilities.",
              f"**Attention-to-logit:** Setting only the skip scale to zero retains attention in the fused features and changes rescue rate by {attention['mean_delta']*100:+.3f} pp, 95% CI {ci(attention)} pp. This is the clearest evidence of module dependence in the trained policies. Removal shifts input/output distributions at fixed weights, so the loss is not the independent benefit obtainable after retraining. A0/A1 provide the corresponding capacity- and budget-matched training contrast.",
              f"**Peer suppression:** Removing same-type logit suppression changes rescue rate by {peer['mean_delta']*100:+.3f} pp, 95% CI {ci(peer)} pp. Duplicate-excess dispatch rate changes from {o['duplicate_excess_rate']*100:.3f}% to {stats['no_peer']['duplicate_excess_rate']*100:.3f}%. This metric counts excess same-step, same-type assignments to one building, not all resource conflicts. The A1/A2 retraining contrast further tests its learnable net effect.",
              "## Process evidence and costs relative to the heuristic",
              f"Discovery rate is {o['discovery_ratio']*100:.3f}% for original and {h['discovery_ratio']*100:.3f}% for the heuristic, an increase of {(o['discovery_ratio']-h['discovery_ratio'])*100:.3f} pp. Final discovered rescue backlog decreases from {h['backlog_final']:.3f} to {o['backlog_final']:.3f}. These observations support more complete discovery and conversion into final rescues, but are behavioral associations, not proof of causal mediation.",
              f"Death rate is {o['death_ratio']*100:.3f}% versus {h['death_ratio']*100:.3f}%; the final alive-but-unrescued ratio is {o['alive_unrescued_ratio']*100:.3f}% versus {h['alive_unrescued_ratio']*100:.3f}%. Higher rescue rate does not imply lower mortality. Mean response time among rescued people is {o['mean_response_time_hours']:.3f} h versus {h['mean_response_time_hours']:.3f} h, and mean travel per unit is {o['mean_travel_distance']:.1f} m versus {h['mean_travel_distance']:.1f} m. Response time is subject to selection among rescued people and is not the waiting time of everyone.",
              f"Mean observable backlog is {o['backlog_mean']:.3f} versus {h['backlog_mean']:.3f} people. A smaller final backlog does not imply a smaller backlog area over the entire episode. Mean invalid_assignments is {o['invalid_assignments']:.3f} versus {h['invalid_assignments']:.3f}; this counts actual assignment failures in the environment. Action masks alone do not establish zero invalid dispatches.",
              "## Statistical and reproducibility limits",
              "All five models use the same 100 new disaster scenarios. Model and scenario dimensions are independently resampled with replacement while preserving pairing across conditions, using 2000 bootstrap replicates and random seed 20260920. Only five historical training results are available, so intervals are exploratory; multiple metrics and interventions have no multiplicity adjustment. These observations do not modify the frozen retraining matrix, budgets or checkpoint-selection rules.",
              "Historical models participated in development-set selection. This phase therefore tests selected policies on new disaster samples on the same fixed map; it does not establish transfer to new maps, benefits in real earthquakes, or superiority of multi-agent research over a single agent. Rescue scores matched for ten historical compatibility cases, which does not imply bitwise training reproducibility across libraries or machines.",
              "## Suggested manuscript results paragraph",
              f"On 100 previously unused disaster scenarios on the fixed simulation map, the five saved trial_0029 policies achieved a mean rescue ratio of {o['rescue_ratio']*100:.3f}%, compared with {h['rescue_ratio']*100:.3f}% for the heuristic. The paired improvement was {gain['mean_delta']*100:.3f} percentage points (exploratory crossed-bootstrap 95% CI: {ci(gain)}). Setting the direct attention-to-logit scale to zero reduced the rescue ratio by {-attention['mean_delta']*100:.3f} percentage points, whereas removing the historical distance bias changed it by {distance['mean_delta']*100:+.3f} percentage points. These interventions characterize dependence of the saved policies and do not establish the gains obtainable after retraining without each component. The higher rescue ratio was accompanied by improved discovery, but did not imply improvements in every secondary outcome. Budget-matched retraining ablations were initiated separately and are not included in these results.",
              "Per-scenario records are in `results/inference` and `results/heuristic`. Paired diagnostic effects, intervals and input SHA-256 values are in [analysis/inference_phase.json](analysis/inference_phase.json). From the code package, run `python -B release_tools/run_with_data.py reproduction/ablation/analyze_inference.py` to rebuild this report and figure.",
              "![Shared scenarios, paired interventions and process tradeoffs](figures/inference_evidence.png)",
              "Panel A: each point is one scenario, averaged over five historical models. Panel B: paired mean effects and crossed-bootstrap 95% intervals. Panel C: descriptive original-minus-heuristic process differences; a positive value is not automatically better. All differences use percentage points (pp)."]
    (HERE / 'INFERENCE_FINDINGS.md').write_text('\n\n'.join(report) + '\n')
    print(json.dumps({'complete': True, 'effects': [effect(a, b) for a, b in pairs]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
