"""Regenerate honest partial/final results from completed jobs only."""
from pathlib import Path
import hashlib
import json
import os
import time
os.environ.setdefault('MPLCONFIGDIR','/tmp/quake_ablation_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def ci_crossed(delta):
    if delta.shape[0]<3:return None
    rng=np.random.default_rng(20260920);means=[]
    for _ in range(2000):
        a=rng.integers(0,delta.shape[0],delta.shape[0]);b=rng.integers(0,delta.shape[1],delta.shape[1])
        means.append(delta[np.ix_(a,b)].mean())
    return np.quantile(means,[.025,.975]).tolist()


def array(result):return np.array([x['rescue_ratio'] for x in sorted(result['episodes'],key=lambda x:x['episode_seed'])])


def main():
    registry=read(HERE/'configs/variants.json');protocol=read(HERE/'configs/protocol.json')
    heuristic_path=HERE/'results/heuristic/result.json'
    heur=read(heuristic_path) if heuristic_path.exists() else None
    completed=[];training={};inference={}
    for p in sorted((HERE/'results/train').glob('*/seed_*/result.json')):
        d=read(p);training.setdefault(d['variant'],{})[d['seed']]=d
        completed.append({'path':str(p.relative_to(HERE)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    for p in sorted((HERE/'results/inference').glob('*/seed_*/result.json')):
        d=read(p);inference.setdefault(d['intervention'],{})[d['seed']]=d
        completed.append({'path':str(p.relative_to(HERE)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    train_rows=[];inf_rows=[];quant=[]
    for name,c in registry['variants'].items():
        dd=training.get(name,{})
        a=np.array([array(dd[s]) for s in sorted(dd)]) if dd else None
        gain=(a-array(heur)).mean()*100 if dd and heur else None
        train_rows.append([name,f"{len(dd)}/{len(protocol['training_seeds'])}",f'{a.mean()*100:.2f}' if dd else "Pending",
                           f'{gain:+.2f}' if gain is not None else '—',c['label']])
        if dd:
            delta=a-array(heur) if heur else None
            quant.append({'kind':'trained_vs_heuristic','variant':name,'n_models':len(dd),'mean_rescue_ratio':float(a.mean()),
                          'delta':float(delta.mean()) if delta is not None else None,
                          'crossed_bootstrap_95_ci':ci_crossed(delta) if delta is not None else None})
    for name in protocol['inference_interventions']:
        dd=inference.get(name,{})
        if not dd:
            inf_rows.append([name,'0/5',"Pending",'—','—']);continue
        a=np.array([array(dd[s]) for s in sorted(dd)])
        original=inference.get('original',{})
        common=sorted(set(dd)&set(original))
        delta=np.array([array(dd[s])-array(original[s]) for s in common]) if common else None
        gain=float(delta.mean()*100) if common else None
        ci=ci_crossed(delta) if common else None
        inf_rows.append([name,f'{len(dd)}/5',f'{a.mean()*100:.2f}',f'{gain:+.3f}' if gain is not None else '—',
                         '[%.3f, %.3f]' % tuple(np.array(ci)*100) if ci else "Insufficient sample size"])
        quant.append({'kind':'inference_intervention','intervention':name,'n_models':len(dd),'mean_rescue_ratio':float(a.mean()),
                      'paired_models_vs_original':common,'mean_delta':gain/100 if gain is not None else None,
                      'crossed_bootstrap_95_ci':ci,
                      'identical_episode_scores':bool(np.all(np.abs(delta)<1e-9)) if common else None})
    contrasts=[]
    for a,b in registry['contrasts']:
        common=sorted(set(training.get(a,{}))&set(training.get(b,{})))
        if not common:continue
        delta=np.array([array(training[a][s])-array(training[b][s]) for s in common])
        contrasts.append({'variant':a,'reference':b,'paired_seeds':common,'mean_delta_pp':float(delta.mean()*100),
                          'crossed_bootstrap_95_ci':ci_crossed(delta)})
    diagnostic_rows=[]
    for label,dd in [('heuristic',{0:heur} if heur else {})]+list(inference.items()):
        if not dd:continue
        rr=[r for d in dd.values() for r in d['episodes']]
        metrics=['death_ratio','discovery_ratio','mean_response_time_hours','mean_travel_distance',
                 'backlog_mean','backlog_final','duplicate_excess_rate','invalid_assignments']
        d={'condition':label,'models':len(dd),'episodes':len(rr)}
        d.update({k:float(np.mean([r[k] for r in rr])) for k in metrics})
        diagnostic_rows.append(d)
    ntrain=sum(map(len,training.values()));ninf=sum(map(len,inference.values()))
    total=len(registry['variants'])*len(protocol['training_seeds'])
    status={'updated_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'training_completed':ntrain,'training_planned':total,'inference_completed':ninf,'inference_planned':20,
            'heuristic_complete':heur is not None,'all_complete':ntrain==total and ninf==20 and heur is not None}
    write(HERE/'analysis/summary.json',{'status':status,'comparisons':quant,'training_contrasts':contrasts,
          'inference_diagnostics':diagnostic_rows,'completed_result_hashes':completed})
    report=["# Algorithm ablation results (automatically updated)",
            f"Updated (UTC): {status['updated_at_utc']}. Formal retraining completed: **{ntrain}/{total}**; saved-weight inference interventions completed: **{ninf}/20**.",
            "**The complete experiment has finished.**" if status['all_complete'] else "**The experiment is still running. Only completed jobs are summarized below. Pending jobs are not treated as zero scores, and smoke tests are not used as evidence of algorithm performance.**",
            "## Independent test set and statistical definitions",
            f"Each model uses the same {len(protocol['test_seeds'])} scenarios, with seeds {protocol['test_seeds'][0]}–{protocol['test_seeds'][-1]}. Training initialization, validation and test seeds are disjoint. The map and environment retain their historical fixed versions.",
            "Intervals use 2,000 crossed paired bootstrap replicates over model seeds and scenario seeds, resampling the two dimensions independently with random seed 20260920. No interval is reported with fewer than three models. Small-sample intervals are exploratory, and multiple comparisons have not been adjusted for significance.",
            f"Heuristic rescue rate on the new test set: **{heur['mean_rescue_ratio']*100:.2f}%**." if heur else "The heuristic evaluation on the new test set is pending.",
            "## Inference interventions on saved models",
            "This experiment changes inference modules in copies of the saved trial_0029 weights without retraining. It measures dependence of the current models, rather than an ablation trained from scratch.",
            table(["Intervention","Completed models","Rescue rate (%)","Difference from seed-matched original (pp)","Paired crossed-bootstrap 95% CI (pp)"],inf_rows),
            "### Process diagnostics on the new test set (completed jobs only)",
            table(["Condition","Episodes","Death rate (%)","Discovery rate (%)","Response time of rescued people (h)","Travel per unit (m)","Mean rescue backlog (people)","Final rescue backlog (people)","Duplicate-excess dispatch rate (%)"],
                  [[r['condition'],r['episodes'],f"{r['death_ratio']*100:.2f}",f"{r['discovery_ratio']*100:.2f}",
                    f"{r['mean_response_time_hours']:.2f}",f"{r['mean_travel_distance']:.1f}",f"{r['backlog_mean']:.2f}",
                    f"{r['backlog_final']:.2f}",f"{r['duplicate_excess_rate']*100:.2f}"] for r in diagnostic_rows]),
            "The duplicate-excess dispatch rate counts excess assignments of same-type units to the same building in the same step, divided by all non-no-op dispatches, then averaged across episodes. Cross-type cooperation is not counted as duplication. Response time includes only people ultimately rescued; it is not the survival time of all people.",
            "## Formal retraining matrix",
            "B0 is the predefined historical-budget reference with 262144 steps, a fixed learning rate and the final checkpoint. Other groups use the long protocol budget, a cosine learning-rate schedule and validation-based checkpoint selection every 50k steps. The new protocol records algorithm randomness and differences in floating-point libraries and historical environment versions.",
            table(["Variant","Completed seeds","Rescue rate (%)","Difference from heuristic (pp)","Implementation"],train_rows),
            "## Training contrasts using completed paired seeds",
            table(["Comparison","Paired models","Mean difference (pp)","Crossed-bootstrap 95% CI (pp)"],
                  [[r['variant']+' − '+r['reference'],len(r['paired_seeds']),f"{r['mean_delta_pp']:+.3f}",
                    '[%.3f, %.3f]'%tuple(np.array(r['crossed_bootstrap_95_ci'])*100) if r['crossed_bootstrap_95_ci'] else "Insufficient sample size"] for r in contrasts]),
            "R1 and R2_none reuse A3_correct; H0 reuses R3_observed; O0 reuses D1. These aliases are not additional independent replications.",
            "## Interpretation rules",
            "1. Prioritize predefined matched contrasts. Differences across architectures and budgets cannot be attributed to one module alone.\n2. Scores of original on new scenarios may differ from the historical 48.51%; do not combine different evaluation sets.\n3. Final results include per-scenario rescue and death rates, response time, travel distance, true backlog, same-type duplicate dispatches and no-op counts.\n4. Near-zero effects of distance removal establish weak inference dependence of old models only; historical training side effects remain possible.\n5. This experiment does not establish generalization to new maps or superiority of the research-agent system over a single agent."]
    if ninf:
        original=inference.get('original',{})
        if original and heur:
            a=np.array([array(original[s]) for s in sorted(original)])
            report += ["## Results currently available",f"Evaluation of {len(original)} original-weight models on the new test set is complete: mean {a.mean()*100:.2f}%, difference from heuristic {(a-array(heur)).mean()*100:+.2f} pp. Model counts match the table above; final interpretation should use all five completed models."]
        for q in quant:
            if q['kind']=='inference_intervention' and q['intervention']!='original' and q['paired_models_vs_original']:
                report.append(f"- `{q['intervention']}`: {len(q['paired_models_vs_original'])} paired models, difference from original weights {q['mean_delta']*100:+.3f} pp. Identical per-scenario rescue scores: {q['identical_episode_scores']}.")
    (HERE/'RESULTS.md').write_text('\n\n'.join(report)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    if ninf:
        labels=[];vals=[];dots=[]
        for name in protocol['inference_interventions']:
            dd=inference.get(name,{})
            if dd:
                mm=[array(dd[s]).mean()*100 for s in sorted(dd)]
                labels.append(name);vals.append(np.mean(mm));dots.append(mm)
        fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');ax.bar(labels,vals,color='#23858b')
        for i,mm in enumerate(dots):ax.scatter(i+np.linspace(-.12,.12,len(mm)),mm,c='#273447',s=22,zorder=3);ax.text(i,max(mm)+1,f'{vals[i]:.2f}%',ha='center')
        if heur:ax.axhline(heur['mean_rescue_ratio']*100,color='#b87328',ls='--',label=f"Heuristic {heur['mean_rescue_ratio']*100:.2f}%");ax.legend(frameon=False)
        ax.set(ylabel='Mean rescue ratio (%)',ylim=(0,65),title=f'Saved-policy inference interventions ({ninf}/20 jobs complete)')
        for ext in ['png','svg']:fig.savefig(HERE/f'figures/inference_interventions.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    if ntrain:
        names=[n for n in registry['variants'] if n in training];values=[np.mean([d['mean_rescue_ratio'] for d in training[n].values()])*100 for n in names]
        fig,ax=plt.subplots(figsize=(max(8,len(names)*.55),4.8),layout='constrained');ax.bar(names,values,color='#426db0');ax.tick_params(axis='x',rotation=55)
        if heur:ax.axhline(heur['mean_rescue_ratio']*100,color='#b87328',ls='--')
        ax.set(ylabel='Rescue ratio (%)',title=f'Retraining results ({ntrain}/{total} jobs complete)')
        for ext in ['png','svg']:fig.savefig(HERE/f'figures/retraining.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    print(json.dumps(status),flush=True)


if __name__=='__main__':main()
