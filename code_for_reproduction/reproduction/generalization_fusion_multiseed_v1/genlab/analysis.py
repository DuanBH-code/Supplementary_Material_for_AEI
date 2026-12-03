"""Aggregate only verified complete formal jobs; never silently choose duplicates."""
from .common import ROOT, protocol, read, write, identity
import time
import numpy as np
from .jobs import verify_task


def crossed(delta):
    if delta.shape[0]<3:return None
    rng=np.random.default_rng(protocol()['statistical_seed']);draws=[]
    for _ in range(protocol()['statistical_bootstrap_replicates']):
        i=rng.integers(0,delta.shape[0],delta.shape[0]);j=rng.integers(0,delta.shape[1],delta.shape[1])
        draws.append(float(delta[np.ix_(i,j)].mean()))
    return np.quantile(draws,[.025,.975]).tolist()


def summarize():
    base=ROOT/'outputs'/protocol()['version'];out=base/'summary';out.mkdir(parents=True,exist_ok=True)
    candidates={};trainings={};excluded=[]
    for meta in sorted(base.glob('*/run.json')):
        m=read(meta)
        if m['purpose']!='formal':continue
        if m['identity']!=identity():
            excluded.append({'run':meta.parent.name,'reason':'Different code/protocol identity'});continue
        for marker in sorted((meta.parent/'tasks').glob('*/DONE.json')):
            verify_task(marker.parent);task=read(marker)['task']
            if task['kind']=='train':
                key=(task['group'],task['seed']);trainings.setdefault(key,[]).append(str(marker.relative_to(ROOT)))
            if task['kind']!='eval':continue
            d=read(marker.parent/'result.json');key=(d['group'],d['seed'],d['cell']['id'])
            candidates.setdefault(key,[]).append((meta.parent.name,d))
    conflicts=[{'group':k[0],'seed':k[1],'cell':k[2],'runs':[r for r,_ in v]} for k,v in candidates.items() if len(v)>1]
    # A duplicate training identity invalidates both corresponding evaluation trajectories.
    duplicate_train={k for k,v in trainings.items() if len(v)>1}
    valid={k:v[0][1] for k,v in candidates.items() if len(v)==1 and (k[0],k[1]) not in duplicate_train}
    comparisons=[];means=[]
    for cell in protocol()['test_cells']:
        c=cell['id']
        for group in ['G0','G1','G2','G3','H0','H1']:
            dd={s:d for (g,s,cc),d in valid.items() if g==group and cc==c}
            if dd:
                episodes=[r for d in dd.values() for r in d['episodes']]
                metrics=['death_ratio','discovery_ratio','mean_response_time_hours','mean_travel_distance',
                         'backlog_mean','backlog_final','duplicate_excess_rate','invalid_assignments',
                         'inference_ms_p50','inference_ms_p95','travel_m_per_rescued']
                diagnostics={key:float(np.mean([r[key] for r in episodes if r.get(key) is not None]))
                             if any(r.get(key) is not None for r in episodes) else None for key in metrics}
                means.append({'cell':c,'group':group,'models':len(dd),'seed_means':{str(s):d['mean_rescue_ratio'] for s,d in dd.items()},
                              'mean_rescue_ratio':float(np.mean([d['mean_rescue_ratio'] for d in dd.values()])),
                              'diagnostics_episode_means':diagnostics})
        def array(d):return np.array([r['rescue_ratio'] for r in d['episodes']])
        for group,reference in [('G2','G1'),('G2','G3')]+[(g,h) for g in ['G0','G1','G2','G3'] for h in ['H0','H1']]:
            seeds=sorted(s for g,s,cc in valid if g==group and cc==c and
                         (reference,0 if reference.startswith('H') else s,c) in valid)
            if not seeds:continue
            delta=np.stack([array(valid[(group,s,c)])-array(valid[(reference,0 if reference.startswith('H') else s,c)]) for s in seeds])
            comparisons.append({'cell':c,'group':group,'reference':reference,'paired_seeds':seeds,
                                'mean_delta_pp':float(delta.mean()*100),'bootstrap95_pp':None if len(seeds)<3 else [x*100 for x in crossed(delta)]})
    result={'updated_at':time.time(),'identity':identity(),'completed_unique_trainings':sum(len(v)==1 for v in trainings.values()),
            'planned_new_trainings':30,'valid_evaluation_jobs':len(valid),'means':means,'comparisons':comparisons,
            'duplicate_evaluations':conflicts,'duplicate_trainings':[{'group':g,'seed':s,'files':trainings[(g,s)]} for g,s in duplicate_train],
            'excluded_runs':excluded,'note':'All intervals exploratory and unadjusted. Missing cells remain missing.'}
    write(out/'summary.json',result)
    lines=["# Generalization results: completed formal jobs only",f"Completed unique trainings: {result['completed_unique_trainings']}/30; complete usable evaluation jobs: {len(valid)}.",
           "Pilot and check runs are excluded. Duplicate training seeds and duplicate evaluation jobs are flagged as conflicts and excluded from statistics; runs are never selected by score.",
           "| Condition | Method | Models | Rescue rate (%) |",'| --- | --- | --- | --- |']
    lines += [f"| {m['cell']} | {m['group']} | {m['models']} | {m['mean_rescue_ratio']*100:.3f} |" for m in means]
    lines += ['', "| Condition | Paired comparison | Models | Difference (pp) | 95% CI (pp) |",'| --- | --- | --- | --- | --- |']
    lines += [f"| {d['cell']} | {d['group']} − {d['reference']} | {len(d['paired_seeds'])} | {d['mean_delta_pp']:+.3f} | {d['bootstrap95_pp'] or 'Fewer than 3 models'} |" for d in comparisons]
    lines += ['',f"Duplicate evaluation conflicts: {len(conflicts)}; duplicate training conflicts: {len(duplicate_train)}; excluded runs with mismatched versions: {len(excluded)}. See summary.json.",
              "G0 contains five saved historical models and is available only for T0; G1/G2/G3 are newly trained models for this experiment. H1 selects its rules using validation data only. These experiments vary scale and resource mix on a fixed map; they do not test new maps."]
    (out/'RESULTS.md').write_text('\n\n'.join(lines),encoding='utf-8')
    if means:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(11,5),layout='constrained');cells=[c['id'] for c in protocol()['test_cells']]
        for group in ['G0','G1','G2','G3','H0','H1']:
            lookup={m['cell']:m['mean_rescue_ratio']*100 for m in means if m['group']==group}
            if lookup:ax.plot(cells,[lookup.get(c,np.nan) for c in cells],marker='o',label=group)
        ax.set(ylabel='Rescue ratio (%)',xlabel='Test condition',title='Generalization — completed jobs only');ax.legend()
        for ext in ['png','svg']:fig.savefig(out/f'generalization.{ext}',dpi=200)
        plt.close(fig)
    print(f'Saved {out / "RESULTS.md"}; unique training {result["completed_unique_trainings"]}/30')
    return result
