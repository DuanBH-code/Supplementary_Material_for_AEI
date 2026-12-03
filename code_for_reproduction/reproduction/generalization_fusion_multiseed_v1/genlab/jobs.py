"""Individual resumable jobs and dependency plans."""
from .common import ROOT, protocol, read, write, identity, sha
from pathlib import Path, PurePosixPath
import time
import numpy as np
from .evaluation import evaluate, heuristic, historical, network_predictor, test_seeds
from .policy import load_network
from .training import train


def task_id(kind,group,seed,cell=None):
    return f'{kind}__{group}__s{seed:02d}' + (f'__{cell}' if cell else '')


def plan(groups,seeds,pilot=False,baselines=False):
    tasks=[];cells=protocol()['test_cells']
    for seed in seeds:
        for group in groups:
            tid=task_id('train',group,seed)
            tasks.append({'id':tid,'kind':'train','group':group,'seed':seed,'depends':[],'pilot':pilot})
            for index,cell in enumerate(cells):
                tasks.append({'id':task_id('eval',group,seed,cell['id']),'kind':'eval','group':group,
                              'seed':seed,'cell_index':index,'depends':[tid],'pilot':pilot})
    if baselines:
        tasks.append({'id':'tune__H1','kind':'tune','group':'H1','seed':-1,'depends':[],'pilot':pilot})
        for group in ['H0','H1']:
            for index,cell in enumerate(cells):
                tasks.append({'id':task_id('eval',group,0,cell['id']),'kind':'eval','group':group,'seed':0,
                              'cell_index':index,'depends':['tune__H1'] if group=='H1' else [],'pilot':pilot})
        for seed in range(5):
            tasks.append({'id':task_id('eval','G0',seed,'T0'),'kind':'eval','group':'G0','seed':seed,
                          'cell_index':0,'depends':[],'pilot':pilot})
    return tasks


def tune(run,out,pilot):
    p=protocol();rows=[]
    for i,weights in enumerate(p['heuristic_grid']):
        means=[]
        for c,cell in enumerate(p['groups']['G2']['training_cells']):
            seeds=[p['tuning_seed_base']+c*1000+k for k in range(1 if pilot else p['tuning_episodes_per_cell'])]
            rr=evaluate(lambda raw,mask:heuristic(raw,mask,weights),cell,seeds,out/f'candidate_{i:02d}_{cell["id"]}.json',measure=False)
            means.append(float(np.mean([r['rescue_ratio'] for r in rr])))
        rows.append({'candidate':i,'weights':weights,'mean_cell_score':float(np.mean(means)),'cell_scores':means})
        write(out/'tuning_progress.json',{'candidates':rows})
    best=max(rows,key=lambda r:r['mean_cell_score'])
    write(out/'selection.json',{'weights':best['weights'],'candidate':best['candidate'],'all_candidates':rows,
                              'selection':'Validation-only mean over nine cells; first candidate wins ties.'})


def work(run,task):
    out=run/'tasks'/task['id'];out.mkdir(parents=True,exist_ok=True);start=time.time()
    if (out/'DONE.json').exists():return
    write(out/'task.json',task)
    if task['kind']=='train':
        train(out,task['group'],task['seed'],task['pilot'])
    elif task['kind']=='tune':
        tune(run,out,task['pilot'])
    else:
        group=task['group'];index=task['cell_index'];cell=protocol()['test_cells'][index]
        selected_hash=None
        if group in ['G1','G2','G3']:
            training=run/'tasks'/task_id('train',group,task['seed'])
            checkpoint=training/'selected_network.pt';meta=read(training/'complete.json')
            if sha(checkpoint)!=meta['checkpoint_hashes']['selected_network.pt']:raise ValueError('Checkpoint hash mismatch')
            network,_=load_network(checkpoint);predict=network_predictor(network);selected_hash=sha(checkpoint)
        elif group=='G0':
            predict=historical(task['seed']);selected_hash=sha(ROOT/f'models/g0/seed_{task["seed"]}_final_model.zip')
        elif group=='H1':
            tune_path=run/'tasks/tune__H1/selection.json';weights=read(tune_path)['weights']
            selected_hash=sha(tune_path);predict=lambda raw,mask:heuristic(raw,mask,weights)
        else:predict=lambda raw,mask:heuristic(raw,mask)
        rows=evaluate(predict,cell,test_seeds(index,task['pilot']),out/'episodes.json')
        write(out/'result.json',{'kind':'evaluation','group':group,'seed':task['seed'],'cell':cell,'pilot':task['pilot'],
            'identity':identity(),'checkpoint_sha256':selected_hash,'mean_rescue_ratio':float(np.mean([r['rescue_ratio'] for r in rows])),
            'episodes':rows,'wall_time_this_attempt_s':time.time()-start})
    # Completion marker written last; only these immutable files may be exported.
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and 'interrupted' not in p.parts}
    write(out/'DONE.json',{'task':task,'identity':identity(),'completed_at':time.time(),'files':files})


def verify_task(directory):
    directory=Path(directory);m=read(directory/'DONE.json')
    if m['identity']!=identity():raise ValueError(f'Different experiment: {directory}')
    for name,digest in m['files'].items():
        part=PurePosixPath(name)
        if part.is_absolute() or '..' in part.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe task manifest path')
        if sha(directory/name)!=digest:raise ValueError(f'Completed file changed: {directory/name}')
    task=m['task']
    if task['id']!=directory.name:raise ValueError('Task directory identity mismatch')
    if task['kind']=='train':
        d=read(directory/'complete.json');p=protocol();budget=2048 if task['pilot'] else p['training']['steps']
        rollout=128 if task['pilot'] else p['training']['n_envs']*p['training']['n_steps']
        if d['requested_steps']!=budget or d['actual_steps']!=((budget+rollout-1)//rollout)*rollout:
            raise ValueError('Wrong training budget')
        if (d['group'],d['seed'],d['identity'])!=(task['group'],task['seed'],identity()):raise ValueError('Wrong training identity')
    if task['kind']=='eval':
        d=read(directory/'result.json');expected=test_seeds(task['cell_index'],task['pilot'])
        if (d['group'],d['seed'],d['identity'],d['cell'])!=(task['group'],task['seed'],identity(),protocol()['test_cells'][task['cell_index']]):
            raise ValueError('Wrong evaluation identity')
        if [r['scenario_seed'] for r in d['episodes']]!=expected:raise ValueError('Incomplete or different test set')
        if abs(np.mean([r['rescue_ratio'] for r in d['episodes']])-d['mean_rescue_ratio'])>1e-10:raise ValueError('Metric mismatch')
    return m
