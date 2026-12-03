"""Additional analysis of completed saved-model evaluations; no training changes."""
from pathlib import Path
import json
import hashlib
import numpy as np
from summarize import ci_crossed

HERE=Path(__file__).resolve().parent
paths=[HERE/'results/heuristic/result.json']+[HERE/f'results/inference/original/seed_{s}/result.json' for s in range(5)]
if not all(p.exists() for p in paths):raise SystemExit('Wait for all five original-model evaluations.')
data=[json.loads(p.read_text()) for p in paths]
h=np.array([r['rescue_ratio'] for r in data[0]['episodes']])
a=np.array([[r['rescue_ratio'] for r in d['episodes']] for d in data[1:]])
delta=a-h
out={'scope':'Five saved trial_0029 models crossed with the same 100 new scenarios; not newly retrained models or a new map.',
     'mean_rescue_ratio':float(a.mean()),'heuristic_mean':float(h.mean()),'gain_pp':float(delta.mean()*100),
     'crossed_bootstrap_95_ci_pp':[float(v*100) for v in ci_crossed(delta)],
     'group_means':a.mean(1).tolist(),'model_scenario_wins':int((delta>1e-9).sum()),
     'ties':int((abs(delta)<1e-9).sum()),'losses':int((delta< -1e-9).sum()),
     'bootstrap_replicates':2000,'bootstrap_seed':20260920,
     'sources':[{'path':str(p.relative_to(HERE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
(HERE/'analysis/holdout_validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
