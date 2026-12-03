"""Shared detailed evaluator, deterministic heuristics and G0 reference loader."""
from .common import ROOT, append, read, write, protocol
import io
import time
import zipfile
import numpy as np
import torch
from .environment import make_raw, pack
from .policy import act
from .vendor.environment import SurvivorState
from .vendor.heuristic import _expert_actions, _candidate_scores, _decode_unit_type, _building_distance


def heuristic(raw, mask, weights=None):
    if weights is None: return _expert_actions(raw, action_masks=mask)
    b, u = raw['buildings'].shape[0], raw['units'].shape[0]
    masks = mask.reshape(u, b+1); reserved = np.zeros((5, b), np.float32)
    actions = np.zeros(u, dtype=int)
    priority = {4: 0, 3: 1, 2: 2, 1: 3, 0: 4}
    order = sorted(range(u), key=lambda i: priority[_decode_unit_type(float(raw['units'][i, 0]))])
    for i in order:
        if raw['units'][i, 16] <= .5: continue
        scores = _candidate_scores(raw, i, reserved, masks[i])
        valid = scores > -1e17
        dist = np.array([min(_building_distance(raw, i, j), 1.5) for j in range(b)])
        demand = 3*raw['buildings'][:, 10] + 1.25*raw['buildings'][:, 9]
        scores = scores.copy(); scores[valid] += (-weights['distance_delta']*dist + weights['demand_delta']*demand)[valid]
        if valid.any():
            j = int(scores.argmax()); actions[i] = j+1
            reserved[_decode_unit_type(float(raw['units'][i, 0])), j] += 1
    return actions


def historical(seed):
    from .vendor import historical_policy as old
    cell = protocol()['test_cells'][0]
    env = make_raw(cell, 0)
    policy = old.SkipConnectionMaskablePolicy(env.observation_space, env.action_space, lambda _: 3e-4,
        features_extractor_class=old.QuakeFeatureExtractor, features_extractor_kwargs={'features_dim': 384},
        net_arch={'pi': [256, 128], 'vf': [256, 128]})
    env.close()
    with zipfile.ZipFile(ROOT / f'models/g0/seed_{seed}_final_model.zip') as z:
        policy.load_state_dict(torch.load(io.BytesIO(z.read('policy.pth')), map_location='cpu', weights_only=True))
    policy.set_training_mode(False)
    return lambda raw, mask: policy.predict(raw, action_masks=mask, deterministic=True)[0]


def network_predictor(network):
    return lambda raw, mask: act(network, pack(raw), mask)


def evaluate(predict, cell, seeds, journal=None, measure=True):
    rows = []
    if journal and journal.exists():
        # Each completed episode is atomic, allowing evaluation to resume without training again.
        rows = read(journal)['episodes']
        assert [r['scenario_seed'] for r in rows] == list(seeds)[:len(rows)]
    env = make_raw(cell, seeds[0])
    try:
        for seed in list(seeds)[len(rows):]:
            raw, _ = env.reset(seed=int(seed)); u = env.max_units; b = env.building_target_count
            backlogs=[]; delays=[]; duplicates=0; assignments=0; noops=0; available=0; reward_sum=0.; steps=0
            per_type_noop={t:0 for t in ['drone','search','rescue','medical','clearance']}
            per_type_available=dict(per_type_noop)
            while True:
                mask = env.action_masks(); matrix = mask.reshape(u, b+1)
                start = time.perf_counter(); action = np.asarray(predict(raw, mask), dtype=int).reshape(u)
                if measure: delays.append((time.perf_counter()-start)*1000)
                if not matrix[np.arange(u), action].all(): raise ValueError('Illegal evaluated action')
                targets={}
                for i, unit in enumerate(env.units):
                    if matrix[i, 1:].any():
                        available += 1; noops += int(action[i] == 0)
                        per_type_available[unit.type]+=1;per_type_noop[unit.type]+=int(action[i]==0)
                    if action[i] > 0:
                        assignments += 1; key=(unit.type,int(action[i]));targets[key]=targets.get(key,0)+1
                duplicates += sum(max(n-1,0) for n in targets.values())
                raw,r,term,trunc,info=env.step(action);reward_sum+=r;steps+=1
                backlogs.append(sum(s.discovered and s.state==SurvivorState.RESCUABLE for s in env.survivors))
                if term or trunc:break
            row={k:float(v) for k,v in info.items() if isinstance(v,(int,float,np.number))}
            row.update(scenario_seed=int(seed),cell_id=cell['id'],buildings=b,units=u,
                configured_survivors=cell['survivors'],steps=steps,objective_reward=float(reward_sum),
                backlog_mean=float(np.mean(backlogs)),backlog_area_steps=float(sum(backlogs)),backlog_final=int(backlogs[-1]),
                duplicate_excess_rate=duplicates/max(assignments,1),duplicate_excess=duplicates,
                non_noop_assignments=assignments,assignable_decisions=available,noop_decisions=noops,
                noop_by_type=per_type_noop,assignable_by_type=per_type_available,
                inference_ms_p50=float(np.median(delays)) if delays else None,
                inference_ms_p95=float(np.quantile(delays,.95)) if delays else None,
                travel_m_per_rescued=float(info['mean_travel_distance']*u/info['rescued_count']) if info['rescued_count'] else None)
            rows.append(row)
            if journal:write(journal,{'complete':len(rows)==len(seeds),'episodes':rows})
        return rows
    finally:env.close()


def validation_spec(group, pilot=False):
    p=protocol();cells=p['groups'][group]['training_cells']; n=1 if pilot else p['training']['validation_total_episodes']//len(cells)
    indices={cell['id']:idx for idx,cell in enumerate(p['groups']['G2']['training_cells'])}
    return [(cell,[p['validation_seed_base']+indices[cell['id']]*1000+k for k in range(n)]) for cell in cells]


def test_seeds(index,pilot=False):
    p=protocol();return [p['test_seed_base']+index*1000+k for k in range(1 if pilot else p['test_episodes'])]
