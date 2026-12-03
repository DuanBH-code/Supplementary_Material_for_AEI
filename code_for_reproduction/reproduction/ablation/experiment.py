"""Isolated ablation worker: validation, training, and paired policy evaluation."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib
import io
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "PACKAGE_LAYOUT.json").is_file())
os.chdir(ROOT)  # Frozen EnvConfig resolves its fixed scenario path against cwd.
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR','/tmp/quake_ablation_mpl')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from gymnasium import Wrapper
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from sources.quake_rescue_env import EnvConfig, SurvivorState
from sources.heuristic import _expert_actions

torch.set_num_threads(1)
REGISTRY = json.loads((HERE/'configs/variants.json').read_text())


def write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=str)+'\n')
    tmp.replace(path)


def append(path,data):
    with Path(path).open('a') as f:f.write(json.dumps(data,allow_nan=False,default=str)+'\n')


def load_variant(name):
    conf=REGISTRY['variants'][name]
    p=HERE/conf['source_path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==conf['source_sha256'],f'Source changed: {name}'
    return importlib.import_module('sources.variants.'+name)


def env_config(seed):
    return EnvConfig(seed=seed, scenario_file=str(ROOT/'cache/hit_first_campus_2km_osm_scenario.json'),
                     fast_observations=True,full_distance_observations=False)


def per_building_outcomes(env):
    out=np.zeros((36,2),dtype=np.float32)
    for b in env.buildings:
        for sid in b.occupants:
            s=env.survivors[sid]
            out[b.id,0] += s.state==SurvivorState.RESCUED
            out[b.id,1] += s.state==SurvivorState.DEAD
    return out


class FutureLabels(Wrapper):
    """Training-only outcome labels. They never enter observations or actions."""
    def step(self,action):
        before=per_building_outcomes(self.unwrapped)
        obs,r,t,tr,info=self.env.step(action)
        info=dict(info);info['_aux_before']=before
        if t or tr:info['_aux_final']=per_building_outcomes(self.unwrapped)
        return obs,r,t,tr,info
    def action_masks(self):return self.env.action_masks()


def evaluate(predict, module, seeds, output=None, detailed=True):
    env=module.make_env(env_config(int(seeds[0])),use_reward_shaping=False,fast_observations=True)
    rows=[];started=time.time()
    try:
        for seed in seeds:
            obs,_=env.reset(seed=int(seed));total=0.;steps=0
            noop={t:0 for t in ['drone','search','rescue','medical','clearance']};assignable=dict(noop)
            backlog=[];duplicate_excess=0;non_noop=0;peak=0
            while True:
                mask=env.action_masks();action=np.asarray(predict(obs,mask),dtype=int).reshape(12)
                mm=mask.reshape(12,37)
                assert mm[np.arange(12),action].all(),'Policy emitted an illegal action'
                if detailed:
                    targets={}
                    for uid,u in enumerate(env.unwrapped.units):
                        typ=u.type
                        if mm[uid,1:].any():assignable[typ]+=1;noop[typ]+=int(action[uid]==0)
                        if action[uid]>0:
                            non_noop+=1;k=(typ,int(action[uid]));targets[k]=targets.get(k,0)+1
                    duplicate_excess+=sum(max(c-1,0) for c in targets.values())
                obs,r,term,trunc,info=env.step(action);steps+=1;total+=float(r)
                if detailed:
                    b=sum(s.discovered and s.state==SurvivorState.RESCUABLE for s in env.unwrapped.survivors)
                    backlog.append(b);peak=max(peak,b)
                if term or trunc:break
            row={'episode_seed':int(seed),'rescue_ratio':float(info['rescue_ratio']),
                 'reward':total,'steps':steps,
                 **{k:float(v) for k,v in info.items() if isinstance(v,(int,float))}}
            if detailed:
                row.update(noop_counts=noop,assignable_counts=assignable,
                           backlog_area_steps=float(sum(backlog)),backlog_mean=float(np.mean(backlog)),
                           backlog_final=int(backlog[-1]),backlog_peak=peak,
                           duplicate_same_type_excess=duplicate_excess,non_noop_assignments=non_noop,
                           duplicate_excess_rate=duplicate_excess/max(non_noop,1))
            rows.append(row)
            if output:
                write(output,{'complete':len(rows)==len(seeds),'episodes':rows,'elapsed_s':time.time()-started})
        return rows
    finally:env.close()


class FutureAuxCallback(BaseCallback):
    def __init__(self):
        super().__init__();self.pending=[];self.ready=[]
    def _on_training_start(self):
        fe=self.model.policy.features_extractor
        self.opt=torch.optim.Adam(list(fe.rescue_head.parameters())+list(fe.death_head.parameters()),lr=3e-4)
        self.pending=[[] for _ in range(self.training_env.num_envs)]
    def _on_step(self):
        fe=self.model.policy.features_extractor
        embeddings=fe._cached_bld_emb_np
        if embeddings is None:return True
        for i,info in enumerate(self.locals['infos']):
            self.pending[i].append((embeddings[i].copy(),info['_aux_before']))
            if '_aux_final' in info:
                final=info['_aux_final']
                self.ready.extend((emb,(final-before>0).astype(np.float32)) for emb,before in self.pending[i])
                self.pending[i].clear()
        fe._cached_bld_emb_np=None;fe._cached_building_obs_np=None
        return True
    def _on_rollout_end(self):
        if not self.ready:return
        fe=self.model.policy.features_extractor
        emb=torch.as_tensor(np.stack([x[0] for x in self.ready]),device=self.model.device)
        target=torch.as_tensor(np.stack([x[1] for x in self.ready]),device=self.model.device)
        self.ready.clear()
        with torch.enable_grad():
            r=fe.rescue_head(emb).squeeze(-1);d=fe.death_head(emb).squeeze(-1)
            loss=.05*(torch.nn.functional.binary_cross_entropy_with_logits(r,target[:,:,0])+torch.nn.functional.binary_cross_entropy_with_logits(d,target[:,:,1]))
            self.opt.zero_grad();loss.backward();self.opt.step()
        self.logger.record('aux/future_bce',float(loss.detach()))


class ProgressCallback(BaseCallback):
    def __init__(self,module,out,budget,validation_seeds,select_best=True,eval_frequency=50000):
        super().__init__();self.module=module;self.out=out;self.budget=budget
        self.validation_seeds=validation_seeds;self.select_best=select_best;self.frequency=eval_frequency
        self.best=-float('inf');self.best_step=None;self.start=time.time();self.episodes=0;self.last_ratios=[]
    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episodes+=1
                self.last_ratios.append(float(info['rescue_ratio']))
                append(self.out/'training_episodes.jsonl',{'episode':self.episodes,'timestep':self.num_timesteps,
                    **{k:float(v) for k,v in info.items() if isinstance(v,(float,int))}})
        if self.select_best and self.num_timesteps%self.frequency==0:
            # Preserve the feature cache used by an auxiliary callback on this same rollout step.
            fe=self.model.policy.features_extractor
            cached={k:getattr(fe,k,None) for k in ['_cached_bld_emb_np','_cached_building_obs_np']}
            rows=evaluate(lambda o,m:self.model.predict(o,action_masks=m,deterministic=True)[0],self.module,self.validation_seeds,detailed=False)
            for k,v in cached.items():setattr(fe,k,v)
            score=float(np.mean([r['rescue_ratio'] for r in rows]))
            improved=score>self.best
            if improved:
                self.best=score;self.best_step=self.num_timesteps
                self.model.save(self.out/'best_model.zip')
            append(self.out/'validation.jsonl',{'timestep':self.num_timesteps,'mean_rescue_ratio':score,
                                             'selected':improved,'episodes':rows})
        return True
    def _on_rollout_end(self):
        elapsed=time.time()-self.start
        params=dict(self.model.policy.named_parameters())
        present={id(p) for g in self.model.policy.optimizer.param_groups for p in g['params']}
        scalar={n:float(p.detach()) for n,p in params.items() if p.numel()==1 and any(s in n for s in ['scale','weight','bias'])}
        included=sum(float(p.grad.square().sum()) for p in params.values() if p.grad is not None and id(p) in present)**.5
        omitted=sum(float(p.grad.square().sum()) for p in params.values() if p.grad is not None and id(p) not in present)**.5
        progress={'phase':'training','timestep':self.num_timesteps,'requested_budget':self.budget,
                  'elapsed_s':elapsed,'steps_per_second':self.num_timesteps/max(elapsed,1e-6),
                  'episodes':self.episodes,'recent_100_mean_rescue_ratio':float(np.mean(self.last_ratios[-100:])) if self.last_ratios else None,
                  'best_validation_score':self.best if np.isfinite(self.best) else None,'best_checkpoint_step':self.best_step,
                  'scalar_parameters':scalar,'last_update_postclip_included_grad_norm':included,
                  'last_update_postclip_omitted_grad_norm':omitted}
        write(self.out/'progress.json',progress);append(self.out/'training_progress.jsonl',progress)


def create_model(variant,seed,budget,out,smoke=False):
    m=load_variant(variant);conf=REGISTRY['variants'][variant]
    base=1_000_000+seed*100
    def make(rank):
        def fn():
            e=m.make_env(env_config(base+rank),use_reward_shaping=True,fast_observations=True)
            if conf.get('auxiliary')=='future':e=FutureLabels(e)
            return e
        return fn
    env_fns=[make(i) for i in range(4)]
    vec=VecMonitor(DummyVecEnv(env_fns) if smoke else SubprocVecEnv(env_fns,start_method='spawn'))
    policy=getattr(m,'SkipConnectionMaskablePolicy',MaskableMultiInputActorCriticPolicy)
    features=256 if conf['source_trial']=='0000' else 384
    model=MaskablePPO(policy,vec,learning_rate=3e-4,n_steps=512,batch_size=256,n_epochs=8,
                     gamma=.998,gae_lambda=.95,ent_coef=.01,vf_coef=.5,max_grad_norm=.5,clip_range=.2,
                     seed=seed,device='cpu',verbose=0,
                     policy_kwargs={'features_extractor_class':m.QuakeFeatureExtractor,
                                    'features_extractor_kwargs':{'features_dim':features},
                                    'net_arch':{'pi':[256,128],'vf':[256,128]}})
    if conf.get('schedule')!='constant':
        model.lr_schedule=lambda p:5e-5+(3e-4-5e-5)*.5*(1+math.cos(math.pi*(1-p)))
    # SB3 sets vec-env seeds from the policy seed in its constructor. Override
    # that pending reset explicitly so policy RNG and training scenes are separated.
    vec.seed(base)
    return m,model,vec


def train(variant,seed,protocol,smoke=False):
    conf=REGISTRY['variants'][variant]
    stage='smoke' if smoke else 'train'
    out=HERE/'results'/stage/variant/f'seed_{seed}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists() and not smoke:return
    if (out/'training_progress.jsonl').exists():
        # Interrupted jobs restart training; never mislabel an inexact state restore as exact resume.
        for f in list(out.iterdir()):
            archive=out/f'previous_attempt_{int(time.time())}';archive.mkdir(exist_ok=True)
            if f!=archive and f.is_file():f.rename(archive/f.name)
    budget=4096 if smoke else min(conf.get('budget',protocol['train_steps']),protocol['train_steps'])
    started=time.time();write(out/'status.json',{'phase':'initializing','pid':os.getpid(),'started_at':started})
    module,model,vec=create_model(variant,seed,budget,out,smoke)
    try:
        validation_seeds=[8_000_000] if smoke else protocol['validation_seeds']
        cb=ProgressCallback(module,out,budget,validation_seeds,conf.get('select_best',True),2048 if smoke else 50000)
        callbacks=[cb]
        aux=conf.get('auxiliary')
        if aux=='future':callbacks.append(FutureAuxCallback())
        elif aux:callbacks.append(module.AuxBuildingLossCallback(aux_weight=.05,lr=3e-4,rescue_col=9,death_col=10))
        model.learn(total_timesteps=budget,callback=CallbackList(callbacks))
        actual=model.num_timesteps
        model.save(out/'last_model.zip')
        if cb.select_best and (out/'best_model.zip').exists():
            with zipfile.ZipFile(out/'best_model.zip') as z:
                model.policy.load_state_dict(torch.load(io.BytesIO(z.read('policy.pth')),weights_only=True,map_location='cpu'))
            shutil.copyfile(out/'best_model.zip',out/'selected_model.zip')
        else:
            shutil.copyfile(out/'last_model.zip',out/'selected_model.zip')
        training_elapsed=time.time()-started
        test_seeds=[8_100_000] if smoke else protocol['test_seeds']
        write(out/'status.json',{'phase':'evaluating','pid':os.getpid(),'trained_steps':actual})
        rows=evaluate(lambda o,m:model.predict(o,action_masks=m,deterministic=True)[0],module,test_seeds,out/'evaluation.json')
        parameters=dict(model.policy.named_parameters())
        present={id(p) for g in model.policy.optimizer.param_groups for p in g['params']}
        result={'variant':variant,'seed':seed,'stage':stage,'requested_steps':budget,'actual_steps':actual,
                'selected_step':cb.best_step if cb.select_best else actual,
                'mean_rescue_ratio':float(np.mean([r['rescue_ratio'] for r in rows])),
                'train_wall_time_s':training_elapsed,'total_wall_time_s':time.time()-started,
                'source_sha256':conf['source_sha256'],'protocol_sha256':hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest(),
                'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'omitted_trainable_parameters':[n for n,p in parameters.items() if p.requires_grad and id(p) not in present],
                'parameter_count':sum(p.numel() for p in parameters.values()),
                'episodes':rows}
        assert all(torch.isfinite(p).all() for p in parameters.values())
        write(out/'result.json',result);write(out/'status.json',{'phase':'complete','finished_at':time.time()})
        return result
    finally:vec.close()


def historical_policy(seed,intervention):
    m=load_variant('D1');e=m.make_env(env_config(3_000_000),use_reward_shaping=False,fast_observations=True)
    torch.manual_seed(0)
    p=m.SkipConnectionMaskablePolicy(e.observation_space,e.action_space,lambda _:3e-4,
       features_extractor_class=m.QuakeFeatureExtractor,features_extractor_kwargs={'features_dim':384},
       net_arch={'pi':[256,128],'vf':[256,128]})
    e.close()
    path=ROOT/f'reproduction/trajectory/run/agent_round_0029/seed_{seed}/final_model.zip'
    with zipfile.ZipFile(path) as z:p.load_state_dict(torch.load(io.BytesIO(z.read('policy.pth')),weights_only=True,map_location='cpu'))
    p.set_training_mode(False)
    if intervention=='no_distance':p.dist_skip_scale.data.zero_()
    elif intervention=='no_attention':p.features_extractor.attn_logit_scale.data.zero_()
    elif intervention=='no_peer':p.COORDINATION_SCALE=0.
    elif intervention!='original':raise ValueError(intervention)
    return m,p


def inference(seed,intervention,protocol):
    out=HERE/'results/inference'/intervention/f'seed_{seed}'
    if (out/'result.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.time()
    write(out/'status.json',{'phase':'evaluating','pid':os.getpid(),'started_at':start})
    m,p=historical_policy(seed,intervention)
    rows=evaluate(lambda o,mask:p.predict(o,action_masks=mask,deterministic=True)[0],m,protocol['test_seeds'],out/'evaluation.json')
    write(out/'result.json',{'stage':'inference_intervention','seed':seed,'intervention':intervention,
                           'mean_rescue_ratio':float(np.mean([x['rescue_ratio'] for x in rows])),
                           'episodes':rows,'elapsed_s':time.time()-start})
    write(out/'status.json',{'phase':'complete'})


def heuristic(protocol):
    out=HERE/'results/heuristic';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return
    m=load_variant('D1')
    rows=evaluate(lambda o,m:_expert_actions(o,action_masks=m),m,protocol['test_seeds'],out/'evaluation.json')
    write(out/'result.json',{'stage':'heuristic','episodes':rows,'mean_rescue_ratio':float(np.mean([r['rescue_ratio'] for r in rows]))})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['train','smoke','inference','heuristic'])
    parser.add_argument('--variant',default='D1');parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--intervention',default='original');args=parser.parse_args()
    protocol=json.loads((HERE/'configs/protocol.json').read_text())
    # Per-worker lock also protects outputs if a supervisor is interrupted while
    # its detached child survives. Do not overwrite an orphan worker's results.
    lock_name=f'{args.mode}_{args.variant}_{args.seed}_{args.intervention}.lock'
    lock=(HERE/'logs'/lock_name).open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This exact experiment job is already running.')
    try:
        if args.mode in ['train','smoke']:train(args.variant,args.seed,protocol,args.mode=='smoke')
        elif args.mode=='inference':inference(args.seed,args.intervention,protocol)
        else:heuristic(protocol)
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        write(HERE/'logs'/f'error_{args.mode}_{args.variant}_{args.seed}_{args.intervention}.json',{'error':error,'timestamp':time.time()})
        raise


if __name__=='__main__':main()
