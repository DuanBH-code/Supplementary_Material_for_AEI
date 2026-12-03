"""PPO training with validation-only selection and portable tensor checkpoints."""
from .common import ROOT, read, write, append, protocol, identity, sha, checkpoint_hashes
from pathlib import Path
import functools
import math
import shutil
import time
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.common.logger import configure
from .environment import ScenarioEnv
from .policy import RelationalPolicy, save_network
from .evaluation import evaluate, network_predictor, validation_spec


def make_model(group, seed, pilot=False, subprocesses=True):
    p=protocol();c=p['training'];steps=2048 if pilot else c['steps']
    n_envs=2 if pilot else c['n_envs'];rollout=64 if pilot else c['n_steps']
    functions=[functools.partial(ScenarioEnv,p['groups'][group]['training_cells'],
                    20_000+seed*100+rank,c['padding_buildings'],c['padding_units']) for rank in range(n_envs)]
    vec=VecMonitor(SubprocVecEnv(functions,start_method='spawn') if subprocesses else DummyVecEnv(functions))
    model=MaskablePPO(RelationalPolicy,vec,learning_rate=c['lr_start'],n_steps=rollout,
        batch_size=64 if pilot else c['batch_size'],n_epochs=2 if pilot else c['epochs'],
        gamma=c['gamma'],gae_lambda=c['gae_lambda'],ent_coef=c['ent_coef'],vf_coef=c['vf_coef'],
        max_grad_norm=c['max_grad_norm'],clip_range=c['clip_range'],seed=seed,device='cpu',verbose=0,
        policy_kwargs={'hidden':c['hidden_dim'],'attention_skip':p['groups'][group]['attention_skip']})
    model.lr_schedule=lambda remaining:c['lr_end']+(c['lr_start']-c['lr_end'])*.5*(1+math.cos(math.pi*(1-remaining)))
    vec.seed(20_000+seed*100)
    return model,vec,steps


class Tracking(BaseCallback):
    def __init__(self,out,group,budget,pilot):
        super().__init__();self.out=out;self.group=group;self.budget=budget;self.pilot=pilot
        self.frequency=1024 if pilot else protocol()['training']['validation_every'];self.best=-float('inf');self.best_step=None
        self.start=time.time();self.cells={};self.episode_counts={}
    def _on_step(self):
        for info in self.locals['infos']:
            cell=info['training_cell'];self.cells[cell]=self.cells.get(cell,0)+1
            if 'episode' in info:
                self.episode_counts[cell]=self.episode_counts.get(cell,0)+1
                append(self.out/'training_episodes.jsonl',{'step':self.num_timesteps,'cell':cell,
                    'scenario_seed':info['scenario_seed'],'rescue_ratio':info['rescue_ratio'],
                    'reward':float(info['episode']['r']),'length':int(info['episode']['l'])})
        if self.num_timesteps%self.frequency==0:
            old_mode=self.model.policy.network.training;self.model.policy.network.eval()
            means=[];all_rows=[]
            for cell,seeds in validation_spec(self.group,self.pilot):
                rr=evaluate(network_predictor(self.model.policy.network),cell,seeds,measure=False)
                means.append(np.mean([r['rescue_ratio'] for r in rr]));all_rows.extend(rr)
            self.model.policy.network.train(old_mode)
            score=float(np.mean(means));improved=score>self.best
            if improved:
                self.best=score;self.best_step=self.num_timesteps
                save_network(self.model.policy.network,self.out/'best_network.pt',self.num_timesteps)
                self.model.save(self.out/'best_training.zip')
            append(self.out/'validation.jsonl',{'step':self.num_timesteps,'score':score,'selected':improved,'episodes':all_rows})
        return True
    def _on_rollout_end(self):
        elapsed=time.time()-self.start
        row={'phase':'training','step':self.num_timesteps,'budget':self.budget,'elapsed_s':elapsed,
             'steps_per_second':self.num_timesteps/max(elapsed,1e-6),
             'best_validation_score':self.best if np.isfinite(self.best) else None,'selected_step':self.best_step,
             'attention_alpha':float(self.model.policy.network.alpha.detach()),'training_steps_by_cell':self.cells,
             'training_episodes_by_cell':self.episode_counts}
        write(self.out/'progress.json',row);append(self.out/'progress.jsonl',row)


def train(out,group,seed,pilot=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    if any(out.iterdir()):
        archive=out/'interrupted'/str(time.time_ns());archive.mkdir(parents=True)
        for f in list(out.iterdir()):
            if f.is_file():shutil.move(str(f),str(archive/f.name))
    model,vec,budget=make_model(group,seed,pilot)
    model.set_logger(configure(str(out/'ppo_logs'),['csv']))
    callback=Tracking(out,group,budget,pilot);start=time.time()
    try:
        model.learn(total_timesteps=budget,callback=callback)
        save_network(model.policy.network,out/'last_network.pt',model.num_timesteps)
        model.save(out/'last_training.zip')
        selected=out/'best_network.pt' if (out/'best_network.pt').exists() else out/'last_network.pt'
        shutil.copy2(selected,out/'selected_network.pt')
        if not all(torch.isfinite(t).all() for t in model.policy.parameters()):raise ValueError('Non-finite model parameters')
        write(out/'complete.json',{'kind':'training','group':group,'seed':seed,'pilot':pilot,'identity':identity(),
            'requested_steps':budget,'actual_steps':model.num_timesteps,'selected_step':callback.best_step,
            'wall_time_s':time.time()-start,'checkpoint_hashes':checkpoint_hashes(out),
            'parameter_count':sum(t.numel() for t in model.policy.network.parameters()),
            'training_steps_by_cell':callback.cells,'training_episodes_by_cell':callback.episode_counts})
    finally:vec.close()
