"""Verify ablation interventions before admitting expensive training jobs."""
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from experiment import HERE, REGISTRY, create_model, write, load_variant, env_config


def main():
    rows=[];start=time.time()
    for name,c in REGISTRY['variants'].items():
        module,model,vec=create_model(name,0,4096,HERE/'results/smoke',True)
        try:
            policy=model.policy
            obs=vec.reset()
            direct=module.make_env(env_config(1_000_000),use_reward_shaping=False,fast_observations=True)
            reference,_=direct.reset(seed=1_000_000)
            assert all(np.array_equal(obs[k][0],reference[k]) for k in reference),(name,'training seed isolation')
            direct.close()
            ot,_=policy.obs_to_tensor(obs)
            # All branches legal for this synthetic gradient-path check, including medical/rescue.
            masks=np.ones((4,444),dtype=bool)
            policy.zero_grad()
            _,values,logp=policy.forward(ot,action_masks=masks)
            loss=values.mean()+logp.mean();loss.backward()
            params=dict(policy.named_parameters())
            opt_ids={id(p) for g in policy.optimizer.param_groups for p in g['params']}
            missing=[n for n,p in params.items() if p.requires_grad and id(p) not in opt_ids]
            expected={'D0':['urgency_logit_bias','rescue_pred_weight'],
                      'D1':['urgency_logit_bias','rescue_pred_weight','dist_skip_scale']}.get(name,[])
            assert missing==expected,(name,missing,expected)
            fe=policy.features_extractor
            aux_grad=None
            if hasattr(fe,'rescue_head'):
                aux_grad=sum(float(p.grad.abs().sum()) for p in fe.rescue_head.parameters() if p.grad is not None)
                if c.get('auxiliary') in ['current_isolated','future']:assert aux_grad==0,(name,aux_grad)
                else:assert aux_grad>0,(name,aux_grad)
            if name=='A0':assert float(fe.attn_logit_scale)==0 and not fe.attn_logit_scale.requires_grad
            if name=='D3':assert id(policy.dist_skip_scale) in opt_ids and policy.dist_skip_scale.requires_grad
            if c.get('fixed_bias') and not c.get('train_distance'):assert not policy.dist_skip_scale.requires_grad
            if c.get('observed_backlog'):
                obs,r,done,info=vec.step(np.zeros((4,12),dtype=int))
                for i,e in enumerate(vec.venv.envs):
                    inner=e
                    while not hasattr(inner,'backlog_count') and hasattr(inner,'env'):inner=inner.env
                    assert abs(inner.backlog_count-obs['buildings'][i,:,10].sum()*100)<1e-4
            rows.append({'variant':name,'passed':True,'parameter_count':sum(p.numel() for p in params.values()),
                         'missing_trainable_optimizer_parameters':missing,'aux_ppo_gradient_l1':aux_grad,
                         'source_sha256':c['source_sha256']})
            print(name,'PASS',flush=True)
        finally:vec.close()
    # A0 and A1 have identical tensor dimensions, making the attention bypass contrast capacity-matched.
    counts={r['variant']:r['parameter_count'] for r in rows}
    assert counts['A0']==counts['A1']==counts['A2']
    assert counts['A3_original']==counts['A3_correct']
    write(HERE/'analysis/variant_validation.json',{'all_passed':True,'elapsed_s':time.time()-start,'variants':rows,
          'note':'Synthetic all-legal masks used only for gradient checks; training/evaluation use environment legal masks.'})


if __name__=='__main__':main()
