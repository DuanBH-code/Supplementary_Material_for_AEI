"""Run on the destination machine before training, not part of scientific results."""
from .common import ROOT, write, protocol, identity
import time
import numpy as np
import torch
from .environment import pack, make_raw
from .policy import RelationalNetwork, tensor_obs, act


def check_contracts():
    torch.manual_seed(20260922);net=RelationalNetwork();net.eval();rng=np.random.default_rng(20260922)
    findings=[]
    cells=[protocol()['test_cells'][i] for i in [0,2,7,8]]
    cells.append({'id':'edge_case','buildings':1,'resources':[0,0,1,0,0],'survivors':10})
    for cell in cells:
        env=make_raw(cell,1_500_000_000)
        try:
            raw,_=env.reset(seed=1_500_000_000);x=pack(raw);b=len(raw['buildings']);u=len(raw['units'])
            with torch.no_grad():logits,value=net(tensor_obs(x))
            assert torch.isfinite(logits).all() and torch.isfinite(value).all()
            padded=pack(raw,b+3,u+2)
            with torch.no_grad():pl,pv=net(tensor_obs(padded))
            pad_error=float((logits-pl[:,:u,:b+1]).abs().max())
            assert pad_error<1e-5 and torch.allclose(value,pv,atol=1e-5,rtol=0)
            worst=0.
            for _ in range(10):
                bi=rng.permutation(b);ui=rng.permutation(u);xp={k:v.copy() for k,v in x.items()}
                xp['buildings']=x['buildings'][bi];xp['building_mask']=x['building_mask'][bi]
                xp['units']=x['units'][ui];xp['unit_mask']=x['unit_mask'][ui]
                xp['edges']=x['edges'][ui][:,bi]
                with torch.no_grad():lp,vp=net(tensor_obs(xp))
                expected=logits[:,ui][:,:,np.r_[0,bi+1]]
                error=float((lp-expected).abs().max());worst=max(worst,error)
                assert error<1e-5 and torch.allclose(value,vp,atol=1e-5,rtol=0)
            mask=env.action_masks().reshape(u,b+1);actions=act(net,x,mask)
            assert mask[np.arange(u),actions].all()
            noop_only=np.zeros_like(mask);noop_only[:,0]=True
            assert (act(net,x,noop_only)==0).all()
            pm=np.zeros((u+2,b+4),bool);pm[:,0]=True;pm[:u,:b+1]=mask
            padded_actions=act(net,padded,pm)
            assert (padded_actions[u:]==0).all() and pm[np.arange(u+2),padded_actions].all()
            # One actual step tests action-space/mask compatibility at each requested scale.
            _,r,_,_,_=env.step(actions);assert np.isfinite(r)
            findings.append({'cell':cell,'permutation_max_logit_error':worst,'padding_max_logit_error':pad_error,
                             'legal_action_check':True,'one_environment_step':True})
        finally:env.close()
    # Identical shapes across ablations, all trainable parameters covered by optimizer.
    from .training import make_model
    counts=[]
    for group in ['G1','G2','G3']:
        model,vec,_=make_model(group,0,pilot=True,subprocesses=False)
        try:
            obs=vec.reset();ot={k:torch.as_tensor(v) for k,v in obs.items()}
            m=np.stack(vec.env_method('action_masks'))
            actions,values,logp=model.policy(ot,action_masks=m)
            value2,logp2,entropy=model.policy.evaluate_actions(ot,actions,action_masks=m)
            assert torch.allclose(logp,logp2,atol=1e-5) and torch.isfinite(entropy).all()
            model.policy.optimizer.zero_grad();(values.mean()+logp.mean()).backward()
            covered={id(p) for g in model.policy.optimizer.param_groups for p in g['params']}
            assert all(id(p) in covered for p in model.policy.parameters() if p.requires_grad)
            if group=='G3':assert not model.policy.network.alpha.requires_grad and model.policy.network.alpha.grad is None
            counts.append(sum(p.numel() for p in model.policy.network.parameters()))
        finally:vec.close()
    assert len(set(counts))==1
    report={'passed':True,'checked_at':time.time(),'identity':identity(),'cases':findings,'parameter_counts':counts,
            'scope':'Small engineering check only. No trained generalization performance claim.'}
    write(ROOT/'outputs/checks/contracts.json',report)
    return report
