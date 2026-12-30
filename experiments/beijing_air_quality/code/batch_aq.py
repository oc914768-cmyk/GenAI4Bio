"""Batch independent conditions of gene-attention models. Repository scores and cache are unchanged."""
import numpy as np, torch
import experiment_b as B
from model import build_noise_scheduler
from contextlib import contextmanager
from unittest.mock import patch
orig=B._evaluate_paths
raw_fl=B._path_samples
raw_sd=B._stdiff_snapshots
verified=set()
def check(model,a,b):
    err=float(np.max(np.abs(a-b)))
    print('Batched vs upstream first condition',model,err,flush=True)
    np.testing.assert_allclose(a,b,rtol=4e-4,atol=2e-4)
    verified.add(model)

@torch.no_grad()
def paths(args,source,refs,partitions,method,adapter,device,**options):
    spots,_,_,times=B._evaluation_plan(args,np.asarray(partitions[-1]),int(source.missing_mask.sum()))
    cnt=args.fit_samples+args.evaluation_samples
    obs=source.observed_mask.to(device)
    conditions=B.build_masked_condition(source.target_expression[spots.tolist()],obs)
    if method=='source_flow':
        inputs=list(B._spot_inputs(args,source,spots))
        noise=torch.cat([i[2] for i in inputs])
        lookup={x[2].data_ptr():k for k,x in enumerate(inputs)}
    else:
        lookup={int(s):i for i,s in enumerate(spots)}
        sch=build_noise_scheduler('stdiff',source.checkpoint['training_settings']['diffusion_steps'])
        n=sch.num_timesteps
        coeff=torch.stack([sch.sqrt_inv_alphas_cumprod,sch.sqrt_inv_alphas_cumprod_minus_one,
                           sch.posterior_mean_coef1,sch.posterior_mean_coef2,
                           torch.tensor([float(sch.get_variance(t)) for t in range(n)]).sqrt()],1).to(device)
    cache={}
    def ode(model,c,miss,z,ts,batch_size,*,calibration=None,include_endpoint=False):
        assert include_endpoint and len(z)==cnt
        k=lookup[z.data_ptr()]
        key=(id(model),id(calibration))
        if key not in cache:
            a,b,d=raw_fl(model,conditions.repeat_interleave(cnt,0),miss,noise,ts,2048,
                         calibration=calibration,include_endpoint=True)
            cache[key]=[(a[:,i:i+cnt],b[:,i:i+cnt],d[i:i+cnt]) for i in range(0,len(noise),cnt)]
            if method not in verified:
                exact=raw_fl(model,c,miss,z,ts,batch_size,calibration=calibration,include_endpoint=True)
                check(method,np.concatenate([v.flatten() for v in cache[key][k]]),np.concatenate([v.flatten() for v in exact]))
        return cache[key][k]
    def reverse(args,model,sched,c,src,spot,steps,device,calibration=None):
        key=(id(model),id(calibration))
        k=lookup[int(spot)]
        if key not in cache:
            cond=conditions.clone()
            if calibration is not None:cond[:,obs]=calibration.inverse_condition(cond[:,obs])
            cond=cond.repeat_interleave(cnt,0)
            rng=[torch.Generator(device=device).manual_seed(int(np.random.SeedSequence([args.seed,int(s)]).generate_state(1,dtype=np.uint64)[0])) for s in spots]
            shape=(cnt,cond.shape[1])
            x=torch.cat([torch.randn(shape,device=device,generator=g) for g in rng])
            x=torch.where(obs,cond,x)
            wanted=set(steps)
            output=[x[:,~obs].cpu().numpy()]
            for t in reversed(range(n)):
                eps=model(x,torch.full((len(x),),t,dtype=torch.long,device=device),cond)
                a,b,p,q,v=coeff[t].unbind()
                x=p*(a*x-b*eps).clamp(-1,1)+q*x
                if t:x+=v*torch.cat([torch.empty(shape,device=device).normal_(generator=g) for g in rng])
                x=torch.where(obs,cond,x)
                if n-t in wanted:output.append(x[:,~obs].cpu().numpy())
            results=np.stack(output)
            if calibration is not None:
                transform=getattr(calibration,'forward_missing',None) or calibration.forward_condition
                results=transform(results)
            cache[key]=np.split(results,len(spots),axis=1)
            if method not in verified:
                exact=raw_sd(args,model,sched,c,src,spot,steps,device,calibration)
                check(method,cache[key][k],exact)
        return cache[key][k]
    with patch.object(B,'_path_samples',ode),patch.object(B,'_stdiff_snapshots',reverse),patch.object(B,'_spot_inputs',lambda *a:iter(inputs)):
        return orig(args,source,refs,partitions,method,adapter,device,**options)
B._evaluate_paths=paths
