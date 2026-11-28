"""Fixed-protocol public-benchmark experiments; no private service deployment."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k,'1')
from pathlib import Path
import argparse, hashlib, itertools, json, math, secrets, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
SOURCE=ROOT/'reaction-center-platform/experiments/suzuki_feature_validation'
SIGMA={2:2.149658203125,4:1.157684326171875}
TAUS=(0.,10.,30.,100.,300.); KAPPA=1.645

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def load_data():
    raw=pd.read_csv(SOURCE/'results/categorical_baselines/suzuki_hte_5760_normalized.csv').fillna('<BLANK>')
    mapping=pd.read_csv(SOURCE/'results/substrate_component_mapping.csv')
    look={(r.category_column,str(r.category).strip()):r for r in mapping.itertuples()}
    roles=[]
    for r in raw.to_dict('records'):
        p=[look[(k,str(r[k]).strip())] for k in ('Reactant_1_Short_Hand','Reactant_2_Name')]
        roles.append([next(z.component_id for z in p if z.handle_type==h) for h in ('boryl','leaving_group')])
    roles=np.array(roles); pair=np.array(['|'.join(z) for z in roles])
    cond=raw[['Ligand_Short_Hand','Reagent_1_Short_Hand','Solvent_Normalized']].astype(str).apply(lambda c:c.str.strip()).to_numpy()
    cats=np.column_stack([roles,pair,cond]).astype(str); y=(raw.yield_pct.to_numpy()/100).astype('float64')
    assert len(y)==5760 and len(set(pair))==15 and len(set(map(tuple,cats)))==5760
    return y,cats

def outer_folds(cats,scope):
    if scope in ('all','random'):
        for split in range(6,10):
            f=pd.read_csv(SOURCE/f'data/random_split_{split}.tsv',sep='\t',index_col=0)
            ix=f.index.to_numpy(dtype=int)
            yield f'random{split}','random',split,ix[:4032],ix[4032:]
    if scope in ('all','grouped'):
        for kind,col in [('pair',2),('boryl',0),('leaving',1)]:
            for j,g in enumerate(sorted(set(cats[:,col]))):
                test=np.flatnonzero(cats[:,col]==g); tr=np.flatnonzero(cats[:,col]!=g)
                assert not (set(cats[tr,col]) & set(cats[test,col]))
                yield f'{kind}{j:02d}',kind,100+col*20+j,tr,test

def metrics(y,p,ix,solv):
    e=(np.clip(p[ix],0,1)-y[ix])*100
    gs={s:float(np.mean(np.abs(e[solv[ix]==s]))) for s in sorted(set(solv[ix]))}
    return dict(mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e))),
                per_solvent=gs,worst_solvent_mae=max(gs.values()))

def make_partition(cats,pt):
    pairs=sorted(set(cats[pt,2])); solvents=sorted(set(cats[pt,5]))
    keys=list(itertools.product(pairs,solvents)); lookup={k:i for i,k in enumerate(keys)}; L=len(keys)+1
    leaf=np.array([lookup.get((r[2],r[5]),L-1) for r in cats])
    parent={}
    for i,(pair,solvent) in enumerate(keys):
        b,l=pair.split('|')
        for key in [('global',),('solvent',solvent),('boryl',b,solvent),('leaving',l,solvent)]:
            parent.setdefault(key,[]).append(i)
    return keys,lookup,leaf,L,{k:np.array(v) for k,v in parent.items()}

def select_flat(y,pv,mu,leaf,n,s,R):
    opts=[(float(np.mean(abs(y[pv]-mu[pv]))),None,mu)]
    for tau in TAUS:
        p=np.clip(mu+np.clip(s/(np.maximum(n,1)+tau),-R,R)[leaf],0,1)
        opts.append((float(np.mean(abs(y[pv]-p[pv]))),tau,p))
    return min(opts,key=lambda z:(z[0],float('inf') if z[1] is None else z[1]))[1:]

def backoff(cats,mu,n,s,R,sd,keys,lookup,parent,roles=True,kappa=KAPPA,tau=30.):
    def shrunk(indices,prior):
        nn=float(n[indices].sum()); ss=float(s[indices].sum())
        support=max(nn-kappa*sd*math.sqrt(len(indices)),0.)
        w=support/(support+tau) if support+tau else 0.
        raw=float(np.clip(ss/max(nn,1.),-R,R))
        return float(np.clip(prior+w*(raw-prior),-R,R))
    root=shrunk(parent[('global',)],0.)
    sol={k[1]:shrunk(ix,root) for k,ix in parent.items() if k[0]=='solvent'}
    side={k:shrunk(ix,sol[k[2]]) for k,ix in parent.items() if k[0] in ('boryl','leaving')}
    # Build each input-category prediction once. No labels or true counts here.
    combinations, inverse=np.unique(cats[:,[0,1,2,5]],axis=0,return_inverse=True)
    delta=[]
    for b,l,pair,sv in combinations:
        prior=sol.get(sv,root)
        if roles:
            choices=[side[k] for k in [('boryl',b,sv),('leaving',l,sv)] if k in side]
            if choices:prior=float(np.mean(choices))
        i=lookup.get((pair,sv))
        delta.append(prior if i is None else shrunk(np.array([i]),prior))
    return np.clip(mu+np.array(delta)[inverse],0,1)

def query(y,mu,shards,leaf,L,R,ep,rng):
    arr=[]
    for own in shards:
        q=np.r_[np.bincount(leaf[own],minlength=L),
                np.bincount(leaf[own],weights=np.clip(y[own]-mu[own],-R,R)/R,minlength=L)].astype(float)
        if ep:q+=rng.normal(scale=SIGMA[ep]*np.sqrt(2),size=2*L)
        arr.append(q)
    return np.stack(arr)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scope',default='all');ap.add_argument('--repeats',type=int,default=10)
    ap.add_argument('--limit',type=int,default=0);ap.add_argument('--out',default='results');a=ap.parse_args()
    out=HERE/a.out;out.mkdir(exist_ok=True);(out/'replay').mkdir(exist_ok=True)
    y,cats=load_data();solv=cats[:,5];allrows=[];metadata=[]
    solv_index={s:i for i,s in enumerate(sorted(set(solv)))}
    si=np.array([solv_index[s] for s in solv])
    inputs=[SOURCE/'results/categorical_baselines/suzuki_hte_5760_normalized.csv',SOURCE/'results/substrate_component_mapping.csv',HERE/'实验方案.md',HERE/'public_reference_plan.json',Path(__file__)]
    accounting={str(ep):float(ndtr(1/(2*sig)-ep*sig)-np.exp(ep)*ndtr(-1/(2*sig)-ep*sig)) for ep,sig in SIGMA.items()}
    assert all(x<1e-5 for x in accounting.values())
    dump(out/'protocol.json',dict(sigma=SIGMA,analytic_gaussian_delta=accounting,epsilon_per_run=[2,4],delta=1e-5,
         adjacency='add/remove one record at a fixed client; public data and catalogue fixed',
         query='[counts, clipped residual/R sums]; L2 sensitivity sqrt(2); 4 independently noisy local releases',
         tau=30,kappa=KAPPA,noise_repetitions=a.repeats,selection='fixed candidate; flat/adaptive tau chosen on public validation only',
         source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
         caveats='public benchmark; grouped folds share training rows; separate query mechanisms/repeats require composition if jointly released; no LDP or institution-level claim'))
    mf=(out/'metrics.jsonl').open('w',encoding='utf-8');mdf=(out/'metadata.jsonl').open('w',encoding='utf-8')
    for fi,(fold,kind,seed,tr,test) in enumerate(outer_folds(cats,a.scope)):
      if a.limit and fi>=a.limit:break
      for scenario,weight in [('matched',1.),('strong_shift',.05)]:
        started=time.time();rng=np.random.default_rng(14310+seed)
        npublic=round(len(tr)*.2);nv=round(npublic*.2)
        if kind=='random' and scenario=='matched':
            # Same sampling rule as V2, no need for graph-model cache.
            order=np.random.default_rng(20261024+seed).permutation(tr);pv,pt=order[:nv],order[nv:npublic]
        else:
            w=np.where(solv[tr]=='DMF',weight,1.);w/=w.sum()
            public=rng.permutation(rng.choice(tr,npublic,replace=False,p=w));pv,pt=public[:nv],public[nv:]
        private=np.setdiff1d(tr,np.r_[pt,pv])
        # A public reference capacity is a fixed mechanism input, not the
        # observed private size. It stays unchanged under record add/remove.
        reference_plan=json.loads((HERE/'public_reference_plan.json').read_text(encoding='utf-8'))
        n_ref_public=int(reference_plan['reference_private_capacity'][fold])
        assert not (set(tr)&set(test)) and len(set(np.r_[pt,pv,private]))==len(tr)
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False);enc.fit(cats[pt]);x=enc.transform(cats)
        base=RandomForestRegressor(n_estimators=240,min_samples_leaf=1,max_features=1.,random_state=904+seed,n_jobs=1)
        base.fit(x[pt],y[pt]);mu=np.clip(base.predict(x),0,1)
        keys,lookup,leaf,L,parent=make_partition(cats,pt)
        R=float(np.clip(np.quantile(abs(y[pv]-mu[pv]),.9),.05,1))
        probs=np.full((4,4),.1);np.fill_diagonal(probs,.7)
        arng=np.random.default_rng(71630+seed);owner=np.array([arng.choice(4,p=probs[s]) for s in si])
        shards=[private[owner[private]==c] for c in range(4)]
        row0=dict(run_id=f'{fold}_{scenario}_public',fold=fold,kind=kind,scenario=scenario,method='public_RF',epsilon=None,repeat=0,**metrics(y,mu,test,solv))
        mf.write(json.dumps(row0,ensure_ascii=False)+'\n');allrows.append(row0)
        replay=out/'replay'/f'{fold}_{scenario}';replay.mkdir(exist_ok=True)
        np.savez_compressed(replay/'public_inputs.npz',public_prediction=mu,y_test=y[test],y_public_val=y[pv],pt=pt,pv=pv,private=private,test=test,cats=cats,R=np.array(R))
        for ep in (0,2,4):
          for rep in range(1 if ep==0 else a.repeats):
            rng=np.random.default_rng(secrets.randbits(128));client=query(y,mu,shards,leaf,L,R,ep,rng)
            n=client[:,:L].sum(0);s=client[:,L:].sum(0)*R;sd=0 if ep==0 else SIGMA[ep]*np.sqrt(8)
            pub_p=np.bincount(leaf[pt],minlength=L)/len(pt);expected=pub_p*n_ref_public
            variance=n_ref_public**2*pub_p*(1-pub_p)/len(pt)
            diff=n-expected;cut=KAPPA*np.sqrt(variance+sd*sd)
            adapt=np.maximum(expected+np.sign(diff)*np.maximum(abs(diff)-cut,0),0)
            tau,p=select_flat(y,pv,mu,leaf,n,s,R);taua,pa=select_flat(y,pv,mu,leaf,adapt,s,R)
            fixed=lambda nn:np.clip(mu+np.clip(s/(np.maximum(nn,1)+30),-R,R)[leaf],0,1)
            methods={'v4_flat':(p,tau),'v4_adaptive':(pa,taua),'flat_tau30':(fixed(n),30.),'adaptive_tau30':(fixed(adapt),30.),
                'role_backoff':(backoff(cats,mu,n,s,R,sd,keys,lookup,parent),30.),
                'backoff_no_role':(backoff(cats,mu,n,s,R,sd,keys,lookup,parent,roles=False),30.),
                'backoff_no_guard':(backoff(cats,mu,n,s,R,sd,keys,lookup,parent,kappa=0.),30.)}
            # A genuinely unseen pair has no evidence in the private training
            # data. A flat model must not turn pure unknown-bin noise into a
            # correction. Keep the raw version only as a diagnostic.
            for name,raw,tt in [('flat_unknown_zero',p,tau),('adaptive_unknown_zero',pa,taua)]:
                safe=raw.copy();safe[leaf==L-1]=mu[leaf==L-1];methods[name]=(safe,tt)
            for mode in ('global','solvent'):
                dkeys=[('ALL',)] if mode=='global' else [(z,) for z in sorted(set(cats[pt,5]))]
                dl={k:i for i,k in enumerate(dkeys)};dL=len(dkeys)+1
                dz=np.array([dl.get(('ALL',) if mode=='global' else (sv,),dL-1) for sv in solv])
                cq=query(y,mu,shards,dz,dL,R,ep,rng);cn=cq[:,:dL].sum(0);cs=cq[:,dL:].sum(0)*R
                dt,dp=select_flat(y,pv,mu,dz,cn,cs,R);methods['direct_'+mode]=(dp,dt)
            predstack=[];names=[]
            for method,(pred,chosen_tau) in methods.items():
                row=dict(run_id=f'{fold}_{scenario}_{method}_e{ep}_r{rep}',fold=fold,kind=kind,scenario=scenario,method=method,epsilon=ep,repeat=rep,tau=chosen_tau,leaves=L,**metrics(y,pred,test,solv))
                # Per-client domains and their errors are diagnostics, never used for selection.
                row['per_client_mae']={str(c):metrics(y,pred,test[owner[test]==c],solv)['mae'] for c in range(4) if np.any(owner[test]==c)}
                mf.write(json.dumps(row,ensure_ascii=False)+'\n');allrows.append(row)
                predstack.append(pred[test]);names.append(method)
            np.savez_compressed(replay/f'e{ep}_r{rep}.npz',counts_noisy=n,residual_sums_noisy=s,method_names=np.array(names),test_predictions=np.stack(predstack))
            if kind=='random' and seed==6 and scenario=='strong_shift' and ep==2 and rep==0:
                np.savez_compressed(out/'secagg_fixture.npz',client_dp_queries=client,public_prediction=mu,test=test,y_test=y[test],pv=pv,y_public_val=y[pv],leaf=leaf,R=np.array(R),cats=cats,pt=pt)
        meta=dict(fold=fold,kind=kind,scenario=scenario,public_train=len(pt),public_validation=len(pv),private=len(private),public_reference_N=n_ref_public,test=len(test),client_sizes=[len(z) for z in shards],leaves=L,R=R,
                  public_DMF=float(np.mean(solv[pt]=='DMF')),private_DMF=float(np.mean(solv[private]=='DMF')),
                  test_unknown_pair_fraction=float(np.mean(~np.isin(cats[test,2],cats[pt,2]))),seconds=time.time()-started)
        mdf.write(json.dumps(meta,ensure_ascii=False)+'\n');mf.flush();mdf.flush();metadata.append(meta)
        print(f'{fold} {scenario}: RF {row0["mae"]:.3f}; {time.time()-started:.1f}s',flush=True)
    mf.close();mdf.close();dump(out/'complete.json',dict(settings=len(metadata),metric_rows=len(allrows),unique_ids=len(set(z['run_id'] for z in allrows))))

if __name__=='__main__':main()
