"""Prespecified scaffold-only RF checks. Fit donors only, never using labels."""
import numpy as np
from train import *
import geometry as gm
from collections import defaultdict, Counter
from functools import lru_cache
from rdkit import Chem
@lru_cache(maxsize=50000)
def wrong(s,c,t,h):
    return gm.md((gm.get_part(s,c,0,True),gm.get_part(t,h,1,True)))
def swap(j):
    s,t=p[j];a,h=map(int,gm.ce[j,:,0])
    choice=gm.sites(t); rank,hal=choice[h]
    options=sorted((r,w) for w,(r,x) in choice.items() if r!=rank and x==hal and gm.crowd(gm.data(t)[2],w)!=None)
    for _,w in options:
        if gm.get_part(t,w,1,True) is not None:return wrong(s,a,t,w)
    return None
def candidates(a,jj):
    # One vote per leaving substrate & anchor; match substitution count and halogen, then size.
    pool=defaultdict(dict)
    def key(j):return (int(feat[j,1,1]),np.argmax(feat[j,1,8:11]))
    for j in a:pool[key(j)][(p[j][1],int(gm.ce[j,1,0]))]=int(feat[j,1,3])
    by_site={}
    lists=[]
    for j in jj:
        idx=(p[j][1],int(gm.ce[j,1,0]))
        if idx not in by_site:
            n=int(feat[j,1,3])
            vals=[(abs(m-n),s,c) for (s,c),m in pool[key(j)].items() if s!=idx[0]]
            vals.sort()
            by_site[idx]=[(s,c) for d,s,c in vals if d==vals[0][0]]
        lists.append(by_site[idx])
    return lists
def work():
    gm.read_xyz()
    with np.load(out/'target.npz') as f:
        assert np.array_equal(f['idx'],ids)
        product=f['values']
    for key,(tr,cal,te,g,_) in sorted(plans.items()):
        if not key.startswith('product_scaffold'):continue
        fname='ctrl_'+key+'.npz'
        if (out/fname).exists():continue
        _,site,_,ok=design(key,0,tr,te)
        jj=np.r_[tr,te][ok];n=ok[:len(tr)].sum()
        zz=site[ok];actual=feat[jj,1].copy()
        def run(x,select=None):
            if select is None:select=np.ones(len(jj),bool)
            m=int(select[:n].sum())
            return predict('RF',524,join(zz[select],block(x[select])),m,y[jj[:n][select[:n]]])
        target=product[jj]
        good=np.isfinite(target).all(1)
        flat=actual.copy();flat[:,-2:]=0
        pp0=run(np.column_stack((flat,target)),good)
        pp1=run(np.column_stack((actual,target)),good)
        simple=actual.copy();simple[:,11:]=0
        no_interaction=run(simple)
        true=run(actual)
        alt=actual.copy();changed=np.zeros(len(jj),bool)
        for i,j in enumerate(jj):
            if kinds[j]<2: continue
            z=swap(j)
            if z is not None:
                alt[i,-2:]=z;changed[i]=True
        site_pred=run(alt)
        pool=candidates(jj[:n],jj)
        possible=np.array([len(c)>0 for c in pool])
        true_m=run(actual,possible) if not possible.all() else true
        rng=np.random.default_rng(524+int(key[-1]))
        errors=[];fractions=[]
        for repeat in range(10):
            fake=actual.copy()
            for i,j in enumerate(jj):
                c=pool[i]
                if not c:continue
                t,h=c[rng.integers(len(c))]
                assert p[j][1]!=t
                fake[i,-2:]=wrong(p[j][0],int(gm.ce[j,0,0]),t,h)
            errors.append(run(fake,possible))
            fractions.append(np.mean((fake[possible,-2:]!=actual[possible,-2:]).any(1)))
        save(fname,b=jj[n:],prodmask=good[n:],pp0=pp0,pp1=pp1,without=no_interaction,flat=run(flat),correct=true,
             moved=changed[n:],site=site_pred,matched=possible[n:],correct_m=true_m,wrong=np.array(errors),changed=np.array(fractions),
             site_train=int(changed[:n].sum()),donor_fit_ids=jj[:n])
        print(key,'target',len(pp0),'alternative',int(sum(changed[n:])),'wrong',len(true_m),flush=True)
if __name__=='__main__':work()
