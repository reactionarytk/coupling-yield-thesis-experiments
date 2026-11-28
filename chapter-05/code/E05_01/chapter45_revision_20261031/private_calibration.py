"""Server-only postprocessing: no private labels, categories, or true N inputs."""
import math
import numpy as np

def role_backoff(cats,mu,n,s,R,sd,keys,lookup,parent,roles=True,kappa=1.645,tau=30.):
    def shrunk(indices,prior):
        nn=float(n[indices].sum());ss=float(s[indices].sum())
        support=max(nn-kappa*sd*math.sqrt(len(indices)),0.)
        w=support/(support+tau) if support+tau else 0.
        raw=float(np.clip(ss/max(nn,1.),-R,R))
        return float(np.clip(prior+w*(raw-prior),-R,R))
    root=shrunk(parent[('global',)],0.)
    sol={k[1]:shrunk(ix,root) for k,ix in parent.items() if k[0]=='solvent'}
    side={k:shrunk(ix,sol[k[2]]) for k,ix in parent.items() if k[0] in ('boryl','leaving')}
    combinations,inverse=np.unique(cats[:,[0,1,2,5]],axis=0,return_inverse=True);delta=[]
    for b,l,pair,sv in combinations:
        prior=sol.get(sv,root)
        if roles:
            choices=[side[k] for k in [('boryl',b,sv),('leaving',l,sv)] if k in side]
            if choices:prior=float(np.mean(choices))
        i=lookup.get((pair,sv));delta.append(prior if i is None else shrunk(np.array([i]),prior))
    return np.clip(mu+np.array(delta)[inverse],0,1)

def server_predictions(mu,cats,n,s_normalized,R,keys,parent,public_prob,public_train_n,
                       n_ref_public,sigma,active_clients,tau=30.):
    """s_normalized is the protected sum of residual/R contributions."""
    lookup={tuple(k):i for i,k in enumerate(keys)};L=len(keys)+1
    assert len(n)==len(s_normalized)==L
    assert public_train_n>0 and n_ref_public>=0 and active_clients>=1
    leaf=np.array([lookup.get((r[2],r[5]),L-1) for r in cats])
    s=np.asarray(s_normalized)*R
    sd=float(sigma)*math.sqrt(2*active_clients)
    expected=public_prob*n_ref_public
    variance=n_ref_public**2*public_prob*(1-public_prob)/public_train_n
    d=n-expected;cut=1.645*np.sqrt(variance+sd*sd)
    adjusted=np.maximum(expected+np.sign(d)*np.maximum(abs(d)-cut,0),0)
    def flat(counts):
        p=np.clip(mu+np.clip(s/(np.maximum(counts,1)+tau),-R,R)[leaf],0,1)
        p[leaf==L-1]=mu[leaf==L-1]
        return p
    out={'public':np.clip(mu,0,1),'flat':flat(n),'adaptive':flat(adjusted)}
    for name,roles,kappa in [('role_backoff',True,1.645),('no_role',False,1.645),
                             ('no_guard',True,0.),('no_role_no_guard',False,0.)]:
        out[name]=role_backoff(cats,mu,n,s,R,sd,keys,lookup,parent,roles=roles,kappa=kappa,tau=tau)
    return out

def choose_on_public_validation(predictions,y_public,n_public):
    names=('public','flat','adaptive','role_backoff')
    selected=min(names,key=lambda k:float(np.mean(abs(predictions[k][:n_public]-y_public))))
    return selected,predictions[selected]
