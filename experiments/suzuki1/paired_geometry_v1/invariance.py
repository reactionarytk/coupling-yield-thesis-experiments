"""Post-hoc, yield-blind diagnostics. Reconstruct the two paired scalars without prediction labels."""
from geometry import *
from scipy.stats import spearmanr

def main():
    read_xyz()
    with np.load(out/'features.npz') as z:
        ix=np.flatnonzero(z['common'])
        features=z['feat'][ix,1,:].astype(float)
        raw=np.flatnonzero(z['original'])
    def approved(a):
        result=[]
        for key,(t,c,v,g,banks) in plans.items():
            if key.startswith('product_scaffold'):
                result.extend(v[roles(key,0,t,v)[v]].tolist())
        return np.isin(a,result)
    sel=approved(ix)
    ix,features=ix[sel],features[sel]
    raw=raw[approved(raw)]
    required={s for j in raw for s in p[j] if data(s)[0]==1}
    skipped=[(data(s)[0],data(s)[1].get('force_field')) for j in set(raw)-set(ix) for s in p[j] if data(s)[0]!=0 and s not in updated]
    errors=Counter()
    for n,j in enumerate(ix):
        a,b=parts(j)
        v=md((a,b))
        errors['roundtrip']=max(errors['roundtrip'],float(abs(v-features[n,-2:]).max()))
        errors['swap']=max(errors['swap'],float(abs(v-md((b,a))).max()))
        a2=(a[0]*[-1,-1,1],a[1])
        errors['axis_sign']=max(errors['axis_sign'],float(abs(v-md((a2,b))).max()))
    assert errors['swap']<1e-10 and errors['axis_sign']<1e-10 and errors['roundtrip']<1e-6
    labels='ortho_B ortho_L count_B count_L volume_B volume_L forward_B forward_L Cl Br I ortho_product ortho_max volume_product volume_max forward_product forward_max'.split()
    corr={}
    for col,name in [(-2,'M'),(-1,'D')]:
        corr[name]={k:float(spearmanr(features[:,col],features[:,i]).statistic) for i,k in enumerate(labels) if np.ptp(features[:,i])>0}
    diag=dict(n=len(ix),pairs=len({p[j] for j in ix}),both_ortho=int((features[:,:2].min(1)>0).sum()),
        force_fields=dict(Counter(data(s)[1]['force_field'] for s in required)),unresolved=dict(Counter(str(x) for x in skipped)),
        errors=dict(errors),spearman=corr,rho_MD=float(spearmanr(features[:,-2],features[:,-1]).statistic),
        distinct_4dp=[int(len(np.unique(features[:,i].round(4)))) for i in [-2,-1]])
    export(HERE/'invariance.json',diag)
    print({k:v for k,v in diag.items() if k!='spearman'},[(k,max(v.items(),key=lambda a:abs(a[1]))) for k,v in corr.items()])
if __name__=='__main__':main()
