"""Paired fixed-fit inference, with the same group draws for all contrasts within a split."""
from base import *
from sklearn.metrics import r2_score
P=read(D/'protocol.json')
role=['R0','R1','R2','R2n','R3','R4','R4f','R5','R6']
kern=['K0','K1','K2','Kadd','K3','K4','K4c','K5','K6','K7','K8','K9','K10','Hay','HaySVR','K6SVR','RF','ST']
pc=[(i,'R4') for i in role if i!='R4']+[(j,'R3') for j in ['R0','R1','R2','R2n','R6']]+[('R5','R6')]
kc=[(i,'K6') for i in kern if i!='K6']+[('HaySVR','K6SVR'),('HaySVR','Hay'),('K6SVR','K5'),('K3','K5'),('K2','K5'),('K9','K5'),('K10','K5'),('RF','K5'),('K4c','Hay'),('K4','K5'),('K0','K5'),('K1','K5')]
def summarize(s,k,names,idx,z,sw):
    y=td.y[idx]
    rows=[]
    for j,name in enumerate(names):
        err=z[:,j]-y
        r=dict(split=s,fold=k,method=name,n=len(idx),mae=np.mean(abs(err)),rmse=np.mean(err**2)**.5,r2=r2_score(y,z[:,j]),bias=np.mean(err))
        if sw is not None:
            dx=abs(sw[:,j]-z[:,j])
            r.update(swap_mae=dx.mean(),swap_max=dx.max(),swap_changed=sum(dx>1e-6),swapped_test_mae=np.mean(abs(sw[:,j]-y)))
        rows.append(r)
    return rows
def bands(delta,boot):
    lo2,lo,hi,hi2=np.quantile(boot,[.025/3,.025,.975,1-.025/3],axis=0)
    return dict(delta=delta,lo=lo,hi=hi,low_adj=lo2,high_adj=hi2)
def measure(s,stage,rng):
    isrole=(stage==1)
    names,pairs=(role,pc) if isrole else (kern,kc)
    c=[names.index(x) for x,y in pairs]
    d=[names.index(y) for x,y in pairs]
    folds=[];idx=[];zs=[];ss=[];flags=[];gg=0
    by=s in ['recipe','product_scaffold']
    boot=np.zeros((3000,3,len(pairs)+1));per=[]
    for k in [key for key in keys if key[:-2]==s]:
        a,_,b,g,_=checks(k)
        m=np.load(O/(('orient_' if isrole else 'kernel_')+k+'.npz'))
        assert np.array_equal(m['idx'],b)
        z=np.column_stack([m[n] for n in names])
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=100
        sw=np.column_stack([m['swap_'+n] for n in names]) if isrole else None
        folds.extend(summarize(s,k[-1],names,b,z,sw))
        if isrole:ss.append(sw)
        idx.append(b);zs.append(z)
        e=abs(z-td.y[b,None])
        delta=e[:,c]-e[:,d]
        per.append(delta.mean(0))
        q=st.scf if s=='recipe' else st.recipe
        novel=~np.isin(q[b],q[a]);flags.append(novel)
        un,v=np.unique(g[b],return_inverse=True);ng=len(un);gg+=ng
        r=np.c_[delta,np.ones(len(b))]
        parts=[r]+([r*novel[:,None],r*(~novel)[:,None]] if by else [])
        tab=np.zeros((ng,r.shape[1]*len(parts)))
        np.add.at(tab,v,np.concatenate(parts,axis=1))
        for start in range(0,3000,100):
            draw=rng.integers(0,ng,(100,ng))
            cnt=np.bincount((draw+np.arange(100)[:,None]*ng).ravel(),minlength=ng*100).reshape(100,ng)
            boot[start:start+100,:len(parts)]+=(cnt@tab).reshape(100,len(parts),-1)
    idx=np.concatenate(idx);zs=np.vstack(zs);flags=np.concatenate(flags)
    assert len(set(idx))==len(idx)
    pooled=summarize(s,'pooled',names,idx,zs,np.vstack(ss) if isrole else None)
    e=abs(zs-td.y[idx,None])
    delta=e[:,c]-e[:,d]
    draws=boot[:,:3 if by else 1]
    assert draws[:,:,-1].min()>0
    draws=draws[:,:,:-1]/draws[:,:,[-1]]
    ci=[];sub=[]
    for j,(a,b) in enumerate(pairs):
        primary=(s=='recipe' and (a,b) in [('R2','R4'),('R3','R4'),('K5','K6')])
        row=dict(split=s,ref=a,method=b,primary=int(primary),n=len(idx),groups=gg,positive_folds=int((np.array(per)[:,j]>0).sum()))
        ci.append({**row,**bands(delta[:,j].mean(),draws[:,0,j])})
        if by:
            diff=delta[flags,j].mean()-delta[~flags,j].mean()
            sub.append(dict(split=s,ref=a,method=b,additional_unseen='scaffold' if s=='recipe' else 'recipe',
                n_unseen=flags.sum(),n_seen=sum(~flags),gain_unseen=delta[flags,j].mean(),gain_seen=delta[~flags,j].mean(),
                **bands(diff,draws[:,1,j]-draws[:,2,j])))
    return pooled,folds,ci,sub
def run(stage):
    rng=np.random.default_rng(P['seed'])
    allrows=[measure(s,stage,rng) for s in splits]
    prefix='role_' if stage==1 else ''
    for col,file in enumerate(['metrics','fold_metrics','paired','by_support']):
        rows=sum([r[col] for r in allrows],[])
        table(D/(prefix+file+'.csv'),[{k:round(v,8) if isinstance(v,float) else v for k,v in r.items()} for r in rows])
    for row in allrows[0][2]:
        if row['primary']:print(row)
if __name__=='__main__':run(int(sys.argv[1]))
