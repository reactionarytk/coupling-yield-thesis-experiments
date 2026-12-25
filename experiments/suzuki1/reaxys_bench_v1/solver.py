"""Optional solver ablation on the identical TD2 kernel. Never updates the original fit."""
from match import td,H,D,read,checks,st,y,ids,L,store
import numpy as np,hashlib,pandas as pd
powers=[1,2,4,8,16,32,64]
def kblock(a,b):
    def m(n):return st.mat(n)[np.ix_(b,a)]
    A=m('A'); B=m('B'); S=.30*A+.30*B+.40*m('P');AB=A*B
    ii=np.ix_(st.recipe[b],st.recipe[a])
    c,e,l,q=td.components()
    E=e[ii];Hc=(.5*l+.5*q)[ii]
    return .15*S+.10*Hc+.45*S*Hc+.10*AB+.10*AB*Hc+.10*S*E
def nw(k,t):
    assert k.min()>=0 and np.isfinite(k).all()
    r=k.astype('d')
    r/=np.maximum(r.max(1,keepdims=True),1e-100)
    ans=[]
    for p in powers:
        if p>1:r*=r
        den=r.sum(1)
        v=r@t/np.maximum(den[:,None],1e-100)
        v[den==0]=t.mean(0)
        ans.append(st.heads(v)[:,:3])
    return np.stack(ans,axis=1)
def run(key):
    a,c,b,g,cv=checks(key)
    dest=H/('solver_'+key+'.npz')
    if dest.exists():return
    loss=np.zeros(len(powers))
    for fit,val in cv:
        m=nw(kblock(fit,val),st.outputs(y[fit]))
        loss+=np.abs(m[:,:,2]-y[val,None]).sum(0)
    loss/=len(a)
    j=int(loss.argmin())
    a=a[np.argsort(ids[a])]
    target=st.outputs(y[a])
    q=kblock(a,b)
    sm=nw(q,target)
    K=np.vstack([kblock(a,a),q])
    heads=st.heads(st.predict(K,.12,target,len(a)))
    path=td.O/('dec_'+key+'.npz')
    assert td.digest(path)==L['fitfiles'][path.name]
    prev=td.load('dec_'+key)
    delta=abs(heads[:,2]-prev['K'][len(c):]).max()
    assert delta<1e-4
    store(dest,b=b,NW1=sm[:,0,2],NWcv=sm[:,j,2],NWmean=sm[:,j,0],Kmean=heads[:,0],loss=loss,selected=powers[j],maxdiff=delta)
    print(key,powers[j],delta,flush=True)
if __name__=='__main__':
    rows=[]
    for key in read(D/'splits.json'):
        if key.startswith(('R90','B80')):continue
        run(key)
        with np.load(H/('solver_'+key+'.npz')) as z:
            rows.append(dict(split=key,power=int(z['selected']),Kmaxdiff=float(z['maxdiff']),**{'oof_mae_'+str(p):float(v) for p,v in zip(powers,z['loss'])}))
    assert len(rows)==30
    pd.DataFrame(rows).to_csv(D/'solver_oof.csv',index=False)
