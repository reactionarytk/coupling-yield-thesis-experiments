"""Matched KRR controls and counterfactuals for the exact same 33-column prediction bank."""
import numpy as np
from pathlib import Path
import sys,os,json,time,hashlib
from sklearn.model_selection import KFold
from scipy.linalg import solve
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'transfer_decision_v2'))
import fit_td as td
from fit_td import checks,load,digest,read,co,st,gm,y,ids
H=Path(os.environ['BENCH'])
F=np.load(H/'features.npy')
L=read(td.D/'lock.json')
def store(f,**out):
    for key,z in out.items():assert np.isfinite(z).all(),key
    with f.with_suffix('.part').open('wb') as h:np.savez_compressed(h,**out)
    f.with_suffix('.part').replace(f)
def same_x(a,b):
    # Coarse + scaled ligand, same values and scope as the feedforward model.
    z=F[np.r_[a,b]];n=len(a)
    x=z[:,4:1028]
    w=np.c_[np.eye(6)[z[:,2].astype(int)-1],np.eye(7)[z[:,0].astype(int)-1],(z[:,3]-90)/100,z[:,1028:]]
    def tn(x):
        ss=x.sum(1)
        v=x@x[:n].T
        return v/np.maximum(1,ss[:,None]+ss[None,:n]-v)
    s=(tn(x[:,:512])+tn(x[:,512:]))*.5
    dist=np.zeros_like(s)
    for q in w.T:dist+=(q[:,None]-q[None,:n])**2
    c=np.exp(-.5*dist)
    target=st.outputs(y[a])
    def h(m):return st.heads(st.predict(m,.12,target,n))
    add=h(.5*(s+c));joint=h(.25*(s+c)+.50*s*c)
    X=np.column_stack([w,x]).astype('d')
    X-=X[:n].mean(0);Y=y[a];m=Y.mean()
    coef=solve(X[:n].T@X[:n]+.12*np.eye(X.shape[1]),X[:n].T@(Y-m),assume_a='pos')
    return dict(Xridge=(X[n:]@coef+m).clip(0,100),Xadd=add[:,2],Xjoint=joint[:,2],Xmean=joint[:,0])
def predict_bank(a,b,j,dev):
    def chosen(z,t):return np.array(st.greedy(z,lambda v:abs(v-t[:,None]).mean(0)))
    w=dev[:,:,:3].reshape(len(j),-1)
    chosen12=chosen(w,y[j]);best=np.argmin(abs(w-y[j,None]).mean(axis=0));assert chosen12[0]==best
    aa=a[np.argsort(ids[a])]
    test=st.bank(aa,b)[0][:,:,:3].reshape(len(b),-1)
    return dict(ST=test[:,chosen12].mean(1),single=test[:,best],equal=test.mean(1),
        choices=chosen12,bank=test)
def outer(k):
    f=H/('bank_'+k+'.npz')
    if f.exists():return
    t=time.time();z=np.load(H/('part_'+k+'.npz'));a,b=z['a'],z['b']
    if not k.startswith(('R90','B80')):
        u,c,v,g,cv=checks(k)
        assert np.array_equal(u,a) and np.array_equal(b,v)
        dev=load('dev_'+k,True)
        j=dev['idx']
        assert np.array_equal(j,np.concatenate([val for fit,val in cv]))
        out=predict_bank(a,b,j,dev['z'])
        assert np.array_equal(out['choices'],dev['choice'])
        fdec='dec_'+k+'.npz'
        assert digest(td.O/fdec)==L['fitfiles'][fdec]
        dec=load('dec_'+k)
        assert np.array_equal(dec['idx'][len(c):],b)
        assert np.max(abs(out['ST']-dec['ST'][len(c):]))<1e-4
        for name in ['ST','K','Kadd','Klinear','RF','J','STprob']:out[name]=dec[name][len(c):]
    else:
        # Supplemental training on the authors' partitions, without any calibration pool.
        cv=KFold(n_splits=4,shuffle=True,random_state=524)
        vals=[];indices=[]
        for i,j in cv.split(a):
            tr,va=a[i],a[j]
            assert set(tr).isdisjoint(va)
            vals.append(st.bank(tr[np.argsort(ids[tr])],va)[0]);indices.append(va)
        out=predict_bank(a,b,np.concatenate(indices),np.vstack(vals))
        q=td.calc(a,b,True)
        out.update(K=q['r'][:,2],Kadd=q['Kadd'])
    out.update(same_x(a,b))
    store(f,b=b,**out);print('bank',k,round(time.time()-t,2),flush=True)
def common(k):
    src=H/('Rea_'+k+'.npz');f=H/('Common_'+k+'.npz')
    if not src.exists() or f.exists():return
    z=np.load(src);a,b=z['a'],z['b']
    q=td.calc(a,b,True)
    store(f,b=b,a=a,K=q['r'][:,2],Kadd=q['Kadd'])
    print('common',k,flush=True)
if __name__=='__main__':
    keys=list(read(D/'splits.json'))
    for k in keys[int(sys.argv[2])::int(sys.argv[3])]:
        (common if sys.argv[1]=='common' else outer)(k)
