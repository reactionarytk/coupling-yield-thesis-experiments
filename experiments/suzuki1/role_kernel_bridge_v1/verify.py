"""Check the cached cross-side fingerprint geometry and verify fitted predictions from numeric checkpoints."""
from base import *
def check_fingerprints():
    a,b,p=[gm.whole[:,j:j+1024].astype('d') for j in (0,1024,2048)]
    worst=0
    for x,y,z in [(a,a,'A'),(b,b,'B'),(p,p,'P'),(a,b,'AB')]:
        v=st.mat(z)
        for l in range(0,len(ids),256):
            xx=x[l:l+256]
            num=(xx@y.T).toarray()
            den=np.asarray(xx.sum(1))+np.asarray(y.sum(1)).T-num
            calc=num/np.maximum(den,1)
            worst=max(worst,float(abs(calc-v[l:l+xx.shape[0]]).max()))
    assert worst<1e-7,worst
    print('verified cached similarities',worst,flush=True)
    return worst
def basis(a,q):
    def mat(x):return st.mat(x)[np.ix_(q,a)].astype(float)
    A,B,P=map(mat,'ABP')
    ri=np.ix_(st.recipe[q],st.recipe[a])
    C,E,L,Q=td.components()
    j=st.jac[np.ix_(st.reagent[q],st.reagent[a])].astype(float)
    z=np.exp(-5*np.abs(st.temp[q,None]-st.temp[a]))*st.ok[q,None]*st.ok[a]*(st.typ[q,None]==st.typ[a])
    H=.25*C[ri].astype(float)+.125*E[ri]+.075*j+.05*z.astype(float)+.5*Q[ri].astype(float)
    return A,B,P,H,E[ri].astype(float)
def independent():
    import haywood
    lock=read(D/'validation.json')
    assert all(digest(O/name)==s for name,s in lock['frozen'].items())
    worst=0;nr=0;swap=0
    for k in keys:
        u,c,b,g,cv=checks(k)
        m=np.load(O/('kernel_'+k+'.npz'))
        w=np.load(O/('weights_'+k+'.npz'))
        o=np.load(O/('orient_'+k+'.npz'))
        a=w['train']
        assert np.array_equal(a,u[np.argsort(ids[u])]) and np.array_equal(m['idx'],b)
        A,B,P,H,E=basis(a,b)
        S=(3*A+3*B+4*P)/10
        K=(S*15+10*H+45*S*H+10*A*B+10*A*B*H+10*S*E)/100
        L=(S+H+2*S*H)/4
        W=haywood.extra()[0]
        U=A*B*P*W[np.ix_(st.recipe[b],st.recipe[a])]
        for name,Z in [('K6',K),('K5',L),('Hay',U)]:
            v=st.heads(Z@w[name]+w['mu'])[:,2]
            worst=max(worst,float(abs(v-m[name]).max()));nr+=1
        if k.startswith('recipe_'):assert E.max()==0
        if k.endswith('_1'):
            # Direct enumeration of independent permutations on a sampled training submatrix.
            x=a[:180]
            A,B,P,H,E=basis(x,x)
            C=st.mat('AB')[np.ix_(x,x)].astype(float)
            z=np.load(O/('role_'+k+'.npz'))['flags'][x,0]
            def kernel(A,B):
                S=.3*(A+B)+.4*P
                return .15*S+.1*H+.45*S*H+.1*A*B+.1*A*B*H+.1*S*E
            U=kernel(A,B);V=kernel(C,C.T)
            W=np.zeros_like(U)
            for i,M,N in [(1,U,V),(-1,V,U)]:
                W+=(1+i*z[:,None])*.25*((1+z[None,:])*M+(1-z[None,:])*N)
            assert np.linalg.eigvalsh(W).min()>-1e-5
            swap=max(swap,float(np.max(abs(W-(U+V)/2-(U-V)/2*z[:,None]*z[None,:]))))
    assert swap<1.e-12 and worst<1.e-5,(swap,worst)
    return dict(cpu_readbacks=nr,cpu_max_abs=worst,enumeration_max=swap,files=len(lock['frozen']))
if __name__=='__main__':
    v=check_fingerprints()
    if len(sys.argv)==1:
        r=independent()
        r.update(fingerprint_max=v,cells=4*len(ids)**2)
        save(D/'independent.json',r)
        print(r)
