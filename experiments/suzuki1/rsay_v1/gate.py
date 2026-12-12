"""P4. Fit on nested development banks, then lock models and test weights."""
from complement import *
from scipy.optimize import minimize,LinearConstraint

features={'F2':generic,'F3':generic+role+site,'F4':full,'F5':generic+role+['JG']}

def coefficients(tr,cols,gamma):
    truth=tr.y.ge(80).astype(float)
    A=np.asarray(tr.A+gamma*(truth-tr.pg)*(tr.pl-tr.pg))
    B=np.asarray(tr.B+gamma*(tr.pl-tr.pg)**2)
    a0=np.clip(A.sum()/max(B.sum(),1e-15),0,1)
    if not cols:return float(a0)
    scale=StandardScaler().fit(tr[cols])
    X=np.column_stack([np.ones(len(A)),scale.transform(tr[cols])])
    pen=np.eye(X.shape[1])*.001
    pen[0,0]=0
    Q=(X.T*B)@X/len(A)+pen
    c=X.T@A/len(A)
    fit=minimize(lambda u:100*(u@Q@u-2*c@u),np.r_[a0,np.zeros(X.shape[1]-1)],
                 jac=lambda u:200*(Q@u-c),method='SLSQP',constraints=[LinearConstraint(X,0.,1.)],
                 options={'ftol':1e-10,'maxiter':200})
    assert fit.success and (X@fit.x).min()>-1e-6 and (X@fit.x).max()<1+1e-6,fit.message
    return dict(cols=cols,scale=scale,coef=fit.x,gamma=gamma)

def predict(model,d):
    if np.isscalar(model):return np.full(len(d),float(model))
    u=model['coef']
    return np.clip(u[0]+model['scale'].transform(d[model['cols']])@u[1:],0,1)

def median_blend(tr):
    gap=(tr.L-tr.G).values
    z=gap!=0
    if not z.any():return 0.
    vals=(tr.y-tr.G).values[z]/gap[z]
    order=np.argsort(vals)
    wt=np.abs(gap[z][order])
    return float(np.clip(vals[order[np.searchsorted(wt.cumsum(),wt.sum()/2)]],0,1))

def fit_all(tr):
    models={'F0':0.,'F1':coefficients(tr,[],0),'point':median_blend(tr)}
    for label,cols in features.items():models[label]=coefficients(tr,cols,0)
    for j,gamma in enumerate(CFG['p3_p4']['gamma'][1:],1):
        models['target'+str(j)]=coefficients(tr,full,gamma)
    return models

def train(key):
    a,cal,b,g,banks=db.plans[key]
    vals=[]; rows=[]
    for i,(u,v) in enumerate(banks,1):
        tr,va=cross(key,i)
        assert np.array_equal(v,va.idx)
        grid,G,L=cdfs(*pair_weights((key,i,u,v)),db.y[u])
        for arm,model in fit_all(tr).items():
            alpha=predict(model,va)
            q=quant(grid,G+alpha[:,None]*(L-G),.5) if arm!='point' else va.G+alpha*(va.L-va.G)
            crps=(va.cg+va.B*alpha**2-2*va.A*alpha).mean()
            brier=((va.pg+alpha*(va.pl-va.pg)-(va.y>=80))**2).mean()
            rows.append(dict(key=key,bank=i,arm=arm,n=len(v),MAE=np.abs(q-va.y).mean(),
                         CRPS=crps if arm!='point' else np.nan,Brier=brier if arm!='point' else np.nan,
                         alpha=alpha.mean(),zero=(alpha<=1e-8).mean()))
        vals.append(va)
    t=pd.DataFrame(rows)
    scores=t[['MAE','CRPS','Brier']].mul(t.n,axis=0).groupby(t.arm).sum()/len(a)
    targets=['F4','target1','target2']
    j=min(range(3),key=lambda j:scores.loc[targets[j],'Brier'])
    delta=scores.loc['F1']-scores.loc['F4']
    h=scores.loc['F0','Brier']-scores.loc[targets[j],'Brier']
    decision=dict(key=key,gamma=CFG['p3_p4']['gamma'][j],arm=targets[j],mae_gain=delta.MAE,crps_gain=delta.CRPS,
                  brier_gain=h,pass_mae=delta.MAE>=.05,pass_crps=delta.CRPS>=.0005,pass_brier=h>=.001)
    fulltr=pd.concat(vals,ignore_index=True)
    assert sorted(fulltr.idx)==sorted(a) and not set(g[a])&set(g[np.r_[cal,b]])
    obs=load_bank(key,0)
    assert not set(['A','y','dm','dc','db','cl','cg']).intersection(obs)
    models=fit_all(fulltr)
    alpha={m:predict(mod,obs) for m,mod in models.items()}
    alpha['target']=alpha[targets[j]]
    return dict(decision=decision,alpha=alpha,models=models,rows=rows)

def main():
    results=[]
    for key in db.setup():
        name=f'p4/{key}.pkl'
        if not (P/name).exists():put(name,train(key))
        z=get(name)
        for m,mod in z['models'].items():
            assert np.allclose(z['alpha'][m],predict(mod,load_bank(key,0)))
        results.append(z)
    d=pd.DataFrame([m['decision'] for m in results])
    d.to_csv('p4_decisions.csv',index=False)
    pd.DataFrame([r for m in results for r in m['rows']]).to_csv('p4_validation.csv',index=False)
    from figures import chart
    chart(d.groupby(d.key.str[:-2])[['pass_mae','pass_crps','pass_brier']].sum(),
          'Development thresholds reached (no further expansion)','Outer fits, out of five','p4.png')
if __name__=='__main__':main()
