"""Frozen pool inference. Only fitting-library yields enter empirical distributions."""
from scay import *
import structures as st
from retrieval import Library

def flags_for(a,b,package):
    st.ra.match_without_explicit_hydrogens=lambda rx,t:st.memo(rx,t.reaction_smarts[0])
    flags=np.zeros((len(db.rows),3),bool)
    for j in np.r_[a,b]:
        r=db.rows[j]
        out=role_output(r,package)
        ok=r['unambiguous_boron'] and None not in out['correct']
        flags[j]=[out['role_status']=='learned',tuple(out['pair'])!=r['role_pair'],ok]
        if ok:assert [out['correct'][out['pair'].index(s)] for s in r['role_pair']]==db.centers[j,:,0].tolist()
    return flags

def weights(a,b,flags,config):
    d,z,k,_=config
    lib=Library.__new__(Library)
    lib.a,lib.b,lib.flags=a,b,flags
    lib.A=db.sub('A',b,a);lib.B=db.sub('B',b,a)
    lib.common=.2*(db.sub('P',b,a)+db.sub('C',b,a))
    lib.valid=flags[b,2,None]&flags[a,2]
    return choose_weights(lib.score(d,z),*CFG['p2']['kernel'][k])[0].astype('f').astype(float)

def observable(a,b,flags,g,l):
    ok=flags[:,2]
    whole=db.support(db.sub('A',b,a),db.sub('B',b,a))
    local=db.support(db.sub('L000',b,a),db.sub('L010',b,a),ok[b,None]&ok[a])
    seen=((db.entities[b,None,:]==db.entities[a])&db.unique[b,None,None]&db.unique[a,None]).any(1)
    d=pd.DataFrame(np.column_stack([whole,local,seen,ok[b]]).astype('f'),
                 columns=['Gleft','Gright','Gjoint','JG','Lleft','Lright','Ljoint','JL','seenA','seenB','valid'])
    y=db.y[a]
    grid,G,L=cdfs(g,l,y)
    for name,w,f in [('G',g,G),('L',l,L)]:
        d[name+'ess']=ess(w)
        d[name+'sd']=np.sqrt(np.maximum(0,w@(y*y)-(w@y)**2))/100
        for j,side in enumerate('AB'):d[name+side+'ess']=ess(project(w,db.entities[a,j]))
        d['p'+name.lower()]=np.clip(p80(grid,f),0,1)
        d[name]=quant(grid,f,.5)
    d['overlap']=g.minimum(l).sum(1).A1
    d['diff']=abs(d.G-d.L)/100
    d['B']=(L-G)**2@np.diff(np.r_[grid,100])/100
    d['idx']=b
    return d,grid,G,L

def frame(obs,grid,G,L,alpha,z):
    b=obs.idx.values
    d=obs[['idx','Gleft','Gright','Gjoint','Lleft','Lright','Ljoint','valid','diff']].copy()
    d['id']=db.ids[b]
    for name,t in z.items():d[name]=t
    for name,f in [('Q',G),('R3',L)]+[(m,G+u[:,None]*(L-G)) for m,u in alpha.items()]:
        d[name]=quant(grid,f,.5)
        d['p'+name]=np.clip(p80(grid,f),0,1)
        d['width'+name]=quant(grid,f,.9)-quant(grid,f,.1)
    d['gap']=d['diff']*100
    return d

def cal_test(k,a,b,t):
    models=get(f'p1/models/{k}.pkl')
    selected=get(f'p1/choice/{k}.pkl')
    u,v=matrix(a,b)
    for name,m in [('RF','historical'),('tuned',selected['RF']),('Qmean','rf0')]:
        t[name]=models[m].predict(v)
    for m in ['RFclass','XGBclass']:t['p'+m]=models[m].predict_proba(v)[:,1]
    g=forest_weights(models['rf0'],u,v).astype('f').astype(float)
    _,_,flags,pkg=get(f'p0/roles/{k}-0.pkl')
    f=flags_for(np.array([],int),b,pkg)
    flags[b]=f[b]
    l=weights(a,b,flags,get(f'p2/library/{k}-0.pkl')['main'])
    obs,grid,G,L=observable(a,b,flags,g,l)
    info=get(f'p4/{k}.pkl')
    alpha={m:predict(info['models'][m],obs) for m in ['F1','F2','F4',info['decision']['arm']]}
    alpha['target']=alpha[info['decision']['arm']]
    return frame(obs,grid,G,L,alpha,t),(g,l,flags)

def outer(key):
    a,c,b,group,banks=db.plans[key]
    assert not set(group[a])&set(group[c]) and not set(group[b])&set(group[np.r_[a,c]])
    path=f'p0/{key}.pkl'
    if (S/path).exists():return
    cal,art=cal_test(key,a,c,{})
    obs=load_bank(key,0)
    grid,G,L=cdfs(*pair_weights((key,0,a,b)),db.y[a])
    bag=get('p5/'+key+'.pkl')
    alpha=get(f'p4/{key}.pkl')['alpha']
    d=frame(obs,grid,G,L,{m:alpha[m] for m in ['F1','F2','F4','target']},{'RF':bag['all','historical'].point,
           'tuned':bag['all','RF'].point,'Qmean':bag['all','Qmean'].point,
           **{'p'+m:bag['all',m].p for m in ['RFclass','XGBclass']}})
    for m in ['Q','R3','F1','F2','F4','target']:
        t=bag['all','F0' if m=='Q' else m]
        assert np.allclose(t.point,d[m]) and np.allclose(t.p,d['p'+m])
    for sel,old in zip(selectors,['historical','RFclass','XGBclass','F0','F1','F2','target']):
        assert np.array_equal(mask(d,sel),bag['all',old].selected)
    assert np.array_equal(d.idx,b) and np.array_equal(cal.idx,c)
    save(path,dict(cal=cal,test=d,cal_weights_flags=art))
    print(key,flush=True)

def bank(task):
    k,i,a,b=task
    path=f'oof/{k}-{i}.pkl'
    if (S/path).exists():return
    tr,obs=cross(k,i)
    models=fit_all(tr)
    choices=['F4','target1','target2']
    # Auxiliary target diagnostics only. Avoid the published outer gamma, chosen using this bank.
    tag=min(choices,key=lambda m:np.mean((tr.pg+predict(models[m],tr)*(tr.pl-tr.pg)-tr.y.ge(80))**2))
    alpha={m:predict(models[m],obs) for m in ['F1','F2','F4',tag]}
    alpha['target']=alpha[tag]
    g,l=pair_weights(task)
    z=read(f'base/{k}-{i}.pkl')
    assert np.array_equal(z['idx'],b)
    z['Qmean']=g@db.y[a]
    d=frame(obs,*cdfs(g,l,db.y[a]),alpha,z)
    save(path,dict(data=d,models=models,target=tag))
    print(k,i,flush=True)
if __name__=='__main__':
    plans=setup()
    if sys.argv[1]=='cal':parallel(outer,list(plans))
    else:parallel(bank,[t for t in archived(plans) if 1<=t[1]<=4])
