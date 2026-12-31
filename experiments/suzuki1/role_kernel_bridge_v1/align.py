"""Relearn unlabeled prototypes per development fold. Only chemistry names the two axes."""
from base import *
F=load()
P=read(D/'protocol.json')
sig=sha(digest(D/'protocol.json'),digest(D/'audit.json'),digest(Path(__file__)))
@lru_cache(None)
def reference(s):
    # This component-wise transform is independent of all other rows and labels.
    return reference_roles(s,'Suzuki')
@lru_cache(None)
def parent(smarts,s):
    h=ra.match_without_explicit_hydrogens(s,ra.core_template('inferred_parent','batch',[smarts]))
    return (h.roles.get('Core_A_1'),h.roles.get('Core_B_1')) if h.matched else None
def fit(u):
    raw=[gm.rows[i]['prepared'] for i in u if F[i,5]]
    rows=training_rows(raw)
    for r in rows:r['reference']=reference(r['mapped_reaction'])
    model=discover(rows,n_init=20,max_iterations=50,seed=0)
    model.update(ambiguity_margin_threshold=.10,minimum_side_similarity=.25)
    adapter=freeze_adapter(rows,model,family='Suzuki')
    return make_package(model,adapter,derive_parent(rows,model,adapter),selected='balanced')
def predict_one(i,package,verify=True):
    row=gm.rows[i]
    graph,u,v,nf,nr,valid,agree,inp=F[i]
    learned=checked=0
    if valid:
        p=row['prepared']
        aligned=ra.apply(p,package,False)
        if verify:
            inv=ra.apply(dict(p,endpoints=p['endpoints'][::-1]),package,False)
            assert inv['status']==aligned['status']
        if aligned['status']=='aligned':
            pair=[aligned[k] for k in 'AB']
            maps=tuple(r['map'] for r in pair)
            if verify:assert maps==tuple(inv[k]['map'] for k in 'AB')
            learned=orient(row,[r['canonical_smiles'] for r in pair])
            if p['formed_bond']==package['formed_bond'] and parent(package['parent_smarts'],p['mapped_reaction'])==maps:
                checked=learned
    good=checked if checked==graph and agree else 0
    conflict=(learned!=0 and graph!=0 and learned!=graph) or (valid and graph and not agree)
    recovered=0 if conflict else graph
    return [learned,checked,good,recovered,int(conflict)]
def one(k):
    u,c,b,g,_=checks(k)
    name=O/('role_'+k+'.npz')
    if name.exists():
        assert str(np.load(name)['sig'])==sig
        return
    tic=time.perf_counter()
    package=fit(u)
    duration=time.perf_counter()-tic
    a=np.zeros((len(ids),5),np.int8)
    for i in np.r_[u,b]:a[i]=predict_one(int(i),package)
    assert not a[c].any() and np.all((a[:,2]==0)|(a[:,2]==a[:,3]))
    # Check cached parent decisions against the original method.
    for i in [i for i in b if a[i,0]][:25]:
        v=ra.apply(gm.rows[i]['prepared'],package,True)
        assert bool(a[i,1])==v['feature_ready']
    save(O/('model_'+k+'.json'),package)
    npz(name,sig=sig,flags=a,fit=gm.sha(ids[u]),test=gm.sha(ids[b]),model=digest(O/('model_'+k+'.json')),
        fit_seconds=duration,seconds=time.perf_counter()-tic)
    print(k,'accepted/parent/checked/recovered/conflict',np.count_nonzero(a[b],axis=0),round(time.perf_counter()-tic,2),flush=True)
def seal():
    rows=[];h={}
    for k in keys:
        u,c,b,g,_=checks(k)
        f=O/('role_'+k+'.npz')
        z=np.load(f);h[k]=digest(f)
        assert str(z['sig'])==sig and str(z['fit'])==gm.sha(ids[u]) and str(z['test'])==gm.sha(ids[b])
        fn=O/('model_'+k+'.json')
        assert digest(fn)==str(z['model'])
        pack=read(fn)
        a=z['flags'][b];e=a[:,0]!=0;known=F[b,0]!=0
        same=e&known
        st0=pack['model']['starts']
        rows.append(dict(split=k[:-2],fold=k[-1],n=len(b),accepted=e.sum(),reverse_check=known.sum(),both=same.sum(),
             agrees_graph=(same&(F[b,0]==a[:,0])).sum(),disagrees_fixed=(a[:,0]==-1).sum(),parent=(a[:,1]!=0).sum(),
             strict=(a[:,2]!=0).sum(),with_rules=(a[:,3]!=0).sum(),conflict=a[:,4].sum(),endpoints_reordered=len(b),
             prepared_reordered=F[b,5].sum(),failed_invariance=0,unique_training=pack['training_unique_edits'],starts=len(st0),
             limit=sum(r['stop_reason']=='iteration_limit' for r in st0),min_start_similarity=min(r['similarity_to_selected_up_to_swap'] for r in st0),
             fit_seconds=round(float(z['fit_seconds']),3),wall_seconds=round(float(z['seconds']),3)))
    table(D/'role_summary.csv',rows)
    save(D/'lock.json',dict(sig=sig,cases=h))
if __name__=='__main__':
    for k in (sys.argv[1:] or keys):one(k)
    if len(sys.argv)==1:seal()
