"""P0 supports. Matrices on disk cache only pairwise functions with no fitted parameters."""
from rsay import *
def setup():
    global rows,whole,ids,y,plans,centers,mats,hashes,sim,entities,unique
    rows,whole,ids,y,plans=get('p0/input.pkl')
    centers,mats,hashes=get('p0/views.pkl')
    sim={p.stem:np.load(p,mmap_mode='r') for p in (P/'scratch').glob('*.npy')}
    unique=np.array([r['unambiguous_boron'] for r in rows])
    entities=np.array([np.unique([r['role_pair'][s] for r in rows],return_inverse=True)[1] for s in (0,1)]).T
    return plans

def info(task):
    key,i,a,b=task
    ha,hb,flags,pkg=get(f'p0/roles/{key}-{i}.pkl')
    assert ha==sha(ids[a].tolist()) and hb==sha(ids[b].tolist())
    return flags

def sub(key,b,a):
    return sim[key][np.ix_(b,a)]
def support(s,t,valid=None):
    if valid is not None:
        s=np.where(valid,s,-1)
        t=np.where(valid,t,-1)
    p=s.max(1); q=t.max(1); u=((s+t)*.5).max(1)
    return np.stack((p,q,u,np.maximum(0,(p+q)*.5-u)),axis=1)
def make_support(task):
    key,i,a,b=task
    name=f'p0/support/{key}-{i}.pkl'
    if (P/name).exists():return
    ok=info(task)[:,2]
    group=plans[key][3]
    def calc(v):
        valid=group[v,None]!=group[a]
        same=(entities[v,None,:]==entities[a])&valid[:,:,None]&unique[a,None]&unique[v,None,None]
        global_=support(sub('A',v,a),sub('B',v,a),valid)
        local=support(sub('L000',v,a),sub('L010',v,a),valid&ok[v,None]&ok[a])
        return np.column_stack((global_,local,same.any(1),ok[v])).astype('f')
    tr=calc(a); va=calc(b)
    tags=np.zeros(len(b),int)
    cut=[]
    for j,col in enumerate((2,6)):
        thresh=np.median(tr[tr[:,col]>=0,col])
        cut.append(float(thresh))
        tags+=((va[:,col]>=1) if thresh==1 else (va[:,col]>thresh))*(2-j)
    tags[~ok[b]]=-1
    put(name,(tr,va,tags,cut))
def supports(task):
    key,i,*_=task
    return get(f'p0/support/{key}-{i}.pkl')
def neighbors(z,k=20):
    cut=np.partition(z,-k,axis=1)[:,-k,None]
    above=z>cut
    ties=z==cut
    return above|ties,((above.sum(1)+ties.sum(1))>k),cut
def audit(task):
    key,i,a,b=task
    flags=info(task); ok=flags[:,2]
    make_support(task)
    tr,v,tags,cut=supports(task)
    av=a[ok[a]]; bv=b[ok[b]]
    rec=[]
    for l in range(3):
        ss=[sub(f'L{l}{s}0',bv,av) for s in range(2)]
        pair=(ss[0]+ss[1])/2
        top,k_ties,_=neighbors(pair)
        if l==0: ref=top
        ties=(pair==pair.max(1)[:,None]).sum(1)
        diff=(entities[bv,0,None]!=entities[av,0])&(entities[bv,1,None]!=entities[av,1])
        stats=support(*ss)
        own=stats[:,:2].min(1)==1
        z=dict(key=key,bank=i,view=f'L{l}',queries=len(b),valid=len(bv),fit=len(av),accepted=flags[b,0].sum(),
          reversed=flags[b,1].sum(),unseen_both=diff.all(1).sum(),exact_unseen_both=(diff.all(1)&(pair.max(1)==1)).sum(),
          both_separate=own.sum(),both_joint=(pair.max(1)==1).sum(),exclude_shared_exact=((pair==1)&diff).any(1).sum(),
          top_tied=(ties>1).sum(),top_tie_median=float(np.median(ties)),top_tie_max=ties.max(),K_boundary=k_ties.sum(),
          K_change_L0=(top!=ref).any(1).sum(),J_L=stats[:,3].mean(),L_joint=stats[:,2].mean(),L_left=stats[:,0].mean(),L_right=stats[:,1].mean(),
          J_G=v[:,3].mean(),G_joint=v[:,2].mean(),G_left=v[:,0].mean(),G_right=v[:,1].mean(),global_cut=cut[0],local_cut=cut[1])
        for s in range(2):
            ids0=f'L{l}{s}0'
            hashes0=hashes[ids0][bv]
            z.update({f's{s}_active':mats[ids0][bv].nnz/len(bv),f's{s}_folded':len(set(hashes0[:,0])),
                      f's{s}_sparse':len(set(hashes0[:,1])),f's{s}_seen':int(v[:,8+s].sum())})
            for u in (1,2):
                good=centers[bv,s,u]>=0
                changed=hashes0!=hashes[f'L{l}{s}{u}'][bv]
                z.update({f's{s}u{u}_moved':good.sum(),f's{s}u{u}_fpchange':changed[good,0].sum(),
                          f's{s}u{u}_fold_collision':(changed[good,1]&~changed[good,0]).sum()})
        for j in range(-1,4):z[f'band{j}']=(tags==j).sum()
        rec.append(z)
    return rec
if __name__=='__main__':
    plans=setup()
    res=parallel(audit,list(tasks(plans,False,False)))
    frame=pd.DataFrame(sum(res,[])).sort_values(['key','bank','view'])
    frame.to_csv('p0_structure.csv',index=False)
    print(frame.query("key=='product_scaffold_1' and view=='L0'")[['valid','top_tied','both_separate','both_joint','exclude_shared_exact','unseen_both','exact_unseen_both']].sum(),flush=True)
    parallel(make_support,list(tasks(plans,True)))
