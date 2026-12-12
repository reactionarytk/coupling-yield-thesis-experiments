"""Restore archived half splits when NumPy tie ordering changes across CPUs.
No labels. For a query, maxima over a union equal maxima over both partitions.
Use the resulting signatures only to propose indices. Require both frozen hashes.
"""
from rsay import *
import audit as db

def recover(key,i,a,groups):
    name=f'p3/indices/{key}-{i}.pkl'
    if (P/name).exists():
        x,z=get(name)
        db.info((key,i+10,x,z))
        return x,z
    # Same-platform fresh runs can save the exact two-way split directly.
    u,v=next(GroupKFold(2).split(a,groups=groups[a]))
    hu,hv,*_=get(f'p0/roles/{key}-{i+10}.pkl')
    if sha(db.ids[a[u]].tolist())==hu and sha(db.ids[a[v]].tolist())==hv:
        put(name,(a[u],a[v]))
        return a[u],a[v]
    tr=db.supports((key,i))[0]
    t,v,*_=db.supports((key,i+10))
    tt,vv,*_=db.supports((key,i+20))
    conv=lambda m:[x.tobytes() for x in m[:,[0,1,2,4,5,6,8,9]]]
    seq=conv(tr)
    ab=[conv(np.maximum(t,vv)),conv(np.maximum(tt,v))]
    ha,hb,*_=get(f'p0/roles/{key}-{i+10}.pkl')
    assert Counter(seq)==Counter(ab[0])+Counter(ab[1])
    possible={x:{0,1} for x in groups[a]}
    for j in (0,1):
        diff=set(ab[j])-set(ab[1-j])
        for s,g in zip(seq,groups[a]):
            if s in diff:possible[g].intersection_update([j])
    banned=set()
    edges=[]
    for j in (0,1):
        code=i+20-j*10
        rec=get(f'p2/library/{key}-{code}.pkl')
        w,mean,tie=rec['nested3']
        d,z,k,_=rec['nested']
        flags=get(f'p0/roles/{key}-{code}.pkl')[2][:,2]
        l,beta=CFG['p2']['local_grid'][z]
        n,tau=CFG['p2']['kernel'][k]
        def required(w,mean):
            row=np.repeat(np.arange(w.shape[0]),np.diff(w.indptr))
            weights=w.data.astype(float)
            smallest=np.minimum.reduceat(weights,w.indptr[:-1])
            boundary=weights==smallest[row]
            count=np.add.reduceat(boundary.astype(int),w.indptr[:-1])
            cap=(n-np.diff(w.indptr)+count)/count
            offset=tau*np.log(weights/np.where(boundary,cap[row],1))
            return offset+(mean-np.add.reduceat(weights*offset,w.indptr[:-1]))[row]
        edges.append((d,flags,l,beta,w,required(w,mean)))
    while True:
        # A state is a possible cursor position in each ordered half.
        layers=[{(0,0)}]
        for s,g in zip(seq,groups[a]):
            layer=set()
            for p,q in layers[-1]:
                for j in possible[g]:
                    pos=(p,q)[j]
                    if pos<len(ab[j]) and ab[j][pos]==s:
                        layer.add((p+(j==0),q+(j==1)))
            layers.append(layer)
        assert layers[-1]
        before=sum(map(len,possible.values()))
        positions=[[set() for s in part] for part in ab]
        for k in range(len(seq)-1,-1,-1):
            prev=set()
            opts=set()
            for p,q in layers[k]:
                for j in possible[groups[a[k]]]:
                    pos=(p,q)[j]
                    if (p+(j==0),q+(j==1)) in layers[k+1] and ab[j][pos]==seq[k] and (j,pos,k) not in banned:
                        positions[j][pos].add(k)
                        opts.add(j)
                        prev.add((p,q))
            layers[k]=prev
            possible[groups[a[k]]].intersection_update(opts)
        previous=len(banned)
        for j,(d,flags,l,beta,w,target) in enumerate(edges):
            for r,opts in enumerate(positions[j]):
                if len(opts)<2:continue
                sl=slice(w.indptr[r],w.indptr[r+1])
                neighbors=[positions[1-j][c] for c in w.indices[sl]]
                refs=a[[u for group in neighbors for u in group]]
                cuts=np.cumsum([0]+list(map(len,neighbors)))
                s0=np.repeat(target[sl],np.diff(cuts))
                for k in opts:
                    b=a[k]
                    def pair(left,right):
                        A,B=db.sim[left][b,refs],db.sim[right][b,refs]
                        return ((2*A+B) if d==2 else (A+2*B))/3
                    mid=pair('A','B')
                    loc=pair(l+'00',l+'10')
                    val=.6*np.where(flags[b]&flags[refs],(1-beta)*mid+beta*loc,mid)
                    val+=.2*(db.sim['P'][b,refs]+db.sim['C'][b,refs])
                    if np.max(np.minimum.reduceat(abs(val-s0),cuts[:-1]))>1e-5:
                        banned.add((j,r,k))
        if sum(map(len,possible.values()))==before and len(banned)==previous:break
    free=[g for g in possible if len(possible[g])>1]
    if len(free)>13:raise AssertionError((key,i,'ambiguous',len(free)))
    states=[(0,0,{})]
    for k,(s,g) in enumerate(zip(seq,groups[a])):
        out=[]
        for p,q,idx in states:
            for j in ([idx[g]] if g in idx else possible[g]):
                pos=(p,q)[j]
                if pos<len(ab[j]) and ab[j][pos]==s:
                    h=idx if g in idx else {**idx,g:j}
                    out.append((p+(j==0),q+(j==1),h))
        states=out
        assert 0<len(states)<10000,(key,i,k,len(states))
    for _,_,idx in states:
        sel=np.array([idx[g]==0 for g in groups[a]])
        if sha(db.ids[a[sel]].tolist())==ha and sha(db.ids[a[~sel]].tolist())==hb:
            put(name,(a[sel],a[~sel]))
            return a[sel],a[~sel]
    raise RuntimeError('No matching split')

def archived(plans):
    for key,(dev,cal,te,g,banks) in plans.items():
        for i,(a,b) in enumerate(banks,1):
            task=(key,i,a,b)
            db.info(task)
            yield task
            u,v=recover(key,i,a,g)
            assert set(g[u]).isdisjoint(g[v]) and set(g[a]).isdisjoint(g[b])
            for code,x,z in ((10,u,v),(20,v,u)):
                task=(key,i+code,x,z)
                db.info(task)
                yield task
        yield key,0,dev,te

if __name__=='__main__':
    plans=db.setup()
    ok=0
    for key,(_,_,_,g,banks) in plans.items():
        for i,(a,b) in enumerate(banks,1):
            try:
                recover(key,i,a,g)
                ok+=1
            except AssertionError as ex:print(ex,flush=True)
    print('paired banks restored',ok)
