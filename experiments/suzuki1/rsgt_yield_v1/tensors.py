from prepare_graphs import *
from scipy.spatial.distance import cdist
def space(xy,e):
    if xy is None:return np.empty((0,2),int),np.empty((0,16),'f')
    d=cdist(xy,xy)
    d[tuple(e.T)]=d[tuple(e[:,::-1].T)]=np.inf
    np.fill_diagonal(d,np.inf)
    mx=np.sort(d,axis=1)[:,min(3,len(d)-1)]
    i,j=np.where((d<=4)&(d<=mx[:,None]+1e-6))
    return np.stack([i,j],1),np.exp(-4*(d[i,j,None]-np.linspace(0,4,16))**2).astype('f')
def local(s,c,g):
    x,e,b,xy,dt=g
    fp=np.zeros(128,'f');fp[[u%128 for u in bits(s,c,0)[0]]]=1
    nb=np.where(dt[c]==1)[0]
    desc=np.zeros(7,'f')
    if len(nb) and x[c,-1]:
        desc[2]=x[nb,-2].mean();desc[4]=1
    if len(nb) and xy is not None:
        d=xy[nb]-xy[c];norm=np.linalg.norm(d,axis=1)
        desc[3]=norm.mean()/2;desc[5]=1
        if len(nb)>1:
            unit=d/norm[:,None]
            angle=np.arccos((unit@unit.T)[np.triu_indices(len(nb),1)].clip(-1,1))/np.pi
            desc[:2]=angle.mean(),angle.std();desc[6]=1
    return np.r_[fp,desc]
def instance(row,mols,spaces):
    tri,edit,_=row
    graphs=[mols[s] for s in tri]
    lens=np.array([len(g[0]) for g in graphs])
    offset=np.r_[0,np.cumsum(lens)]
    n=offset[-1]; nr=offset[2]
    x=np.concatenate([g[0] for g in graphs])
    x[nr:,24:]=0 # no product xTB, including targets also in substrate cache
    edge=np.concatenate([g[1]+a for g,a in zip(graphs,offset)])
    feat=np.concatenate([g[2] for g in graphs])
    feat[edge[:,0]>=nr,9:]=0
    se=np.concatenate([spaces[s][0]+a for s,a in zip(tri,offset)])
    sf=np.concatenate([spaces[s][1] for s in tri])
    # status, slot A/B, center, handle, inverse-distance, shell, xyz availability
    prior=np.zeros((n,8),'f')
    for k,g in enumerate(graphs):prior[offset[k]:offset[k+1],7]=g[3] is not None
    mark=np.zeros(len(edge),'f')
    center=np.zeros(4,int);fp=np.zeros((2,135),'f');ed=np.zeros(6,'f')
    bias=np.zeros((lens[2],nr),'f')
    if edit:
        cs,pc,hs,mp=edit
        prior[:,0]=1
        center=np.array([cs[0],cs[1]+offset[1],nr+pc[0],nr+pc[1]])
        prior[center,3]=1
        prior[[hs[0],hs[1]+offset[1]],4]=1
        for i,j in mp.items():
            bias[j,i]+=2
            prior[nr+j,1+int(i>=offset[1])]=1
        for k in (0,1):
            dr=graphs[k][4][cs[k]]
            dp=graphs[2][4][pc[k]]
            prior[offset[k]:offset[k+1],5]=1/(1+dr.astype(float))
            prior[nr:,5]=np.maximum(prior[nr:,5],1/(1+dp.astype(float)))
            bias[pc[k],center[k]]+=1
            bias[np.ix_(np.where(dp<=1)[0],np.where(dr<=1)[0]+offset[k])]+=.5
            fp[k]=local(tri[k],cs[k],graphs[k])
            u,v=sorted([center[k],offset[k]+hs[k]])
            ix=np.where((np.sort(edge,1)==[u,v]).all(1))[0];assert len(ix)==1
            mark[ix]=-1;ed[k]=feat[ix[0],:4]@[1,1.5,2,3]
        prior[:,6]=prior[:,5]>=.5
        mark[(np.sort(edge,1)==sorted(center[2:])).all(1)]=1
        assert (mark==1).sum()==1
        leaving=molecule(tri[1]).GetAtomWithIdx(hs[1]).GetAtomicNum()
        ed[2:]=[1,leaving/53,leaving in (9,17,35,53),1]
    return (lens,x,edge,feat,se,sf,prior,mark,center,fp,ed,bias)
def precompute():
    mols,rows=read('data.pkl')
    spaces={k:space(g[3],g[1]) for k,g in mols.items()}
    z=[instance(r,mols,spaces) for r in rows]
    print('dimensions',z[0][1].shape[1],sum(len(r[4]) for r in z),flush=True)
    save('tensors.pkl',z)
if __name__=='__main__':precompute()
