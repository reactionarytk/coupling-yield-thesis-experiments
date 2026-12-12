"""P2 full-library retrieval. No outcome enters tie handling or similarity."""
from rsay import *
import audit as db
from forest import distribution,quant

def choose_weights(score,k,tau):
    # All ties at the boundary share the capacity left after strictly better neighbors.
    assert score.shape[1]>=k and np.isfinite(score).all()
    cut=np.partition(score,-k,axis=1)[:,-k,None]
    r,c=np.nonzero(score>=cut)
    val=score[r,c].astype(float)
    tied=val==cut[r,0]
    total=np.bincount(r,minlength=len(score))
    below=np.bincount(r[~tied],minlength=len(score))
    cap=(k-below)/(total-below)
    mass=np.where(tied,cap[r],1)*np.exp((val-1)/tau)
    w=sp.csr_matrix((mass/np.bincount(r,weights=mass)[r],(r,c)),shape=score.shape)
    assert np.allclose(w.sum(1),1)
    return w, np.bincount(r,weights=w.data*val), (total>k)

class Library:
    def __init__(self,task):
        self.task=task
        self.flags=db.info(task)
        self.key,self.i,self.a,self.b=task
        a,b=self.a,self.b
        self.A=db.sub('A',b,a); self.B=db.sub('B',b,a)
        self.common=.2*(db.sub('P',b,a)+db.sub('C',b,a))
        self.valid=self.flags[b,2,None]&self.flags[a,2]
    def score(self,direction,local=-1,wrong=(0,0),learned=False):
        a,b=self.a,self.b
        A,B=self.A,self.B
        if direction==0 or learned:
            AB=db.sub('AB',b,a); BA=db.sub('AB',a,b).T
            if direction==0:return self.common+.3*np.maximum(A+B,AB+BA)
            q=self.flags[b,1,None]; v=self.flags[a,1]
            A,B=np.where(q,np.where(v,B,BA),np.where(v,AB,A)),np.where(q,np.where(v,A,AB),np.where(v,BA,B))
        def combine(x,y):
            if direction==1: return (x+y)/2
            return (2*x+y)/3 if direction==2 else (x+2*y)/3
        value=combine(A,B)
        if local>=0:
            l,beta=CFG['p2']['local_grid'][local]
            u=db.sub(l+'0'+str(wrong[0]),b,a); v=db.sub(l+'1'+str(wrong[1]),b,a)
            value=np.where(self.valid,(1-beta)*value+beta*combine(u,v),value)
        return self.common+.6*value
    def tuning(self):
        err={}
        y=db.y[self.a]
        for d in range(4):
            for z in ([-1] if d<2 else range(-1,4)):
                score=self.score(d,z)
                for k,params in enumerate(CFG['p2']['kernel']):
                    w,_,_=choose_weights(score,*params)
                    q=quant(*distribution(w,y),.5)
                    err[d,z,k]=float(abs(db.y[self.b]-q).sum())
        return err
    def retrieve(self,params,match=''):
        d,z,k,k0=params
        coef=CFG['p2']['kernel']
        a,b=self.a,self.b
        v=np.ones(len(b),bool); u=np.ones(len(a),bool)
        directions=[0,1] if match in ('both','') else [int(match)]
        if match:
            good=self.flags[:,2]&(db.centers[:,directions,2]>=0).all(1)
            u,v=good[a],good[b]
            assert (db.centers[good][:,directions,2]!=db.centers[good][:,directions,1]).all()
        out={}
        def add(label,s,ki=k):
            table=s[np.ix_(v,u)] if match else s
            w,m,t=choose_weights(table,*coef[ki])
            out[label]=(w.astype('f'),m,t)
        if not match:
            add('R0',self.score(0),k0)
            add('R1',self.score(1))
            add('R5',self.score(d,learned=True))
        add('R2',self.score(d))
        add('R3',self.score(d,z))
        if match:
            for h,lab in ((1,'R4near'),(2,'R4far')):
                add(lab,self.score(d,z,tuple(h if s in directions else 0 for s in range(2))))
        else:
            # Unavailable joint controls revert to the same global rule at either end.
            good=self.flags[:,2]&(db.centers[:,:,2]>=0).all(1)
            for h,lab in ((1,'R4near'),(2,'R4far')):
                add(lab,np.where(good[b,None]&good[a],self.score(d,z,(h,h)),self.score(d)))
        return (a[u],b[v],out)

def tune(task):
    key,i,a,b=task
    path=f'p2/cv/{key}-{i}.pkl'
    if not (P/path).exists():
        put(path,Library(task).tuning())
        print('tune',key,i,flush=True)
def best(key,indices):
    losses=Counter()
    for i in indices:losses.update(get(f'p2/cv/{key}-{i}.pkl'))
    k0=min(range(2),key=lambda t:losses[0,-1,t])
    k=min(range(2),key=lambda t:losses[1,-1,t])
    d=min([2,3],key=lambda t:losses[t,-1,k])
    z=min(range(4),key=lambda t:losses[d,t,k])
    return (d,z,k,k0)
def selected(task):
    key,i,a,b=task
    name=f'p2/library/{key}-{i}.pkl'
    if (P/name).exists():return
    lib=Library(task)
    main=best(key,range(1,5))
    val=best(key,[i%10+10,i%10+20]) if i else main
    data={'main':main,'nested':val}
    if i<=4:
        data['standard']=lib.retrieve(main)
    if not i:
        for label in ('0','1','both'):data[label]=lib.retrieve(main,label)
    if i:
        for config,name2 in [(val,'nested3'),(main,'main3')]:
            if name2=='main3' and i>4:continue
            if i<=4 and (config==main):
                data[name2]=data['standard'][2]['R3']
            else:
                d,z,k,_=config
                w,m,t=choose_weights(lib.score(d,z),*CFG['p2']['kernel'][k])
                data[name2]=(w.astype('f'),m,t)
    put(name,data)
    print('stored',key,i,flush=True)
def report():
    details=[]; audit=[]; grid=[]
    for key,(a,_,b,_,banks) in db.plans.items():
        d,z,k,k0=best(key,range(1,5))
        for i,(_,vb) in enumerate(banks,1):
            stored=get(f'p2/library/{key}-{i}.pkl')
            for setting,loss in get(f'p2/cv/{key}-{i}.pkl').items():
                grid.append(dict(key=key,bank=i,direction=setting[0],site=setting[1],kernel=setting[2],mae=loss/len(vb)))
            tr,va,arms=stored['standard']
            for name,(w,sim,tied) in arms.items():
                q=quant(*distribution(w,db.y[tr]),.5)
                details.append(dict(key=key,bank=i,model=name,direction=d,local=z,kernel=k,R0kernel=k0,n=len(q),
                                    mae=abs(q-db.y[va]).mean(),boundary=tied.mean(),mean_sim=sim.mean()))
        stored=get(f'p2/library/{key}-0.pkl')
        for label in ('0','1','both'):
            tr,va,arms=stored[label]
            for h,name in [(1,'R4near'),(2,'R4far')]:
                changed=((arms[name][0]>0)!=(arms['R3'][0]>0)).getnnz(axis=1)>0
                view=CFG['p2']['local_grid'][z][0]
                for s in ([0,1] if label=='both' else [int(label)]):
                    t=view+str(s)
                    fp=db.hashes[t+'0'][va,0]!=db.hashes[t+str(h)][va,0]
                    audit.append(dict(key=key,comparison=label,side=s,n_fit=len(tr),n_query=len(va),control=name,
                        fp_unchanged=int((~fp).sum()),neighbors_unchanged=int((~changed).sum()),n_moved=len(va)))
    f=pd.DataFrame(details)
    f.to_csv('p2_development.csv',index=False)
    pd.DataFrame(grid).to_csv('p2_grid.csv',index=False)
    pd.DataFrame(audit).to_csv('p2_perturbations.csv',index=False)
    from figures import chart
    f['split']=f.key.str[:-2]
    chart(f[f.model.isin(['R0','R1','R2','R3','R5'])].pivot_table(index='split',columns='model',values='mae'),
          'Retrieval tuning data (not held-out evidence)','MAE (percentage points)','p2.png')
if __name__=='__main__':
    plans=db.setup()
    parallel(tune,list(tasks(plans,True,False)))
    parallel(selected,list(tasks(plans,True)))
    report()
