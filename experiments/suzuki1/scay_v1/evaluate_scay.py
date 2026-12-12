"""Open labels after decisions and all predictions have been persisted."""
from screen import *
from baseline import sensitivity
import itertools

def samples(proto):
    rng=np.random.default_rng(spec['seed']+PROTOCOLS.index(proto))
    out={}
    for k,(_,_,b,g,_) in db.plans.items():
        if k[:-2]!=proto:continue
        groups,inv=np.unique(g[b],return_inverse=True)
        n=len(groups)
        w=rng.multinomial(n,np.full(n,1/n),size=3000).astype('i2')
        out[k]=np.vstack([np.ones(len(b),'i2'),w[:,inv]])
    return out
def interval(x):
    lo,hi=np.nanpercentile(x[1:],[2.5,97.5])
    return dict(gain=x[0],low=lo,high=hi,draws=int(np.isfinite(x[1:]).sum()))
def stats(err):
    return dict(n=len(err),MAE=abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),Bias=err.mean(),
          median=np.median(err),over=(err<0).mean(),over10=(err< -10).mean(),under10=(err>10).mean())
def pairs(sel):
    for m in names:
        for a,b in [('C0','C1'),('C0','C2'),('C1','C2'),('C2','C3'),('C2','C4')]:
            yield m+'.'+a,m+'.'+b
    for a,b in [('RF.C0','F2.C0'),('RF.C2','F2.C2'),('F4.C2','F2.C2'),('F1.C2','F2.C2')]:
        yield a,b
    if sel!='RF':return
    for m in ['RF','F2']:
        for arm in ['policy','A1','A2','A3','A3_raw']:
            yield m+'.C2',m+'.'+arm
        yield m+'.A3_raw',m+'.A3'
        for other in ['RF.C0','F1.C0','F2.C0','F4.C0','Q.C0','F2.C2','RF.C2']:
            if other!=m+'.C2':yield other,m+'.policy'
    for a,b in [('B0','B1'),('B1','B2'),('B3','B2'),('B4','B2'),('C2','B2'),('A2','B2')]:
        yield 'F2.'+a,'F2.'+b
def losses(y,pred):
    r=y-pred
    return np.column_stack((abs(r),r*r,r,r< -10,r>10)).astype(float)
def evaluate():
    setup()
    assert all((S/f'p5/{k}.pkl').exists() for k in db.plans)
    final()
    diagrows=pd.read_csv('development_bias.csv').to_dict('records')
    folds=[];out=[];by_y=[];ci=[];risk=[]
    for proto in PROTOCOLS:
        W=samples(proto)
        for k in W:
            for name in ['cal','test']:
                diagrows.extend(summary(k,name,with_y(read('p0/'+k+'.pkl')[name])))
        for sel in sensitivity:
            parts={}
            for k,w in W.items():
                a,c,b,g,banks=db.plans[k]
                ix,preds=read(f'p5/{k}.pkl')['results'][sel]
                assert np.array_equal(db.ids[ix],read('p2/'+k+'.pkl')['test'][sel,.1])
                assert set(ix)<=set(b) and len(ix)==len(set(ix))
                pos=pd.Index(b).get_indexer(ix)
                part=pd.DataFrame({m+'.'+tag:v for (m,tag),v in preds.items()})
                groups=g[ix]
                for col in part:
                    folds.append(dict(protocol=proto,key=k,selector=sel,model=col,groups=len(set(groups)),**stats(db.y[ix]-part[col].values)))
                parts[k]=(part,db.y[ix],groups,w[:,pos])
            columns=sorted(set.union(*(set(t[0]) for t in parts.values())))
            for col in columns:
                data=[t for t in parts.values() if col in t[0]]
                groups=np.concatenate([t[2] for t in data])
                y=np.concatenate([t[1] for t in data])
                e=y-np.concatenate([t[0][col].values for t in data])
                tags=dict(protocol=proto,selector=sel,model=col,folds=len(data),groups=len(set(groups)))
                out.append(dict(**tags,**stats(e)))
                if sel=='RF':
                    for band,v in [('low',y<=30),('mid',(y>30)&(y<=60)),('upper',(y>60)&(y<80)),('high',(y>=80)&(y<90)),('very_high',y>=90),('misses',y<80),('hits',y>=80)]:
                        if v.sum()>=5:by_y.append(dict(**tags,band=band,**stats(e[v])))
            for left,right in pairs(sel):
                data=[t for t in parts.values() if left in t[0] and right in t[0]]
                if not data:continue
                groups=np.concatenate([t[2] for t in data])
                w=np.column_stack([t[3] for t in data]).astype(float)
                den=w.sum(1)
                den[den==0]=np.nan
                a,b=[w@np.vstack([losses(t[1],t[0][col].values) for t in data])/den[:,None] for col in [left,right]]
                a[:,1]=np.sqrt(a[:,1]);b[:,1]=np.sqrt(b[:,1])
                for j,label in enumerate(['MAE','RMSE','Bias','over10','under10']):
                    ci.append(dict(protocol=proto,selector=sel,control=left,proposed=right,metric=label,folds=len(data),
                        groups=len(set(groups)),n=len(groups),**interval(a[:,j]-b[:,j])))
    df=pd.DataFrame(out)
    df.to_csv('calibration_metrics.csv',index=False)
    df[(df.selector=='RF')&df.model.str.contains(r'\.(?:A|B|policy)')].to_csv('mechanism_ablation.csv',index=False)
    for table,name in [(folds,'fold_metrics'),(by_y,'yield_bands'),(ci,'paired_bootstrap'),(diagrows,'candidate_bias')]:
        pd.DataFrame(table).to_csv(name+'.csv',index=False)
if __name__=='__main__':evaluate()
