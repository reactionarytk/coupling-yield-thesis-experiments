"""Fold-stratified grouped paired bootstrap, same ordered test predictions for both arms."""
from score import *
def analyze(folds,proto,repeats=3000,scope='outer'):
 names=sorted(set.intersection(*(set(o[-1]) for o in folds)))
 names=[n for n in names if '_' not in n]
 protocol_id=['product_scaffold','boryl_unseen','leaving_unseen'].index(proto)
 rng=np.random.default_rng(524+protocol_id)
 stats={m:np.zeros((6,1+repeats)) for m in names};counts=np.zeros((3,1+repeats))
 ng=0
 for k,b,g,preds in folds:
  t=y[b];groups,inv=np.unique(g,return_inverse=True);n=len(groups);ng+=n
  w=rng.multinomial(n,np.full(n,1/n),size=repeats)
  w=np.vstack([np.ones(len(b),dtype=np.int32),w[:,inv].astype(np.int32)])
  kk=np.rint(w.sum(1)*.1).clip(min=1).astype('i')
  lock=top(preds['RF'],ids[b],.1)
  counts+=np.stack([w.sum(1),w[:,lock].sum(1),kk])
  tie=np.uint64(11400714819323198485)*np.asarray(ids[b],dtype='uint64')
  for m in names:
   z=preds[m];err=z-t;ae=np.abs(err);order=np.lexsort((tie,z))[::-1]
   freq=w[:,order];before=freq.cumsum(1,dtype='i')-freq
   sel=np.minimum(freq,np.maximum(kk[:,None]-before,0))
   assert (sel.sum(1)==kk).all()
   hits=sel@(t[order]>=80).astype('i')
   stats[m]+=np.stack([w@ae,w@(err**2),w@(lock*ae),hits,w@(lock*(err>10)).astype(float),w@(lock*(err< -10)).astype(float)])
 for m,o in stats.items():
  o[0]/=counts[0];o[1]=np.sqrt(o[1]/counts[0])
  o[[2,4,5]]/=counts[1]
  stats[m]=np.vstack([o,o[3]/counts[2]])
 output=[]
 for test in ['N0','Y0','Y1','Y2','M3','M4','F1','F2']:
  if test not in stats:continue
  for refname in ['RF','XGB','M4','F2','N0','Y0','Y1']:
   if refname not in stats or refname==test:continue
   if test in ['M4','M3','F1','F2'] and refname not in ['RF','M4']:continue
   diff=stats[refname]-stats[test];diff[[3,6]]*=-1
   for metric,d in zip(['MAE','RMSE','RF_fixed_MAE','hits','RF_fixed_over10','RF_fixed_under10','precision'],diff):
    l,h=np.percentile(d[1:],[2.5,97.5])
    output.append(dict(scope=scope,protocol=proto,folds=len(folds),n=int(counts[0,0]),groups=ng,arm=test,reference=refname,metric=metric,gain=d[0],low=l,high=h,repeats=repeats,primary=(scope=='outer' and proto=='product_scaffold' and refname=='RF' and test in ['N0','Y1'] and metric=='MAE' and len(folds)==5)))
 return output
if __name__=='__main__':
 verify();out=[]
 data0=list(gather())
 for p in ['product_scaffold','boryl_unseen','leaving_unseen']:
  folds=[x for x in data0 if x[0].startswith(p)]
  assert len(folds)==5
  out.extend(analyze(folds,p))
 put('paired_bootstrap',out)
