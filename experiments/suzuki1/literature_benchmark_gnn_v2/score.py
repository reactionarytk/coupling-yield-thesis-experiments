"""Score completed predictions only. No prediction files exported."""
from data import *
import torch,pandas as pd
from sklearn.metrics import average_precision_score
R=H.parent/'rsgt_yield_v1'
def ck(f):return torch.load(f,map_location='cpu',weights_only=False)
def put(name,items):
 if items:pd.DataFrame(items).to_csv(H/(name+'.csv'),index=False)
def metrics(z,t):
 d=z-t
 return dict(n=len(t),MAE=np.abs(d).mean(),RMSE=np.mean(d*d)**.5,R2=1-np.sum(d*d)/np.sum((t-t.mean())**2),bias=np.mean(d),over10=np.mean(d>10),under10=np.mean(d< -10))
def top(z,idx,f):
 key=np.uint64(11400714819323198485)*np.asarray(idx,dtype='uint64')
 rank=np.lexsort((key,z));sel=np.zeros(len(z),bool);sel[rank[-max(1,round(len(z)*f)):]]=True;return sel
def screen(z,t,pick):
 high=t>=80;hit=high[pick].sum()
 return dict(K=pick.sum(),hits=hit,precision=high[pick].mean(),recall=hit/high.sum(),AP=average_precision_score(high,z),enrichment=high[pick].mean()/high.mean(),selected_y=t[pick].mean(),p10=np.quantile(t[pick],.1),median=np.median(t[pick]),p90=np.quantile(t[pick],.9))
def development():
 dev=[];curves=[];cap=[]
 for row in pd.read_csv(R/'development.csv').to_dict('records'):
  a,b=plans['product_scaffold_1'][-1][row['bank']-1]
  assert row['training_hash']==sha(ids[a].tolist()) and row['validation_hash']==sha(ids[b].tolist())
  dev.append(dict(model=row['model'],bank=row['bank'],n=len(b),MAE=row['MAE'],scope='archive'))
 for path in sorted(D.glob('*.pt')):
  if not path.name.startswith(('capacity_', 'N0_product_scaffold_1_', 'Y0_product_scaffold_1_', 'Y1_product_scaffold_1_','small_')):continue
  if path.name.endswith('_0.pt'):continue
  o=ck(path);j=int(path.stem.split('_')[1 if path.name.startswith(('capacity','small')) else -1])
  a,b=plans['product_scaffold_1'][-1][j-1]
  assert np.array_equal(o['idx'],b)
  m=path.stem.replace('_product_scaffold_1_'+str(j),'')
  h=o['hist']
  for v in h:curves.append(dict(model=m,bank=j,**v))
  if not o['done']:continue
  z=o['last'] if m.endswith('_16') else o['pred']
  sel=top(z,ids[b],.1)
  vals=dict(model=m,bank=j,scope='development',epochs=len(h),time_s=sum(v['seconds'] for v in h),params=o['n_params'],**metrics(z,y[b]),**screen(z,y[b],sel))
  dev.append(vals)
  if m.startswith('capacity'):
   cap.append(dict(**vals,best_epoch=o['ep'],best_MAE=o['best'],last_MAE=h[-1]['val'],train_last=h[-1]['train'],gap=h[-1]['val']-h[-1]['train']))
  if o.get('Y2') is not None:dev.append(dict(model='Y2',bank=j,scope='development',**metrics(o['Y2'],y[b]),**screen(o['Y2'],y[b],top(o['Y2'],ids[b],.1))))
 put('capacity_diagnostics',cap);put('learning_curves',curves);put('development_metrics',dev)
 put('literature_baseline_metrics',[r for r in dev if r['model'] in ('Y0','Y1','Y2','N0')])
 put('representation_metrics',[r for r in dev if r['model'].startswith('small')])
 put('cross_attention_metrics',[r for r in dev if r['model'].startswith('small') and r['model'].split('_')[-1]!='F2'])
def gather():
 h=read(R/'model_config.yaml')
 for k,(a,c,b,g,bank) in plans.items():
  base=load('p5/'+k+'.pkl');pred={}
  for model,l in dict(RF='historical',RFtuned='RF',XGB='XGB',QRF='Qmed',F1='F1',F2='F2',F4='F4').items():
   z=base['all',l];assert np.array_equal(z.id,ids[b]) and np.allclose(z.y,y[b])
   pred[model]=z.point.to_numpy()
  assert np.array_equal(top(pred['RF'],ids[b],.1),base['all','historical'].selected)
  for m in ('M3','M4'):
   for seed in [524,525,526]:
    o=ck(D/f'rsgt/runs/seed{seed}/{k}_0_{m}_{seed}.pt')
    assert o['signature']==sha([h,k,0,m,seed,ids[a].tolist(),ids[b].tolist()]) and np.array_equal(o['indices'],b)
    pred[m if seed==524 else m+'_'+str(seed)]=o['pred']
  for m in ['Y0','Y1','N0']:
   f=D/f'{m}_{k}_0.pt'
   if f.exists():
    z=ck(f)
    if not z['done']:continue
    assert np.array_equal(z['idx'],b)
    pred[m]=z['pred']
    if z.get('Y2') is not None:pred['Y2']=z['Y2']
  yield k,b,g[b],pred
def outer():
 perf=[];folds=[];app=[];fixed=[];seeds=[]
 refm=pd.read_csv(R/'overall_metrics.csv')
 for protocol in ('product_scaffold','boryl_unseen','leaving_unseen'):
  rows0=[x for x in cache if x[0].startswith(protocol)]
  assert len(rows0)==5
  for name in sorted(set.intersection(*[set(x[-1]) for x in rows0])):
   z=np.concatenate([x[-1][name] for x in rows0]);ix=np.concatenate([x[1] for x in rows0]);t=y[ix]
   assert len(ix)==len(set(ix)) and np.isfinite(z).all()
   meta=dict(protocol=protocol,model=name)
   vals=metrics(z,t)
   if name.startswith(('M3','M4')):
    seeds.append(dict(**meta,seed=int(name.split('_')[1]) if '_' in name else 524,**vals))
    if '_' in name:continue
   for k,b,grp,pp in rows0:
    folds.append(dict(**meta,fold=k[-1],groups=len(set(grp)),**metrics(pp[name],y[b]),**screen(pp[name],y[b],top(pp[name],ids[b],.1))))
   perf.append(dict(**meta,**vals))
   lock=np.concatenate([top(pp['RF'],ids[b],.1) for k,b,g,pp in rows0])
   fixed.append(dict(**meta,misses=(t[lock]<80).sum(),**metrics(z[lock],t[lock])))
   for budget in (.05,.1,.2):
    sel=np.concatenate([top(pp[name],ids[b],budget) for k,b,g,pp in rows0])
    app.append(dict(**meta,budget=budget,**screen(z,t,sel)))
    if budget==.1 and name not in ['N0','Y0','Y1','Y2']:
     ref=refm[(refm.protocol==protocol)&(refm.model==name)].iloc[0]
     assert abs(vals['MAE']-ref.MAE)<1e-5 and ref.hits==app[-1]['hits'] and abs(ref.fixed_MAE-fixed[-1]['MAE'])<1e-5,(protocol,name)
 sd=pd.DataFrame(seeds)
 sd['model']=sd['model'].str.split('_').str[0]
 sd['mean_seed_MAE']=sd.groupby(['protocol','model']).MAE.transform('mean')
 sd['sd_seed_MAE']=sd.groupby(['protocol','model']).MAE.transform('std')
 seeds=sd.to_dict('records')
 for n,l in [('overall_metrics',perf),('fold_metrics',folds),('seed_metrics',seeds),('high_yield_metrics',app),('fixed_candidate_metrics',fixed)]:put(n,l)
 print('verified rows',len(perf),len(folds),len(seeds))
if __name__=='__main__':
 verify();development()
 if 'outer' in sys.argv:cache=list(gather());outer()
