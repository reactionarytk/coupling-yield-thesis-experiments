"""Recover summary at a721e06 without replacing non-recovered data. Use only trusted personal packages."""
from score import *
from paired_eval import analyze
from archive import filehash
import subprocess
base='a721e0630fcca5e72042375af2ab50d5681f57f2'
def original(name):
 import io
 import subprocess
 return pd.read_csv(io.BytesIO(subprocess.check_output(['git','-C',str(H),'show',base+':./'+name+'.csv'])))
def check():
 verify()
 outcomes=[]
 existing=original('training_status').set_index('run')
 for p in sorted((D/'finished').glob('N0*.pt')):
  z=ck(p);assert z['done'] and existing.loc[p.stem,'signature']==z['sig']
  k=p.stem[3:-2];a,c,b,g,bank=plans[k]
  assert np.array_equal(z['idx'],b)
  assert z['sig']==sha([digest(H/'protocol.json'),digest(H/'gn.py'),ids[a].tolist(),ids[b].tolist(),len(z['hist'])])
  assert set(g[b]).isdisjoint(g[a])
  q=load('p5/'+k+'.pkl')
  pp={'N0':z['pred']}
  for m,r in [('RF','historical'),('XGB','XGB'),('F2','F2')]:
   f=q['all',r];assert np.array_equal(f.id,ids[b]) and np.allclose(f.y,y[b])
   pp[m]=f.point.to_numpy()
  for m in ['M3','M4']:
   old=ck(D/f'rsgt/runs/seed524/{k}_0_{m}_524.pt');assert np.array_equal(old['indices'],b)
   assert old['signature']==sha([read(R/'model_config.yaml'),k,0,m,524,ids[a].tolist(),ids[b].tolist()])
   pp[m]=old['pred']
  outcomes.append((k,b,g[b],pp))
 assert len(outcomes)==5
 ix=np.concatenate([r[1] for r in outcomes])
 assert np.array_equal(np.sort(ix),np.arange(len(y)))
 for m in outcomes[0][-1]:
  z=np.concatenate([r[-1][m] for r in outcomes])
  for table,arm,budgets in [('overall_metrics',None,[None]),('fixed_candidate_metrics','RF',[.1]),('high_yield_metrics',m,[.05,.10,.20])]:
   ref=original(table);q=ref[(ref.protocol=='product_scaffold')&(ref.model==m)]
   for f in budgets:
    lock=np.concatenate([top(r[-1][arm],ids[r[1]],f) for r in outcomes]) if arm else np.ones(len(ix),bool)
    if table=='high_yield_metrics':
     vals=screen(z,y[ix],lock);row=q[q.budget==f].iloc[0]
    else:
     vals=metrics(z[lock],y[ix][lock]);row=q.iloc[0]
    for key,val in vals.items():assert np.isclose(row[key],val,atol=1e-6,rtol=0),(m,key,val,row[key])
 ref=original('paired_bootstrap')
 count=0;diff=[]
 for u in analyze(outcomes,'product_scaffold'):
  if u['arm']!='N0':continue
  m=ref[(ref.protocol=='product_scaffold')&(ref.arm=='N0')&(ref.reference==u['reference'])&(ref.metric==u['metric'])]
  assert len(m)==1
  for f in ('gain','low','high'):diff.append(abs(float(m.iloc[0][f])-u[f]))
  count+=1
 print('Verified outcomes',len(ix),'comparisons',count,'max delta',max(diff))
 assert count==28 and max(diff)<1e-6
 save('cross_platform_checks.json',dict(base=base,records=len(ix),arms=list(outcomes[0][-1]),checks=['ids','no group intersection','development and test SHA','regression','fixed RF list','selection 5/10/20%'],paired_rows=count,max_difference=max(diff),resamples=3000,GNAN_complete_protocols=['product_scaffold'],Y1_prefix=dict(parts=2,expected=3,total_tensors=201,recoverable=178,usable='bank 1 predictions and metrics only, not model or optimizer')))
def merge():
 files=['development_metrics','learning_curves','training_status']
 df,lc,ts=[original(n) for n in files]
 for name in ['small_2_F5','small_2_F-FFN']:
  a,b=plans['product_scaffold_1'][-1][1];m=name.split('_')[-1]
  p=D/(name+'.pt');z=ck(p);assert z['done'] and np.array_equal(b,z['idx'])
  assert z['sig']==sha([ids[a].tolist(),ids[b].tolist(),read(H/'small_config.json'),m,digest(H/'small.py'),digest(H/'capacity.py')])
  out=z['pred'];secs=sum(x['seconds'] for x in z['hist'])
  vals=dict(model=name,bank=2,scope='development',epochs=len(z['hist']),time_s=secs,params=z['n_params'],**metrics(out,y[b]),**screen(out,y[b],top(out,ids[b],.1)))
  df=pd.concat([df[df.model!=name],pd.DataFrame([vals])],ignore_index=True)
  lc=pd.concat([lc[lc.model!=name],pd.DataFrame(z['hist']).assign(model=name,bank=2)],ignore_index=True)
  ts=pd.concat([ts[ts.run!=name],pd.DataFrame([dict(run=name,epochs=len(z['hist']),complete=True,params=z['n_params'],timed_seconds=secs,signature=z['sig'],bytes=p.stat().st_size)])],ignore_index=True)
 for n,d in zip(files,[df,lc,ts]):d.to_csv(H/(n+'.csv'),index=False)
 mini=df[df.model.str.startswith('small_')].sort_values('model');assert len(mini)==28
 mini.to_csv(H/'representation_metrics.csv',index=False)
 mini[~mini.model.str.endswith('_F2')].to_csv(H/'cross_attention_metrics.csv',index=False)
 import refresh as r
 r.mpl.rcParams['font.family']='Noto Sans CJK JP'
 r.checkpoint_summary=lambda:None
 r.publish()
 print(mini.groupby(mini.model.str.split('_').str[-1]).MAE.mean())
if __name__=='__main__':
 if 'check' in sys.argv:check()
 if 'merge' in sys.argv:merge()

