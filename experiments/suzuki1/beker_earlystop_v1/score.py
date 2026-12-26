"""Read frozen checkpoints, aggregate out-of-sample results, never write restricted rows to Git."""
import csv,os,json,sys
from collections import defaultdict
from pathlib import Path
from train import H,D,V,O,audit,cfg,models,np,rule,digest,ix
td=Path(os.environ['TD_OUT'])
lock=json.loads((V.parent/'transfer_decision_v2/lock.json').read_text())['fitfiles']
Y=np.load(H/'data.npz');ids=Y['ids'];y=Y['y'];keep=Y['keep']
old={(r['protocol'],r['model']):r for r in csv.DictReader((V/'metrics.csv').open(encoding='utf-8-sig')) if r['sample']=='full'}
def selected(p,b):
 return np.lexsort((ids[b],-p))[:int(np.ceil(len(b)*.1))]
def stats(records,model):
 errs=[];truth=[];chosen=[];rferr=[]
 for b,g,p in records:
  v=p[model]
  assert v.shape==b.shape and np.isfinite(v).all()
  err=v-y[b];errs.extend(err);truth.extend(y[b]);chosen.extend(y[b[selected(v,b)]])
  if 'RF' in p:rferr.extend(np.abs(err[selected(p['RF'],b)]))
 e=np.array(errs);h=int(np.sum(np.array(chosen)>=80))
 return dict(n=len(e),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),r2=1-np.mean(e**2)/np.var(truth),bias=e.mean(),severe=(np.abs(e)>20).mean(),budget=len(chosen),hits=h,precision=h/len(chosen),rf_list_mae=np.mean(rferr) if rferr else '')
def boot(rows,tests):
 rng=np.random.default_rng(cfg['bootstrap']['seed']);z=np.zeros((3000,len(tests)+1));wins=np.zeros(len(tests),int);n=0
 for b,g,p in rows:
  _,ixg=np.unique(g,return_inverse=True)
  a={k:np.abs(w-y[b]) for k,w in p.items()}
  v=np.column_stack([np.bincount(ixg,weights=a[base]-a[targ]) for base,targ in tests]+[np.bincount(ixg)])
  ng=len(v);n+=ng;wins+=(v[:,:-1].sum(0)>0)
  for i in range(0,3000,100):
   sel=rng.integers(0,ng,(100,ng))+ng*np.arange(100)[:,None]
   z[i:i+100]+=np.bincount(sel.ravel(),minlength=ng*100).reshape(100,ng)@v
 return np.percentile(z[:,:-1]/z[:,[-1]],[2.5,97.5],axis=0).T,wins,n
def load_pair(name,key):
 path=O/(name+'_'+key+'.npz');meta=path.with_suffix('.json')
 f=json.loads(meta.read_text());e=f['selected'];s=f['stop']
 assert f['protocol']==audit['protocol'] and f['key']==key and f['model']==name
 with np.load(O/('cv_'+key+'.npz')) as cv:
  assert [[ix(ids[cv['u'+str(i)]]),ix(ids[cv['v'+str(i)]])] for i in range(4)]==audit['parts'][key]['inner']
  sizes=[len(cv['v'+str(i)]) for i in range(4)]
  assert sizes==f['sizes'] and sum(sizes)==len(cv['a'])
  assert set(cv['a']).isdisjoint(set(cv['b'])|set(cv['cal']))
 pooled=np.average([np.load(O/(path.stem+f'_cv{i}.npz'))['curve'][:s,0] for i in range(4)],weights=sizes,axis=0)
 assert rule(pooled)==(e,s) and np.array_equal(pooled,f['mae'])
 part=H/('part_'+key+'.npz');assert digest(part)==audit['parts'][key]['part']
 with np.load(part) as a,np.load(path) as z,np.load(H/path.name) as h:
  b=a['b'];g=a['g']
  assert np.array_equal(b,z['b']) and np.array_equal(b,h['b']) and z['lock'].item()==digest(meta)
  assert int(z['e'])==e and int(z['stop'])==s and np.array_equal(pooled,z['curve'])
  assert len(z['train'])==max(30,e) and np.isfinite(z['train']).all()
  dif=float(np.abs(z['p30']-h['p']).max())
  assert np.isclose(dif,z['gap'])
  for epoch in (30,e):
   assert sum(z[f'w{epoch}_{i}'].size for i in range(6))==int(h['nparam'])
  return dict(best=e,stopped=s,dev_best=pooled[e-1],dev30=pooled[29],dev50=pooled[49],best_after30=pooled[30:].min(),refit_epochs=len(z['train']),parameters=int(h['nparam']),max_abs_old30=dif,refit_sd=z['p'].std()), {'stop':z['p'],'e30':z['p30'],'original':h['p']},b,g,pooled
def write(f,rows):
 with (D/f).open('w',encoding='utf-8',newline='') as a:
  w=csv.DictWriter(a,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
  for r in rows:w.writerow({k:(f'{v:.7f}' if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})
def main(stage):
 folds=[];metrics=[];pairs=[];curves=[];log=[]
 for pr in cfg['protocols']:
  sets=[];done=[];tests=[]
  for name in models:
   if stage=='P1' and (pr!='recipe' or name!='coarseLig'):continue
   if stage=='P2' and name not in ('coarseLig','papercoarseLig'):continue
   if stage=='Final' or stage in ['P1','P2']:assert all((O/f'{name}_{pr}_{i}.npz').is_file() for i in range(1,6)),(pr,name)
   if not all((O/f'{name}_{pr}_{i}.npz').is_file() for i in range(1,6)):continue
   done.append(name)
   for i in range(5):
    key=pr+'_'+str(i+1);stat,p,b,g,q=load_pair(name,key)
    detail=dict(protocol=pr,model=name,fold=i+1)
    log.append(dict(**detail,**stat))
    if i==0:q0=[]
    q0.append(q)
    if len(sets)<=i:
     base={}
     if pr!='B80':
      f=td/f'dec_{key}.npz';assert digest(f)==lock[f.name]
      with np.load(f) as z:
       assert np.array_equal(z['idx'][-len(b):],b)
       base={m:z[m][-len(b):] for m in ['RF','ST','K']}
     with np.load(H/f'bank_{key}.npz') as bank:
      assert np.array_equal(b,bank['b'])
      if 'Xjoint' in bank.files:base['Xjoint']=bank['Xjoint']
     sets.append((b,g,base))
    row=sets[i];assert np.array_equal(row[0],b) and np.array_equal(row[1],g)
    for variant in p:
     nm=name+'_'+variant;row[2][nm]=p[variant]
     folds.append(dict(**detail,variant=variant,**stats([row],nm)))
   for ii in range(min(map(len,q0))):curves.append(dict(protocol=pr,model=name,epoch=ii+1,dev_mae_mean=np.mean([q[ii] for q in q0]),dev_mae_sd=np.std([q[ii] for q in q0])))
   stop=name+'_stop';tests.append((name+'_e30',stop))
   if pr!='B80':tests.extend([(stop,m) for m in ('RF','K','ST')])
   if name.endswith('coarseLig') and 'Xjoint' in sets[0][2]:tests.append((stop,'Xjoint'))
  if not sets:continue
  bs=np.concatenate([b for b,g,p in sets])
  assert len(set(bs))==len(bs)==(4609 if pr in ['leaving_unseen','boryl_unseen'] else 4613) and keep[bs].all()
  met={key:stats(sets,key) for key in sets[0][2]}
  for key,rr in met.items():
   if key.endswith('_original'):
    assert abs(rr['mae']-float(old[pr,key[:-9]]['mae']))<1e-6
   metrics.append(dict(protocol=pr,method=key,**rr))
  intervals,wins,groups=boot(sets,tests)
  for (a,b),c,w in zip(tests,intervals,wins):
   pairs.append(dict(protocol=pr,reference=a,target=b,gain=met[a]['mae']-met[b]['mae'],lo=c[0],hi=c[1],n_groups=groups,won=w))
 for fname,rs in [('epochs',log),('fold_metrics',folds),('metrics',metrics),('paired',pairs),('dev_curves',curves)]:
  if stage!='inspect':write(fname+'.csv',rs)
 print('verified',len(log),'model-folds; epoch30 max difference',max(r['max_abs_old30'] for r in log),'best epoch range',min(r['best'] for r in log),max(r['best'] for r in log))
 print([(r['method'],round(r['mae'],3),round(r['r2'],3)) for r in metrics if r['protocol']=='recipe' and (r['method'] in ['coarseLig_e30','RF','K','ST','Xjoint'] or 'stop' in r['method'])])
 print('primary',pairs[0])
if __name__=='__main__':main(sys.argv[1])
