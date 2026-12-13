"""Non-selective diagnostic. Always use the first scaffold inner bank and its original RF."""
from score import *
from refresh import table
def run():
 verify()
 key='product_scaffold_1'
 a,b=plans[key][4][0]
 base=Path(os.getenv('SCAY','../private/scay'))/'base'/f'{key}-1.pkl'
 code,p=pickle.loads(base.read_bytes())
 assert code==sha(read(H.parent/'scay_v1/protocol.json')) and np.array_equal(p['idx'],b)
 assert len(b)==740 and len(a)==2220
 z={'RF':p['RF'],'XGB':load('p1/pred/'+key+'-1.pkl')['xgb0']}
 for arm in ['M3','M4']:
  obj=ck(D/f'rsgt/runs/dev/{key}_1_{arm}_524.pt')
  assert np.array_equal(obj['indices'],b)
  z[arm]=obj['pred']
 old=pd.read_csv(H/'development_metrics.csv')
 old=old[old.bank==1].set_index('model')
 sig=pd.read_csv(H/'training_status.csv').set_index('run')
 for arm in ['Y0','Y1']:
  o=ck(D/(f'{arm}_{key}_1.pt' if arm=='Y0' else 'Y1_development_predictions_only.pt'))
  assert o['done'] and np.array_equal(o['idx'],b)
  assert o['signature']==sig.loc[f'{arm}_{key}_1','signature']
  z[arm]=o['pred']
  if arm=='Y1':z['Y2']=o['Y2']
 for f in sorted((D/'finished').glob('small_1_*.pt')):
  o=ck(f);assert np.array_equal(o['idx'],b) and o['sig']==sig.loc[f.stem,'signature']
  z[f.stem]=o['pred']
 for arm,sub in [('Y0-CPU','Ycontrol_cpu'),('Y0-D-CPU','Yprobe_cpu')]:
  o=ck(D/sub/f'Y0_{key}_1.pt')
  if o['done']:
   assert np.array_equal(o['idx'],b) and len(o['hist'])==10
   z[arm]=o['pred']
 lock=top(z['RF'],ids[b],.1);out=[];screens=[];fixed=[]
 for m,pred in z.items():
  assert pred.shape==b.shape and np.isfinite(pred).all()
  meta=dict(scope='scaffold_development_1_bank_1',model=m,fit_hash=sha(ids[a].tolist()),validation_hash=sha(ids[b].tolist()))
  common=metrics(pred,y[b])
  if m in old.index:assert abs(common['MAE']-old.loc[m,'MAE'])<1e-6,m
  f=metrics(pred[lock],y[b][lock]);fixed.append(dict(**meta,misses=int((y[b][lock]<80).sum()),**f))
  for budget in [.05,.1,.2]:
   r=screen(pred,y[b],top(pred,ids[b],budget))
   screens.append(dict(**meta,budget=budget,**r))
   if budget==.1:out.append(dict(**meta,**common,**r,RF_fixed_MAE=f['MAE'],source='row matched'))
 n=old.loc['N0']
 out.append(dict(**{**meta,'model':'N0'},**{k:n[k] for k in [*common,*r]},source='prior development summary only'))
 put('matched_bank1',out);put('matched_bank1_screening',screens);put('matched_bank1_fixed',fixed)
 df=pd.DataFrame(out).set_index('model').reindex(['RF','XGB','M3','M4','N0','Y0','Y1','Y2','small_1_F2','small_1_F4','small_1_F5','Y0-CPU','Y0-D-CPU']).dropna(subset=['MAE'])
 df.index=['GINE v1' if s=='M3' else 'RSGT v1' if s=='M4' else 'GNAN' if s=='N0' else s.replace('small_1_','') for s in df.index]
 df=df.reset_index()[['index','MAE','RMSE','R2','hits','AP','RF_fixed_MAE']]
 df['hits']=df.hits.astype(int)
 df.columns=['模型','MAE','RMSE','R²','命中 / 74','AP','固定名单 MAE']
 return df
if __name__=='__main__':print(table(run()))


def repeated():
 verify()
 key='product_scaffold_1'
 records=[];summary=[]
 prior=pd.read_csv(H/'development_metrics.csv')
 sign=pd.read_csv(H/'training_status.csv').set_index('run')
 for j,(a,b) in enumerate(plans[key][-1],1):
  code,p=pickle.loads((Path(os.getenv('SCAY','../private/scay'))/'base'/f'{key}-{j}.pkl').read_bytes())
  assert code==sha(read(H.parent/'scay_v1/protocol.json')) and np.array_equal(p['idx'],b)
  z={'RF':p['RF'],'XGB':load(f'p1/pred/{key}-{j}.pkl')['xgb0']}
  for arm in ['M3','M4']:
   obj=ck(D/f'rsgt/runs/dev/{key}_{j}_{arm}_524.pt')
   assert np.array_equal(obj['indices'],b)
   z[arm]=obj['pred']
  f=D/f'finished/small_{j}_F2.pt';o=ck(f)
  assert np.array_equal(o['idx'],b) and o['sig']==sign.loc[f.stem,'signature']
  z['Morgan-MLP']=o['pred']
  oc,frame=pickle.loads((Path(os.getenv('SCAY','../private/scay'))/'oof'/f'{key}-{j}.pkl').read_bytes())
  q=frame['data']
  assert oc==code and np.array_equal(q.idx,b) and np.array_equal(q.id,ids[b]) and np.allclose(q.RF,z['RF'])
  for arm in ('F1','F2','F4'):z['RSAY '+arm]=q[arm].to_numpy()
  lock=top(z['RF'],ids[b],.1)
  old=prior[prior.bank==j].set_index('model')
  for name,v in z.items():
   r=metrics(v,y[b])
   if not name.startswith('RSAY'):assert abs(r['MAE']-old.loc[f.stem if name=='Morgan-MLP' else name,'MAE'])<1e-6
   records.append(dict(bank=j,model=name,**r,**screen(v,y[b],top(v,ids[b],.1)),**{'fixed_'+k:q for k,q in metrics(v[lock],y[b][lock]).items()},misses=int(sum(y[b][lock]<80))))
  for arm in ['G0','G1','G-FFN','F2','F4','F5','F-FFN']:
   err=old.loc[f'small_{j}_{arm}','MAE']
   rf=old.loc['RF','MAE'];gn=old.loc['N0','MAE']
   summary.append(dict(bank=j,model=arm,mae=err,delta_RF=err-rf,delta_GNAN=err-gn,within_03_both=err<=min(rf,gn)+.3))
 put('development_fixed_four',records);put('development_competitiveness',summary)
 t=pd.DataFrame(records)
 return t.pivot(index='bank',columns='model',values='fixed_MAE'),pd.DataFrame(summary).groupby('model').within_03_both.sum()
if __name__=='__main__':print(repeated())
