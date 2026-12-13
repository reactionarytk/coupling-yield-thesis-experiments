"""Descriptive audits only. Never use these outcomes to retune the historical models."""
from audit import H,D,old,save,ck,hashfile
import sys, numpy as np,pandas as pd
sys.path.insert(0,str(old))
import data as d
from score import top,metrics,screen
from sklearn.model_selection import GroupShuffleSplit
def main():
 checks=d.verify()
 f=d.fields;rs=d.rows
 meta={'total':len(rs),'I0':'separate molecular slots, target incl.; GNAN and BERT lack typed reagent and temperature','I1':'same two substrate, target, parseable solvent and catalyst fields only, no extra typed data for any model','I2':'I1 plus typed fields, mask and fitted temperature encoding. Extended versions only.','historical':d.read(old/'input_parity.json'),'structured_reagent':'no source slot, no ligand/base assignments made'}
 for j,n in enumerate(['CatalystSMILES','SolventSMILES','Reagent']):
  meta[n]=dict(typed_present=sum(any(v.startswith(n+'=') and not v.endswith('=<missing>') for v in r['typed']) for r in rs),molecular_present=sum(bool(row[2+j]) for row in f) if j<2 else None)
 meta['temperature']=dict(d.collections.Counter(r['temperature'][-1] for r in rs))
 meta['unique_product_strings']=len(set(x[4] for x in f))
 meta['unique_pairs']=len(set(tuple(sorted(x[:2])) for x in f))
 save('input_parity.json',meta)
 groups=[d.sha([sorted(x[:2]),x[-1],sorted(r['typed'].items()),r['temperature']]) for x,r in zip(f,rs)]
 combined=[];unknown=[];idxs={};summ=[]
 def describe(k,a,b):
  pairs=[tuple(sorted(x[:2])) for x in f]
  prod=[x[4] for x in f]
  def hits(keys):
   known=set(keys[i] for i in a)
   return sum(keys[i] in known for i in b)
  summar=dict(protocol=k,n_fit=len(a),n_test=len(b),pair_seen=hits(pairs),product_seen=hits(prod),duplicate_input=hits(groups),fit_hash=d.sha(d.ids[a].tolist()),test_hash=d.sha(d.ids[b].tolist()))
  summ.append(summar)
  for n in ['CatalystSMILES','SolventSMILES','Reagent']:
   def values(i):return {v for v in rs[i]['typed'] if v.startswith(n+'=') and not v.endswith('=<missing>')}
   known=set().union(*(values(i) for i in a))
   unknown.append(dict(split=k,field=n,n_test=len(b),any_unseen=sum(bool(values(i)-known) for i in b)))
  return summar
 def randomsplit(k,ix,n,seed):
  rng=np.random.default_rng(seed)
  blocks={}
  for i in ix:blocks.setdefault(groups[i],[]).append(i)
  order=list(blocks);rng.shuffle(order);aa=[];bb=[]
  for key in order:
   (aa if len(aa)+len(blocks[key])<=n else bb).extend(blocks[key])
  a=np.array(aa);b=np.array(bb)
  assert len(a)==n and describe(k,a,b)['duplicate_input']==0
  idxs[k+'_fit']=a;idxs[k+'_test']=b
 for seed in [524,525,526]:randomsplit('random_'+str(seed),np.arange(len(rs)),round(.7*len(rs)),seed)
 for k,(a,c,b,g,bank) in d.plans.items():
  describe(k,a,b)
  if not k.startswith('product_scaffold'):continue
  randomsplit('matched_'+k,np.r_[a,b],len(a),524+int(k[-1]))
  z=ck(d.D/f'N0_{k}_0.pt')
  assert z['done'] and np.array_equal(z['idx'],b)
  assert z['sig']==d.sha([d.digest(old/'protocol.json'),d.digest(old/'gn.py'),d.ids[a].tolist(),d.ids[b].tolist(),len(z['hist'])])
  r=d.load('p5/'+k+'.pkl')['all','historical']
  assert np.array_equal(r.id,d.ids[b]) and np.allclose(r.y,d.y[b])
  p=top(r.point.to_numpy(),d.ids[b],.1)
  assert np.array_equal(p,r.selected)
  seen=[set(f[i][j] for i in a) for j in (0,1)]
  combined.append(pd.DataFrame(dict(role=[('both' if f[i][1] in seen[1] else 'boryl_only') if f[i][0] in seen[0] else ('leaving_only' if f[i][1] in seen[1] else 'neither') for i in b],y=d.y[b],GNAN=z['pred'],RF=r.point.to_numpy(),locked=p,gnsel=top(z['pred'],d.ids[b],.1))))
 np.savez_compressed(D/'random_ids.npz',**idxs)
 pd.DataFrame(summ).to_csv(H/'split_coverage.csv',index=False)
 pd.DataFrame(unknown).to_csv(H/'condition_coverage.csv',index=False)
 frame=pd.concat(combined,ignore_index=True);u=[]
 for arm,col in [('GNAN','gnsel'),('RF','locked')]:
  v=frame[arm].to_numpy();y=frame.y.to_numpy();sel=frame[col].to_numpy()
  locked=frame.locked.to_numpy()
  assert abs(abs(v-y).mean()-dict(GNAN=15.666603,RF=14.208632)[arm])<1e-5
  assert sel.sum()==462 and (y[sel]>=80).sum()==dict(GNAN=273,RF=323)[arm]
  assert locked.sum()==462 and (y[locked]<80).sum()==139
  for label,g in frame.groupby('role'):
   u.append(dict(arm=arm,role=label,mean_y=g.y.mean(),sd_y=g.y.std(ddof=0),median_y=g.y.median(),high=(g.y>=80).sum(),**metrics(g[arm].to_numpy(),g.y.to_numpy())))
 pd.DataFrame(u).to_csv(H/'structure_support_metrics.csv',index=False)
 print(pd.DataFrame(u)[['arm','role','n','mean_y','MAE']].to_string(index=False))
 save('split_audit.json',dict(previous_manifest_checks=checks,groups=len(set(groups)),duplicate_key='unordered substrate pair, specified target, typed conditions with values and temperature',heldout='no augmentation; independent 70:30 diagnostic random pools; matched exclude corresponding calibration; random runs not eligible for official evaluation',frozen_gnan_rf='verified 4627 ids and yields, two MAEs, ordered RF list, two hit counts and 139 misses',random_ids=hashfile(D/'random_ids.npz')))
if __name__=='__main__':main()

