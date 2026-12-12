"""Execute in the workspace containing repo/, private/, author_gnan/. Trusted personal archives only."""
from pathlib import Path
import sys,json,pickle,csv,hashlib,os,collections,platform
import numpy as np
H=Path(__file__).resolve().parent
D=Path('private')
P=Path(os.getenv('RSAY','../RSAY_resume/private/rsay'))
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,d):(H/f).write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda x:x.item())+'\n',encoding='utf8')
def sha(obj):return hashlib.sha256(obj if isinstance(obj,bytes) else json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def digest(f):return sha(Path(f).read_bytes())
ref=read(H.parent/'rsay_v1/data_audit.json')
man=read(H.parent/'role_site_feature_selection_v11/chapter4_feature_manifest.json')
def load(f):
 s,o=pickle.load(open(P/f,'rb'));assert s==ref['protocol_sha256'];return o
rows,whole,ids,y,plans=load('p0/input.pkl')
assert sha(ids.tolist())==ref['record_id_sha256'] and sha(man)==ref['verified_manifest_sha256']
assert len(ids)==len(set(ids))==4627 and np.isfinite(y).all() and min(y)>=0 and max(y)<=100
def parts(r):
 return [*r['role_pair'],*['.'.join(v for _,v,ok in r['condition_structures'][k] if ok) for k in ['CatalystSMILES','SolventSMILES']],r['product']]
fields=[parts(r) for r in rows]
def verify():
 checks={}
 for m in man:
  k=m['protocol']+'_'+str(m['fold'])
  a,c,b,g,bank=plans[k]
  sets=[a,c,b]
  assert len(bank)==4 and len(set(np.concatenate(sets)))==sum(map(len,sets))
  for i,u in enumerate(sets):
   assert sha(ids[u].tolist())==m[['development','calibration','test'][i]+'_sha256']
   for v in sets[:i]:assert not set(g[u])&set(g[v])
  for (x,z),q in zip(bank,m['inner']):
   assert not set(g[x])&set(g[z]) and set(x)|set(z)==set(a)
   assert sha(ids[x].tolist())==q['fit_sha256'] and sha(ids[z].tolist())==q['validate_sha256']
  assert sorted(np.concatenate([s for _,s in bank]))==sorted(a)
  f=lambda u:{tuple(sorted(rows[j]['pair'])) for j in u}
  checks[k]=dict(n=list(map(len,sets)),manifest_sha256=sha(m),duplicate_pairs_dev_test=len(f(a)&f(b)),group_overlaps=0)
 return checks
def gnverify():
 a=Path('author_gnan'); tree=read(a/'tree.json');assert tree['sha']=='070fc4540999265f389ee9c08ae21c5a32057e09'
 for name in ['model.py','run.py','util.py','data/get_data.py','dataset.py']:
  b=(a/name).read_bytes().replace(b'\r\n',b'\n')
  assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==next(x['sha'] for x in tree['tree'] if x['path']==name),name
 return tree['sha']
if __name__=='__main__':
 import torch,rdkit,pandas as pd,psutil
 from rdkit import Chem
 checks=verify()
 save('leakage_checks.json',dict(outer_hashes=45,inner_hashes=120,checks=checks,limitation='target supplied a priori is a retrospective assumption; mapping not an N0/Y input'))
 a=P.parent/'suzuki1'
 for nm,h in ref['input_sha256'].items():assert digest(a/'input'/nm)==h
 with open(a/'input/suzuki1.csv',encoding='utf-8-sig',newline='') as f:n=sum(1 for _ in csv.DictReader(f))
 assert n==4684
 mols=sorted({s for r in rows for s in r['pair']});ok=set();dl=[]
 for s in mols:
  m=Chem.MolFromSmiles(s);i=sha([json.dumps(ref['cache_signature'],separators=(',',':')),s,Chem.GetFormalCharge(m),sum(t.GetNumRadicalElectrons() for t in m.GetAtoms())])
  f=a/'work/quantum_fusion/molecules'/(i+'.json');dl.append([i,digest(f)])
  if read(f)['status']=='ok':ok.add(s)
 assert sha(dl)==ref['cache_sha256']
 stat=dict(raw=n,N=len(rows),high=sum(y>=80),exact80=sum(y==80),ambiguous=sum(not r['unambiguous_boron'] for r in rows),substrates=len(mols),xtb_success=len(ok),bilateral=sum(set(r['pair'])<=ok for r in rows),missing_graphs_by_slot=[sum(not r[j] for r in fields) for j in range(5)],input_hashes=ref['input_sha256'],cache_sha256=sha(dl),ids_hash=sha(ids.tolist()),pkl=digest(P/'p0/input.pkl'),unique_input_tuples=len(set(map(tuple,fields))),manifest_sha256=sha(man))
 print(stat['N'],stat['high'],stat['exact80'],len(ok),stat['bilateral'])
 if len(sys.argv)>1:
  df=pd.concat([pd.read_csv(f) for f in Path(sys.argv[1]).glob('graph_product_scaffold_gnan_*.csv')])
  stat['historical_GNAN']=dict(n=len(df),mae=(df.y-df.prediction).abs().mean(),folds=df.groupby('fold')[['budget_epochs','selected_epoch','n_fit','n_val']].first().to_dict('index'))
  print(stat['historical_GNAN'])
 save('data_audit.json',stat)
 save('environment.json',dict(python=platform.python_version(),cpu=os.cpu_count(),ram_gib=psutil.virtual_memory().total/2**30,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),vram=torch.cuda.get_device_properties(0).total_memory,rdkit=rdkit.__version__))
 print(gnverify())
