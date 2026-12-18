"""Read-only probe for local 524 archive. Run from 524 with RDKit 2023.09.6. Never load untrusted artifacts."""
from pathlib import Path
import json
import numpy as np,pickle,hashlib
from rdkit import Chem,RDLogger
from collections import Counter
from functools import lru_cache
RDLogger.DisableLog('rdApp.*')
import os, sys, time
HERE=Path(__file__).resolve().parent
out=Path(os.environ['PG_OUT']).resolve()
root=Path(os.environ['PG_SOURCE']).resolve()
assert HERE.parents[2] not in out.parents and out != HERE.parents[2]
out.mkdir(exist_ok=True,parents=True)
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def export(path,obj):
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def save(name,**obj):
 path=out/name
 tmp=path.with_suffix('.temp')
 with tmp.open('wb') as f:np.savez_compressed(f,**obj)
 tmp.replace(path)
assert digest(root/'rsay/p0/input.pkl')=='e1f11a249dbb46acd68a410aa07be17c1e4cd7a5f5ae291c012ee2f6ca68f3d0'
assert digest(root/'rsay/p0/views.pkl')=='170bbbe24a0dcd86d6c1ecc7e330505651fbbE5cdf81b65275893ef5c7595ee6'.lower()
class R(pickle.Unpickler):
 def find_class(self,mod,n):
  if (mod.startswith('numpy') and n in ['_reconstruct','dtype','ndarray','scalar','_frombuffer']) or (mod,n)==('scipy.sparse._csr','csr_matrix'):return super().find_class(mod,n)
  raise ValueError((mod,n))
def read(n):
 with open(root/'rsay'/'p0'/(n+'.pkl'),'rb') as f:sig0,obj=R(f).load()
 assert sig0=='d196f3166feffe8c2b3ba39f27371a4c56c57bdb6de2bb47b0860f39bb3b5e1b'
 return obj
rows,whole,ids,y,plans=read('input')
ce,mats,_=read('views')
qm=root/'suzuki1/work/quantum_fusion/molecules'
from rdkit.Chem import AllChem
from rdkit import rdBase
audit=json.loads((HERE.parent/'rsay_v1/data_audit.json').read_text(encoding='utf8'))
sig=json.dumps(audit['cache_signature'],separators=(',',':'))
@lru_cache(None)
def data(s):
 m=Chem.RemoveHs(Chem.MolFromSmiles(s))
 key=hashlib.sha256(json.dumps([sig,s,Chem.GetFormalCharge(m),sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())],separators=(',',':')).encode()).hexdigest()
 rec=json.loads((qm/(key+'.json')).read_text())
 st=rec['optimizer_status'] if rec['status']=='ok' else -1
 if st is None:st=2
 if st>=0:assert rec['symbols']==[u.GetSymbol() for u in Chem.AddHs(m).GetAtoms()]
 return st,rec,m,key
@lru_cache(None)
def sites(s):
 m=data(s)[2]; rk=Chem.CanonicalRankAtoms(m,breakTies=False)
 ret={}
 for a in m.GetAtoms():
  if a.GetIsAromatic() and a.GetAtomicNum()==6:
   for n in a.GetNeighbors():
    if n.GetAtomicNum() in (17,35,53):ret[a.GetIdx()]=(rk[a.GetIdx()],n.GetSymbol())
 return ret
def match(r,c):
 ss=sites(r['role_pair'][1]);un=set(ss.values())
 if c not in ss:return 0
 if len(un)==1:return 1
 if len(set(t[1] for t in un))==1:return 2
 return 3
def kinds_array():return np.array([match(r,int(c)) for r,c in zip(rows,ce[:,1,0])])
def crowd(m,c):
 if c<0:return None
 a=m.GetAtomWithIdx(c)
 if a.GetAtomicNum()!=6 or not a.GetIsAromatic():return None
 bonds=[v for v in a.GetBonds() if v.GetIsAromatic() and v.IsInRing()]
 if len(bonds)!=2:return None
 return sum(any(not e.IsInRing() and e.GetOtherAtom(b.GetOtherAtom(a)).GetAtomicNum()>1 for e in b.GetOtherAtom(a).GetBonds()) for b in bonds)
@lru_cache(None)
def cuts(smiles):
    m=Chem.MolFromSmiles(smiles)
    symmetry=Chem.CanonicalRankAtoms(m,breakTies=False)
    result=[]
    for bond in m.GetBonds():
        if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:continue
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        frag=Chem.FragmentOnBonds(m,[bond.GetIdx()],dummyLabels=[(0,0)])
        parts=Chem.GetMolFrags(frag)
        if len(parts)!=2:continue
        left,right=sorted(parts,key=lambda p:i not in p)
        if j not in right:continue
        l,r=[Chem.MolFragmentToSmiles(frag,list(p),isomericSmiles=True) for p in [left,right]]
        result.append((l,r,i,j))
    return result,list(symmetry)

def infer(pair,target):
    # Consider both orientations of every non-ring single-bond cut.
    lookup=[]
    for s in pair:
        choices={}
        for x,y,i,j in cuts(s)[0]:
            choices.setdefault(x,set()).add(i)
            choices.setdefault(y,set()).add(j)
        lookup.append(choices)
    hypotheses=set()
    for x,y,_,_ in cuts(target)[0]:
        for l,r in [(x,y),(y,x)]:
            for u in lookup[0].get(l,()):
                for v in lookup[1].get(r,()):
                    hypotheses.add((cuts(pair[0])[1][u],cuts(pair[1])[1][v]))
    return hypotheses


def sha(ids):return hashlib.sha256(json.dumps(ids.tolist(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def diaryl(j):
 if kinds[j]==0:return None
 m,n=[data(s)[2] for s in rows[j]['role_pair']]
 c,h=map(int,ce[j,:,0])
 if c<0 or not any(v.GetAtomicNum()==5 for v in m.GetAtomWithIdx(c).GetNeighbors()):return None
 z=(crowd(m,c),crowd(n,h))
 if None not in z:return z
def unique(j):
 r=rows[j]
 if min(ce[j,:,0])<0:return False
 expected=tuple(cuts(s)[1][int(v)] for s,v in zip(r['role_pair'],ce[j,:,0]))
 return infer(r['role_pair'],r['product'])=={expected}
p=[tuple(r['role_pair']) for r in rows]
periodic=Chem.GetPeriodicTable()
def unit(a):return a/np.linalg.norm(a)
def project(xyz,c,h,ring,keep):
 # z points to the removed handle. The ring axis fixes the azimuth modulo 180 deg.
 w=unit(xyz[h]-xyz[c]); ref=xyz[ring[0]]-xyz[ring[1]]
 a=unit(ref-w*(w@ref))
 return (xyz[keep]-xyz[c])@np.stack([a,np.cross(w,a),w],axis=1)
@lru_cache(None)
def get_part(s,c,k,new=False):
 state,rec,m,_=data(s)
 a=m.GetAtomWithIdx(c)
 ring=[b.GetOtherAtomIdx(c) for b in a.GetBonds() if b.GetIsAromatic() and b.IsInRing()]
 h=[n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() in ((5,) if k==0 else (17,35,53))]
 assert len(ring)==2 and len(h)==1
 h=h[0]
 rw=Chem.RWMol(m);rw.RemoveBond(c,h)
 frags=Chem.GetMolFrags(rw)
 retained=next(g for g in frags if c in g)
 if h in retained or len(frags)!=2:return
 d=Chem.GetDistanceMatrix(m)[c]
 keep=[i for i in retained if 1<=d[i]<=3 and m.GetAtomWithIdx(i).GetAtomicNum()>1]
 radii=np.array([periodic.GetRvdw(m.GetAtomWithIdx(i).GetAtomicNum()) for i in keep])
 xyz=updated[s] if new and s in updated else np.asarray(rec['xyz'])
 return project(xyz,c,h,ring,keep),radii
def curve(a,b,dist=1.48):
 aa,rad=a;bb,rb=b
 # proper rotation flip of y and z on the right fragment
 t=np.arange(36)*np.pi/18
 cs=np.cos(t)[:,None]; sn=np.sin(t)[:,None]
 rx,ry,rz=bb.T
 right=np.stack([cs*rx+sn*ry,sn*rx-cs*ry,np.broadcast_to(dist-rz,(36,len(rz)))],axis=2)
 sep=np.linalg.norm(aa[:,None,:]-right[:,None,:,:],axis=-1)
 slack=np.maximum(0,1.-sep/(rad[:,None]+rb[None,:]))
 return np.sum(slack**2,axis=(1,2))
def continue_ff(s):
 state,r,m,_=data(s)
 assert state==1
 h=Chem.AddHs(m)
 c=Chem.Conformer(h.GetNumAtoms())
 for i,a in enumerate(r['xyz']): c.SetAtomPosition(i,a)
 h.AddConformer(c)
 try:
  if r['force_field']=='MMFF94s':rc=AllChem.MMFFOptimizeMolecule(h,mmffVariant='MMFF94s',maxIters=1000)
  elif r['force_field']=='UFF':rc=AllChem.UFFOptimizeMolecule(h,maxIters=1000)
  else:raise ValueError('unknown')
  return rc,h.GetConformer().GetPositions()
 except Exception:return -2,None

updated={}
def scalar(a):
 # Quasi-uniform Fibonacci directions, equal-volume radial shells inside 3.5 A
 xyz,r=a
 from scipy.spatial.distance import cdist
 taken=(cdist(grid,xyz)<=r).any(axis=1)
 return [len(r),taken.mean(),taken[grid[:,2]>0].mean()]
i=np.arange(256)+.5
angle=np.pi*(3-np.sqrt(5))*i
h=1-2*i/256
v=np.stack([np.cos(angle)*np.sqrt(1-h*h),np.sin(angle)*np.sqrt(1-h*h),h],1)
grid=(v[None,:,:]*3.5*((np.arange(12)+.5)/12)[:,None,None]**(1/3)).reshape(-1,3)
@lru_cache(None)
def unit_features(s,c,k,new):
 pts=get_part(s,c,k,new)
 return scalar(pts)
def parts(j,new=True,other=None,calt=None):
 a,b=p[j]; l,t=map(int,ce[j,:,0])
 if other is not None:b=p[other][1];t=int(ce[other,1,0])
 if calt is not None:t=calt
 return (get_part(a,l,0,new),get_part(b,t,1,new))
def md(pair):
 values=curve(*pair)
 return np.array([values.mean(),values.std()])
def make(j,new):
 n,m=zval[j]
 atoms=[unit_features(s,int(ce[j,k,0]),k,new) for k,s in enumerate(p[j])]
 (na,va,fa),(nb,vb,fb)=atoms
 x=sites(p[j][1])[int(ce[j,1,0])][1]
 return [n,m,na,nb,va,vb,fa,fb,*[int(x==c) for c in ('Cl','Br','I')],n*m,max(n,m),va*vb,max(va,vb),fa*fb,max(fa,fb),*md(parts(j,new))]
def read_xyz():
 with np.load(out/'geometry_resume.npz') as f:
  updated.update({s:f[data(s)[3]] for s in set(s for r in p for s in r) if data(s)[3] in f})
def roles(key,i,a,b):
 h1,h2,flags,_=read('roles/'+key+'-'+str(i))
 assert (h1,h2)==(sha(ids[a]),sha(ids[b]))
 return flags[:,2]
def boundaries():
 man=json.loads((HERE.parent/'role_site_feature_selection_v11/chapter4_feature_manifest.json').read_text(encoding='utf8'))
 for rec in man:
  k=rec['protocol']+'_'+str(rec['fold'])
  t,c,v,g,banks=plans[k]
  assert (sha(ids[t]),sha(ids[c]),sha(ids[v]))==tuple(rec[q+'_sha256'] for q in ['development','calibration','test'])
  assert not(set(g[t])&set(g[c]) or set(g[t])&set(g[v]) or set(g[v])&set(g[c]))
  roles(k,0,t,v)
  assert len(banks)==4 and sorted(np.concatenate([b for a,b in banks]))==sorted(t)
  for j,(a,b) in enumerate(banks,1):
   assert set(a)|set(b)==set(t) and not set(g[a])&set(g[b])
   assert (sha(ids[a]),sha(ids[b]))==(rec['inner'][j-1]['fit_sha256'],rec['inner'][j-1]['validate_sha256'])
   roles(k,j,a,b)
 assert len(man)==15 and (len(set(ids)),int((y>=80).sum()))==(4627,1285)
 return dict(outer_pools_verified=45,inner_pools_verified=120,role_banks_verified=75,calibration_overlap=0,group_overlap=0)
def main():
 global kinds,zval
 kinds=kinds_array()
 z=[diaryl(j) for j in range(len(rows))]
 ready=np.array([x is not None for x in z])
 joint=np.array([x is not None and min(x)>0 for x in z])
 one=np.array([x is not None and max(x)>0 for x in z])
 st=np.array([[data(s)[0] for s in pair] for pair in p])
 ok=(st>=0).all(1)
 conv=(st==0).all(1)
 u=np.array([unique(j) for j in range(len(rows))])

 zval=z
 checks=boundaries()
 assert digest(root/'suzuki1/input/suzuki1.csv')==audit['input_sha256']['suzuki1.csv']
 print('Verified archival fold hashes and original CSV',flush=True)
 base=u & ready & ok
 todo=sorted({s for j in np.where(base)[0] for s in p[j] if data(s)[0]==1})
 if (out/'geometry_resume.npz').exists(): read_xyz()
 else:
  from concurrent.futures import ThreadPoolExecutor
  with ThreadPoolExecutor(max_workers=3) as pool:
   for s,(rc,xyz) in zip(todo,pool.map(continue_ff,todo)):
    if rc==0:updated[s]=xyz
  save('geometry_resume.npz',**{data(s)[3]:a for s,a in updated.items()})
 print('continued',len(updated),'of',len(todo),flush=True)
 common=base & np.array([all(data(s)[0]==0 or s in updated for s in pair) for pair in p])
 features=np.zeros((len(rows),2,19),np.float32)
 for j in np.where(base)[0]:
  for new in [False,True]:features[j,int(new)]=make(j,new)
 assert np.isfinite(features).all()
 # strict fold-specific site approval always applied later. No global row filtering by validation role.
 save('features.npz',feat=features,common=common,unique=u,original=base,kinds=kinds,status=st,ids=ids)
 mask=np.zeros(len(rows),bool)
 for k,(a,c,b,g,_) in plans.items():
  if k.startswith('product_scaffold'):mask[b]=roles(k,0,a,b)[b]
 assert sum(base&mask)==3975 and sum(common&mask)==3972
 f=(base&mask)
 f2=common&mask&(st==1).any(1)
 from scipy.stats import spearmanr
 delta=np.abs(features[f2,1,-2]-features[f2,0,-2])
 checks.update(dict(n=len(rows),molecules=len(set(sum((list(r) for r in p),[]))),rdkit=rdBase.rdkitVersion,
  eligible=int(f.sum()),continued_molecules=len(updated),required=len(todo),before=int((conv&f).sum()),after=int((mask&common).sum()),affected=int(f2.sum()),delta_p50_p95=np.quantile(delta,[.5,.95]).tolist(),rank_corr=spearmanr(features[f2,0,-2],features[f2,1,-2])[0],
  heldout_roles='checked per bank. mask above is for coverage reporting only',source_sha256=audit['input_sha256']['suzuki1.csv'],features_sha256=digest(out/'features.npz'),coordinates_sha256=digest(out/'geometry_resume.npz')))
 export(HERE/'quality.json',checks)
 print(checks)
if __name__=='__main__':main()
