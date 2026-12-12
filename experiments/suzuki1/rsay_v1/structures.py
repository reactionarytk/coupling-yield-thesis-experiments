"""Yield-blind structural audit, fold-specific acceptance and memoized pairwise comparisons."""
from rsay import *
from cohort import canonical_centers
import role_alignment as ra
from phase2_inputs import FIELDS
from sklearn.feature_extraction import DictVectorizer
match=ra.match_without_explicit_hydrogens
@lru_cache(None)
def memo(rx,smarts):
    return match(rx,ra.core_template("inferred_parent","batch",[smarts]))
def roles(task):
    key,i,tr,va=task
    name=f'p0/roles/{key}-{i}.pkl'
    if (P/name).exists():return
    ra.match_without_explicit_hydrogens=lambda rx,t:memo(rx,t.reaction_smarts[0])
    pkg=fit([rows[j]['prepared'] for j in tr],family='Suzuki')
    flags=np.zeros((len(rows),3),bool)
    for j in np.r_[tr,va]:
        r=rows[j]
        ass=role_output(r,pkg)
        valid=r['unambiguous_boron'] and None not in ass['correct']
        flags[j]=[ass['role_status']=='learned',tuple(ass['pair'])!=r['role_pair'],valid]
        if valid:
            assert [ass['correct'][ass['pair'].index(s)] for s in r['role_pair']]==centers[j,:,0].tolist()
    assert not set(plans[key][3][tr])&set(plans[key][3][va])
    put(name,(sha(ids[tr].tolist()),sha(ids[va].tolist()),flags,pkg))
    print(key,i,'ok',flush=True)

@lru_cache(None)
def points(s,c):
    if c is None:return [-1]*3
    mol=Chem.MolFromSmiles(s)
    center=mol.GetAtomWithIdx(c)
    ranks=list(Chem.CanonicalRankAtoms(mol,breakTies=False))
    dist=Chem.GetDistanceMatrix(mol)[c]
    def attr(a):return a.GetAtomicNum(),a.GetIsAromatic(),a.IsInRing()
    opts=[(abs(a.GetDegree()-center.GetDegree()),dist[a.GetIdx()],a.GetIdx()) for a in mol.GetAtoms()
          if attr(a)==attr(center) and dist[a.GetIdx()]>=2 and ranks[a.GetIdx()]!=ranks[c]]
    if not opts:return [c,-1,-1]
    near=min(opts)[2]
    rem=[(u,-v,j) for u,v,j in opts if ranks[j]!=ranks[near]]
    return [c,near,min(rem)[2] if rem else -1]
GEN=[FG.GetMorganGenerator(radius=r,fpSize=1024,includeChirality=True) for r in (2,3,2)]
@lru_cache(None)
def bits(s,c,l):
    if c<0:return (),()
    m=Chem.MolFromSmiles(s)
    centers=[c]+([a.GetIdx() for a in m.GetAtomWithIdx(c).GetNeighbors()] if l==2 else [])
    key=tuple(sorted(GEN[l].GetSparseCountFingerprint(m,fromAtoms=centers).GetNonzeroElements()))
    return tuple(sorted(set(v%1024 for v in key))),key
def build():
    n=len(rows)
    centers=np.full((n,2,3),-1,dtype='i2')
    for j,r in enumerate(rows):
        ed={e['canonical_smiles']:e for e in r['prepared'].get('endpoints',())}
        for s,mol in enumerate(r['role_pair']):
            e=ed.get(mol)
            if e:
                c=canonical_centers(e['source_smiles'],mol,e['source_center_index_0b'])[0]
                centers[j,s]=points(mol,c)
    mats={}; hashes={}
    for l in range(3):
        for s in range(2):
            for u in range(3):
                vals=[bits(r['role_pair'][s],int(c),l) for r,c in zip(rows,centers[:,s,u])]
                idx=np.cumsum([0]+[len(t[0]) for t in vals])
                key=f'L{l}{s}{u}'
                mats[key]=sp.csr_matrix((np.ones(idx[-1],dtype='f'),np.array([x for t in vals for x in t[0]],int),idx),shape=(n,1024))
                hashes[key]=np.array([[sha(a),sha(b)] for a,b in vals],dtype='S64')
    put('p0/views.pkl',(centers,mats,hashes))
    return centers,mats,hashes

def jac(x,y=None):
    y=x if y is None else y
    num=(x@y.T).toarray()
    den=x.sum(1).A+y.sum(1).A.T-num
    np.maximum(den,1,out=den)
    return num/den
def sims(whole,mats,rows):
    # Deterministic chemistry only. Nothing fitted on validation records.
    folder=P/'scratch'
    folder.mkdir(exist_ok=True)
    def make(key,fn):
        path=folder/(key+'.npy')
        if not path.exists():
            tmp=folder/(key+'_tmp.npy')
            np.save(tmp,fn().astype('f'))
            tmp.replace(path)
    x,y,z=[whole[:,j:j+1024] for j in range(0,3072,1024)]
    for key,mat in [('A',x),('B',y),('P',z),*mats.items()]:make(key,lambda:jac(mat))
    make('AB',lambda:jac(x,y))
    def cond():
        t=np.array([r['temperature'][0] for r in rows],dtype='f')
        ok=np.array([r['temperature'][-1] not in ['missing','unparsed'] for r in rows])
        sim=np.exp(-abs(t[:,None]-t)*5)*ok[:,None]*ok
        for f in FIELDS:
            desc=[{k:1 for k in r['typed'] if k.startswith(f+'=') and not k.endswith('=<missing>')} for r in rows]
            sim+=jac(DictVectorizer(dtype=np.float32).fit_transform(desc))
        return sim/4
    make('C',cond)
def init():
    global rows,whole,ids,plans,centers
    rows,whole,ids,_,plans=get('p0/input.pkl')
    if not (P/'p0/views.pkl').exists(): build()
    centers,mats,_=get('p0/views.pkl')
    sims(whole,mats,rows)
    return plans
if __name__=='__main__':
    init()
    parallel(roles,list(tasks(plans,True)))
