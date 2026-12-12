"""Build private molecule tensors and verify template proposals by exact product reconstruction."""
from geometry import *
from structures import bits
from phase2_inputs import FIELDS
import itertools
from rdkit import rdBase
def save(name,z):
    f=ROOT/name
    tmp=f.with_suffix('.pending')
    tmp.write_bytes(pickle.dumps(z,protocol=5));tmp.replace(f)
def read(name):
    return pickle.loads((ROOT/name).read_bytes())
def graph(s,d):
    m=molecule(s); n=m.GetNumAtoms()
    assert symbols(m)==symbols(Chem.MolFromSmiles(s))
    e=np.array([(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds()],int).reshape(-1,2)
    xy=None
    if 'xyz' in d:
        assert symbols(Chem.AddHs(m))==d['symbols']
        xy=np.asarray(d['xyz'],dtype='f')[:n]
        assert np.isfinite(xy).all() and xy.shape==(n,3)
        dist=np.linalg.norm(xy[:,None]-xy,axis=-1)
        if len(e) and (dist[tuple(e.T)].min()<.65 or dist[tuple(e.T)].max()>2.9):xy=None
    q=d.get('q')
    if q is not None:
        assert len(q)==len(d['symbols']) and np.isfinite(q).all()
        assert all(0<=u<len(q) and 0<=v<len(q) for u,v,_ in d['bond_orders'])
    wb={tuple(sorted((i,j))):v for i,j,v in d.get('bond_orders',[])}
    x=[]
    for i,a in enumerate(m.GetAtoms()):
        z=a.GetAtomicNum()
        elems=(6,7,8,9,15,16,17,35,53,5,14)
        x.append([*[z==v for v in elems],z not in elems,a.GetDegree()/4,a.GetFormalCharge(),
                  *[int(a.GetHybridization())==j for j in (2,3,4,5,6)],a.GetIsAromatic(),
                  *[a.HasProp('_CIPCode') and a.GetProp('_CIPCode')==j for j in ('R','S')],
                  a.GetTotalNumHs()/3,a.IsInRing(),0 if q is None else q[i],q is not None])
    edge=[]
    for i,j in e:
        b=m.GetBondBetweenAtoms(int(i),int(j))
        w=wb.get(tuple(sorted((i,j))))
        edge.append([*[b.GetBondTypeAsDouble()==v for v in (1,1.5,2,3)],b.IsInRing(),b.GetIsConjugated(),
                     int(b.GetStereo())/6,0 if xy is None else dist[i,j]/2,xy is not None,w or 0,w is not None])
    return np.array(x,'f'),e,np.array(edge,'f').reshape(-1,11),xy,Chem.GetDistanceMatrix(m).astype('i2').clip(0,100)
def cuts(s,c,side):
    mol=molecule(s)
    for h in mol.GetAtomWithIdx(c).GetNeighbors():
        j=h.GetIdx()
        if side==0 and h.GetAtomicNum()!=5:continue
        if mol.GetBondBetweenAtoms(c,j).IsInRing():continue
        t=Chem.RWMol(mol);t.RemoveBond(c,j)
        keep=next(f for f in Chem.GetMolFrags(t) if c in f)
        yield j,keep
def mapping(pair,product,cs):
    if min(cs)<0:return
    p=molecule(product)
    n=molecule(pair[0]).GetNumAtoms()
    masks=[]
    for (i,a),(j,b) in itertools.product(*(cuts(s,c,u) for u,(s,c) in enumerate(zip(pair,cs)))):
        if len(a)+len(b)!=p.GetNumAtoms():continue
        z=Chem.RWMol(Chem.CombineMols(*map(molecule,pair)))
        z.AddBond(cs[0],n+cs[1],Chem.BondType.SINGLE)
        keep=sorted(list(a)+[n+k for k in b])
        for u in reversed(range(z.GetNumAtoms())):
            if u not in keep:z.RemoveAtom(u)
        try:
            with rdBase.BlockLogs():Chem.SanitizeMol(z)
        except ValueError:continue
        if z.GetNumBonds()!=p.GetNumBonds():continue
        if Chem.MolToSmiles(z)!=Chem.MolToSmiles(p):continue
        matches=p.GetSubstructMatches(z,uniquify=False,useChirality=True,maxMatches=129)
        if len(matches)==0 or len(matches)>128:continue
        mapped=np.array(matches)
        u=np.where((mapped==mapped[0]).all(0))[0]
        ref=dict(zip(np.array(keep)[u],mapped[0,u]))
        if cs[0] not in ref or n+cs[1] not in ref:continue
        pc=[int(ref[cs[0]]),int(ref[n+cs[1]])]
        assert p.GetBondBetweenAtoms(*pc) is not None
        masks.append((cs,pc,[i,j],dict((int(k),int(v)) for k,v in ref.items())))
    if len(masks)==1:return masks[0]
def main():
    start=time.time()
    chem=Chemistry(HERE.parents[2],Path(os.environ['SUZUKI1_INPUT_DIR']).parent)
    ref=json.loads((HERE/'data_audit.json').read_text())
    assert all(ref[k]==v for k,v in chem.audit.items())
    rows,_,ids,y,plans=get('p0/input.pkl')
    assert np.array_equal(ids,chem.ids) and np.array_equal(y,chem.y)
    assert all((r['role_pair'],r['product'],r['typed'],r['temperature'])==(s['role_pair'],s['product'],s['typed'],s['temperature']) for r,s in zip(rows,chem.rows))
    centers=get('p0/views.pkl')[0]
    mols={};stats=Counter(); sec=0
    for s in sorted(set(chem.cache)|{r['product'] for r in rows}):
        d=chem.cache.get(s)
        if d is None:
            d=pickle.loads(path(s).read_bytes())
            stats['product_'+d['status']]+=1
            sec+=d['sec']
        mols[s]=graph(s,d)
    out=[];mapped=total=0
    for i,r in enumerate(rows):
        pair=r['role_pair'];p=r['product'];tri=(*pair,p)
        m=mapping(pair,p,centers[i,:,0].tolist()) if r['unambiguous_boron'] else None
        out.append((tri,m,centers[i].tolist()))
        mapped+=len(m[3]) if m else 0;total+=len(mols[p][0])
        stats['verified_edit']+=int(bool(m))
        stats['both_xyz']+=all(mols[s][3] is not None for s in pair)
        stats['product_xyz']+=int(mols[p][3] is not None)
    save('data.pkl',(mols,out))
    print(stats,flush=True)
    roles={};keyset=set()
    for k,(a,c,b,g,bank) in plans.items():
        meta=next(t for t in MAN if t['protocol']==k[:-2] and t['fold']==int(k[-1]))
        for tag,u in zip(['development','calibration','test'],[a,c,b]):
            assert sha(ids[u].tolist())==meta[tag+'_sha256']
        assert not set(g[a])&set(g[c]) and not set(g[b])&set(g[np.r_[a,c]])
        for i,(u,v) in enumerate([(a,b)]+bank):
            h,j,f,_=get(f'p0/roles/{k}-{i}.pkl')
            assert (h,j)==(sha(ids[u].tolist()),sha(ids[v].tolist()))
            assert not set(g[u])&set(g[v])
            if i:
                bm=meta['inner'][i-1]
                assert h==bm['fit_sha256'] and j==bm['validate_sha256']
            ix=np.r_[u,v]; f=f[ix]
            roles[k+'-'+str(i)]=dict(n=len(ix),learned=int(sum(f[:,0])),swap=int(sum(f[:,1])),sites=int(sum(f[:,2])),
             verified=int(sum(ok and out[t][1] is not None for t,ok in zip(ix,f[:,2]))))
    for r in rows:keyset.add((r['role_pair'],r['product'],tuple(sorted(r['typed'])),r['temperature']))
    z=dict(source=ref,source_index=sha((HERE.parent/'scay_v1/recovery_manifest.json').read_bytes()),family='Suzuki1',
      exactly80=int(sum(y==80)),min=float(min(y)),max=float(max(y)),ambiguous=sum(not r['unambiguous_boron'] for r in rows),
      exact_input_repeats=len(rows)-len(keyset),missing={v:sum(v+'=<missing>' in r['typed'] for r in rows) for v in FIELDS},
      geometry=dict(stats),mapped_product_atoms=mapped,total_product_atoms=total,roles=roles,
      build_seconds=time.time()-start,product_geometry_cpu_task_seconds=sec,quantum_recomputed=0)
    Path('data_audit.json').write_text(json.dumps(z,indent=2,default=lambda a:a.item()))
    Path('leakage_checks.json').write_text(json.dumps(dict(outer_split_hashes=45,inner_hashes=120,disjoint=True,
       fold_role_boundaries=75,target='supplied target proxy; round-trip and reconstructed single edit; no outcome in features',
       raw_map_ids=False,calibration='never fitted',condition_vocabulary='fit partition only',split_manifest_sha256=sha(MAN)),indent=2))
if __name__=='__main__':main()
