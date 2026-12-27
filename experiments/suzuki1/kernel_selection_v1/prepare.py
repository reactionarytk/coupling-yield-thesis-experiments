"""Rebuild row-local views from approved caches. No quantum execution or fitted prototypes."""
import sys,os,hashlib,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
O=Path(os.environ['KS_RUN']).resolve()
assert D.parents[2] not in O.parents
sys.path[:0]=[str(D.parent/n) for n in ('role_site_feature_selection','code','paired_geometry_v1')]
from chemistry import Chemistry,NAMES,sha
import geometry as gm
def create():
    root=gm.root/'suzuki1'
    assert not (O/'views.npz').exists()
    x=Chemistry(D.parents[2],root)
    from quantum_features import sites
    import fusion_tabular
    from cohort import canonical_centers
    from phase2_features import rooted
    fusion_tabular.read_cache=x.cache.__getitem__
    old=json.loads((D.parent/'role_site_feature_selection_v11/audit.json').read_text('utf8'))['data']
    same={k:x.audit[k]==old[k] for k in ['input_sha256','cache_sha256','record_id_sha256','scaffold_split_sha256']}
    assert same['input_sha256'] and same['record_id_sha256'],same
    assert np.array_equal(x.ids,gm.ids) and np.allclose(x.y,gm.y)
    n=len(x.rows)
    print('verified',n,same,flush=True)
    z=np.full((3,n,46),np.nan,np.float32)
    atom=np.full((3,n,2,2),-1,np.int16)
    fp=np.zeros((3,n,2,1024),np.uint8)
    mismatches=0
    for i,row in enumerate(gm.rows):
        assert row['role_pair']==x.rows[i]['role_pair']
        if x.rows[i]['prepared'].get('endpoints')!=row['prepared'].get('endpoints'):mismatches+=1
        if not row['unambiguous_boron']:continue
        for side,s in enumerate(row['role_pair']):
            c=int(gm.ce[i,side,0])
            c=None if c<0 else c
            ep=next((a for a in row['prepared'].get('endpoints',()) if a['canonical_smiles']==s),None)
            if ep:
                assert c==canonical_centers(ep['source_smiles'],s,ep['source_center_index_0b'])[0]
            else:assert c is None
            ass=dict(pair=(s,),correct=(c,),wrong=(None,))
            _,_,h,_=sites(row,ass,s)
            for j,(a,b) in enumerate([(c,h),*x.wrongs(s,c,h)]):
                atom[j,i,side]=[t if t is not None else -1 for t in [a,b]]
                z[j,i,side*23:(side+1)*23]=x.numeric(s,a,b)
                if a is not None:fp[j,i,side]=rooted(s,a)
        if i%1000==0:print('prepared',i,flush=True)
    for s in range(2):
        ar=atom[:,:,s,0]
        assert np.all((ar[1:]<0)|(ar[1:]!=ar[0]))
        for j in [1,2]:assert np.allclose(z[j,:,s*23+18:s*23+23],z[0,:,s*23+18:s*23+23],equal_nan=True)
    with (O/'views.part').open('wb') as f:np.savez_compressed(f,ids=x.ids,z=z,atom=atom,fp=np.packbits(fp,axis=-1))
    (O/'views.part').replace(O/'views.npz')
    out={k:x.audit[k] for k in ('unique_substrates','xtb_success','bilateral_xtb','original_rows','prediction_rows','cache_sha256','record_id_sha256')}
    out.update(checks=same,columns=len(NAMES),source=digest(Path(__file__)),views=digest(O/'views.npz'),fixed_slots=True,source_endpoint_metadata_differences=mismatches,sites='archived endpoints plus canonical index, no fitting')
    (D/'audit.json').write_text(json.dumps(out,indent=2),'utf8')
    print(out,flush=True)
digest=gm.digest
if __name__=='__main__':create()
