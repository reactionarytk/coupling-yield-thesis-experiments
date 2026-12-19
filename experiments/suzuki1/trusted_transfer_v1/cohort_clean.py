"""Reproducible, non-destructive cohort intersection. Private inputs never enter Git."""
import os,sys,hashlib,json,csv,re,math,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'source_transfer_v1'))
import train as st
from train import tasks,ids,y,gm,digest
H=Path(os.environ['TR_ROOT']).resolve()
assert D.parents[2] not in H.parents and H!=D.parents[2] and H not in [st.H,gm.out,gm.root]
H.mkdir(parents=True,exist_ok=True)
cfg=json.loads((D/'protocol.json').read_text('utf8'))
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))
def write(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(f,data):f.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
source=gm.root/'suzuki1/input/suzuki1.csv'
assert digest(source)==gm.audit['input_sha256'][source.name]
audit=Path(os.environ['AUDIT_FILE'])
assert digest(audit)==cfg['cohort']['audit_sha256']
rows=read(audit)
assert len(rows)==4684 and all(int(r['record'])==i for i,r in enumerate(rows,1))
assert {int(r['record']) for r in rows if r['in_model']=='1'}==set(ids)
ex=cfg['cohort']['exclude']
keep=np.array([rows[i-1]['finding'] not in ex for i in ids])
single=keep & np.array([rows[i-1]['finding']!='double' for i in ids])
assert keep.sum()==4613 and single.sum()==4583
def clean(ix):return ix[keep[ix]]
def fold(k):
    a,c,b,g,banks=tasks[k]
    return clean(a),clean(c),clean(b),g,[(clean(u),clean(v)) for u,v in banks]
def define():
    raw=read(source);out=[]
    for i,(r,z) in enumerate(zip(raw,rows),1):
        tag='unavailable' if z['in_model']=='0' else ('review' if z['finding'] in ex else ('multiple' if z['finding']=='double' else 'single'))
        out.append(dict(original_index=i,cohort=tag,reason=z['finding'],stereo_review=int(z['finding']=='stereo_check'),role_review=int(z['role']!='-'),product_review=z['organic_products_2plus'],**r))
    assert len(out)==4684 and all(abs(float(out[i-1]['Yield (numerical)'])-v)<1e-7 for i,v in zip(ids,y))
    for name,ok in [('Suzuki1_clean',('single','multiple')),('Suzuki1_single',('single',)),('Suzuki1_quarantine',('review','unavailable'))]:
        write(H/(name+'.csv'),[r for r in out if r['cohort'] in ok])
    old=st.load('splits');manifest={};check=[]
    for k,(a,c,b,g,v) in tasks.items():
        def hashes(a,c,b,g,v):
            h=lambda z:gm.sha(ids[z])
            return dict(dev=h(a),cal=h(c),test=h(b),inner=[[h(r),h(w)] for r,w in v])
        assert hashes(a,c,b,g,v)==old[k]
        aa,cc,bb,_,vv=fold(k)
        for r,w in [(aa,cc),(aa,bb),(cc,bb),*vv]:assert not set(g[r])&set(g[w])
        assert sorted(np.concatenate([w for r,w in vv]))==sorted(aa)
        for r,w in vv:assert sorted(np.r_[r,w])==sorted(aa)
        manifest[k]=hashes(aa,cc,bb,g,vv)
        check.append(dict(key=k,dev=len(aa),cal=len(cc),test=len(bb),groups=len(set(g[bb])),novel=int((~np.isin(st.recipe[bb],st.recipe[aa])).sum())))
    for p in set(k[:-2] for k in tasks):
        q=np.concatenate([fold(p+'_'+str(j))[2] for j in range(1,6)])
        assert len(set(q))==len(q)==(4609 if p in ('boryl_unseen','leaving_unseen') else 4613)
    save(D/'splits.json',manifest);write(D/'pools.csv',check)
    a=dict(original=len(raw),eligible=len(ids),quarantine=14,unavailable=len(raw)-len(ids),clean=int(keep.sum()),single=int(single.sum()),high=int((y[keep]>=80).sum()),avg=float(y[keep].mean()),stereo_review=sum(r['stereo_review'] for r in out if r['cohort']=='single'),double=int(keep.sum()-single.sum()),source=digest(source),rdkit=gm.audit.get('rdkit'),old_split_verified=30,inner_verified=120,group_overlap=0,clean_files={f.name:digest(f) for f in H.glob('Suzuki1_*.csv')})
    save(D/'cohort.json',a);print(a)
if __name__=='__main__':define()
