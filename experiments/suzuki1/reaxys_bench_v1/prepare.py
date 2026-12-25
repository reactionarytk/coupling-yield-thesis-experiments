"""Private adapter from the audited TD2 cohort to frozen, disjoint partitions."""
import os,sys,json,hashlib,ast,re
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,KFold
from rdkit import Chem
from rdkit.Chem import AllChem
import openpyxl
from collections import Counter
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'transfer_decision_v2'))
import fit_td as td
from fit_td import checks,load,digest,read,co,st,gm,y,ids
H=Path(os.environ['BENCH']).resolve()
assert D.parents[2] not in H.parents and H!=co.H
R=H.parent/'refs'
def dump(n,o): (D/n).write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def src(f,sha):
    b=(R/f).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==sha,f
    return b
def funcs(code,names):
    a=ast.parse(code);a.body=[f for f in a.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(a.body)==len(names)
    g={'re':re}
    exec(compile(a,'pinned_suzuki_functions','exec'),g)
    return g
def main():
    lock=read(td.D/'lock.json')
    assert td.sign==lock['signature'] and lock['pools']==digest(td.src/'splits.json')
    inp=gm.root/'suzuki1/input'
    x=inp/'Suzuki_after 2020_4K.xlsx'
    assert digest(x)==gm.audit['input_sha256'][x.name]
    w=openpyxl.load_workbook(x,read_only=True,data_only=True)
    it=iter(w['Sheet1'].values);names=next(it)
    entries={int(t[0]):dict(zip(names,t)) for t in it};w.close()
    rows=[entries[int(r['reaction_id'])] for r in st.rows]
    assert np.allclose([float(t['Yield (numerical)']) for t in rows],y)
    assert sum(co.keep)==4613 and sum(y[co.keep]>=80)==1284
    zz=funcs(src('parseReaxsysFile_v2.py','6f74471536cdbf450ee5edee4136a3fbc4f5bce5'),['findTemp','findBase','findSolvent'])
    z=funcs(src('makeDataForKeras_v2.py','8ba398f4a9a29b979517bc7237ffa91ec86ddeda'),['getBaseClass','getSolventClassAP','getSolventClass','makeOutput','getLigandData'])
    X=[];sol=[];base=[];lig=[];cnt=Counter();info=[]
    def fp(s):
        mol=Chem.MolFromSmiles(s)
        assert mol is not None
        return np.asarray(AllChem.GetMorganFingerprintAsBitVect(mol,3,nBits=512),dtype=np.int8)
    with (H/'trace.txt').open('w',encoding='utf8') as log,redirect_stdout(log):
        for i,t in enumerate(rows):
            d={k:[str(v or '')] for k,v in t.items()}
            d['Temperature (Reaction Details) [C]']=d['Temperature']
            d['Solvent (Reaction Details)']=d['Solvent']
            tem=zz['findTemp'](d,0);ba=zz['findBase'](d,0) or [];so=zz['findSolvent'](d,0)
            sl=frozenset(map(z['getSolventClassAP'],so))
            bs=frozenset(map(z['getBaseClass'],ba))
            bc,fi=z['makeOutput'](bs,sl,True);_,cr=z['makeOutput'](bs,z['getSolventClass'](sl))
            ct=(' '.join(d['Reagent']+d['Catalyst'])).lower()
            key=''
            if 'triphenylphosph' in ct or 'pph3' in ct:key='PPh3'
            elif 'dppf' in ct or ('ferrocene' in ct and 'diphenylphosph' in ct):key='dppf'
            elif 'tricyclohexylphosph' in ct:key='P(cychex)3'
            elif 'xantphos' in ct:key='Xantphos'
            elif 'dppb' in ct:key='dppb'
            elif 'dppe' in ct:key='dppe'
            l=z['getLigandData'](key,'scalled') or [0]*5
            b,h=st.p[i];p=st.prod[i]
            assert '>' not in b+h+p
            info.append([h,b,p,'; '.join(so),t['Reagent'],key,ct])
            X.append(np.r_[bc,fi,cr,max(tem or [0]),fp(h),fp(b),l])
            if co.keep[i]:
                cnt.update(dict(missing_temp_as_zero=int(not tem),no_base_rule=int(not ba),no_solvent=int(not so),base_other=int(bc==7),fine_other=int(fi==13),coarse_other=int(cr==6),known_ligand=int(l[0]),ambiguous=int(not st.rows[i]['unambiguous_boron'])))
    X=np.asarray(X,dtype='f')
    assert X.shape==(4627,1033)
    np.save(H/'features.npy',X)
    pd.DataFrame(info,columns=['h','b','p','solvent','reagent','lig','conditions']).to_csv(H/'private.csv',index=False)
    np.savez(H/'data.npz',ids=ids,y=y,keep=co.keep)
    manifest={};dig=lambda a:gm.sha(ids[np.asarray(a)])
    def part(k,a,b,g):
        assert not set(a)&set(b) and not set(g[a])&set(g[b])
        np.savez(H/('part_'+k+'.npz'),a=a,b=b,g=g[b])
        manifest[k]=dict(n_train=len(a),n_test=len(b),fit=dig(a),test=dig(b),group_overlap=0)
    for k in st.tasks:
        a,c,b,g,cv=checks(k);part(k,a,b,g)
        for nm in ('test_','dev_'):
            t=load(nm+k,True)
        f=td.O/('dec_'+k+'.npz')
        assert digest(f)==lock['fitfiles'][f.name]
        dec=load('dec_'+k)
        assert np.array_equal(dec['idx'],np.r_[c,b])
        assert not (set(c)&(set(b)|set(a)))
        manifest[k]['calibration_excluded']=dig(c)
    ix=np.flatnonzero(co.keep)
    ix=ix[np.argsort(ids[ix])]
    for j in range(5):
        u,v=train_test_split(ix,test_size=.2,random_state=2022+j)
        w,b=train_test_split(v,test_size=.5,random_state=2202+j)
        part('R90_'+str(j+1),np.r_[u,w],b,ids)
    for j,(a,b) in enumerate(KFold(5).split(ix)):
        part('B80_'+str(j+1),ix[a],ix[b],ids)
    dump('splits.json',manifest)
    dump('audit.json',dict(raw=4684,eligible=len(ids),clean=int(sum(co.keep)),positive=int(sum(y[co.keep]>=80)),raw_sha256=digest(co.source),sheet_sha256=digest(x),parent_splits=lock['pools'],parent_models=td.sign,**cnt))
    print('OK',len(manifest),cnt)
if __name__=='__main__':main()
