"""Audit licensed sources locally. No record identifiers or structures in aggregate outputs."""
import os,sys,numpy as np,pandas as pd,hashlib,json,zipfile,csv,re
from pathlib import Path
from collections import Counter,defaultdict,deque
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'budget_yield_v1'))
import common_data as by
from common_data import gm,y,ids,plans,p,mat,digest,root,sha
H=Path(os.environ['ST_OUT']).resolve()
assert H!=D.parents[2] and D.parents[2] not in H.parents and H not in (root,gm.out,by.H)
H.mkdir(parents=True,exist_ok=True)
def write(name,data):pd.DataFrame(data).to_csv(D/(name+'.csv'),index=False)
def log(name,data):(D/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def read(name):
    with np.load(H/(name+'.npz'),allow_pickle=False) as f:return dict(f)
def save(name,**a):
    tmp=H/(name+'.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**a)
    tmp.replace(H/(name+'.npz'))
def load(name):return json.loads((D/(name+'.json')).read_text(encoding='utf-8-sig'))
def fields(r,k):return tuple(sorted(t.split('=',1)[1] for t in r['typed'] if t.startswith(k+'=') and not t.endswith('=<missing>')))
rows=gm.rows
prod=[r['product'] for r in rows]
def cond(r):return tuple(fields(r,k) for k in ('Reagent','CatalystSMILES','SolventSMILES'))+(tuple(r['temperature']),)
condkeys=[cond(r) for r in rows]
pc=[(x,c) for x,c in zip(p,condkeys)]
sc=[r['scaffold'] for r in rows]
keys={'boron':[x[0] for x in p],'leaving':[x[1] for x in p],'pair':p,'product':prod,'scaffold':sc,'recipe':condkeys,
    'pair_recipe':pc,'equation':list(zip(p,prod)),'boron_recipe':list(zip([x[0] for x in p],condkeys)),
    'leaving_recipe':list(zip([x[1] for x in p],condkeys)),'scaffold_recipe':list(zip(sc,condkeys))}
def audit():
    import openpyxl
    path=root/'suzuki1/input'
    f='suzuki1.csv';w='Suzuki_after 2020_4K.xlsx'
    sums={k:digest(path/k) for k in (f,w)}
    assert all(gm.audit['input_sha256'][k]==v for k,v in sums.items())
    raw=list(csv.DictReader((path/f).open(encoding='utf-8-sig',newline='')))
    x=openpyxl.load_workbook(path/w,read_only=True,data_only=True)
    rr=iter(x['Sheet1'].values);names=next(rr);tab=[dict(zip(names,r)) for r in rr];x.close()
    cols=['Reaction','Reactant1','Reactant2','Product1','Yield (numerical)','Reagent','Temperature']
    key=lambda r:tuple(float(r[c]) if c==cols[4] else str(r[c] or '').strip() for c in cols)
    ind=defaultdict(deque)
    for i,r in enumerate(tab):ind[key(r)].append(i)
    ambiguous=sum(len(ind[key(r)])>1 for r in raw)
    paired=[ind[key(r)].popleft() for r in raw]
    links=[str(tab[i]['Reaction: Links to Reaxys']) for i in paired]
    rid=np.array([int(tab[i]['Reaction ID']) for i in paired])
    assert len(raw)==len(set(paired))==len(set(rid))==4684
    assert np.array_equal(rid[ids-1],[r['reaction_id'] for r in rows])
    assert np.allclose(y,[float(raw[j-1][cols[4]]) for j in ids])
    valid=sum('reaxys' in l.lower() and str(v) in l for l,v in zip(links,rid))
    assert valid==4684
    u=[tab[i] for i in set(range(len(tab)))-set(paired)]
    audit=dict(source_sha256=sums,link_and_id_match=int(valid),columns=cols,export_rows=len(tab),csv_rows=len(raw),
          unused_source_rows=len(u),unused_also_same_equation=sum(r['Reaction'] in {t['Reaction'] for t in raw} for r in u),
          ambiguous_before_assignment=ambiguous,matched_prediction_ids=len(y),assay_method=False,doi_or_patent_family=False,
          design_label=False,year_field=False,notes='Links checked as strings, not dereferenced. No use of source ID, row number or label precision as a predictor.')
    log('provenance',audit)
    log('by_reference',dict(input=digest(by.D/'audit.json'),config=digest(by.D/'protocol.json'),pred=digest(by.D/'locked.json'),split=digest(by.D/'split_hashes.json')))
    inp=[raw[i-1] for i in ids]
    desc=[]
    for k in ['Reagent','CatalystSMILES','SolventSMILES','Temperature']:
        v=Counter(str(r[k] or '').strip() for r in inp)
        desc.append(dict(field=k,missing=v.pop('',0),levels=len(v),singleton=sum(i==1 for i in v.values()),largest=max(v.values())))
    for k,z in keys.items():
        v=Counter(z)
        desc.append(dict(field=k,missing=0,levels=len(v),singleton=sum(i==1 for i in v.values()),largest=max(v.values())))
    write('cardinality',desc)
    hist=[]
    for lo in range(0,100,10):
        mask=(y>=lo)&((y<lo+10) if lo!=90 else (y<=100))
        hist.append(dict(left=lo,upper=lo+10,n=int(mask.sum()),fraction=mask.mean()))
    write('histogram',hist)
    temp=np.array([r['temperature'][-1] for r in rows])
    def stats(mask):
        t=y[mask]
        return dict(n=len(t),mean=t.mean(),sd=t.std(),median=np.median(t),high=(t>=80).mean(),low=(t<=30).mean())
    groups=dict(all=np.ones(len(y),bool),fractional=(y%1!=0),integer=(y%1==0),multiple5=(y%5==0))
    groups.update({'temp_'+k:temp==k for k in sorted(set(temp))})
    for i,k in enumerate(['reagent','catalyst','solvent']):
        missing=np.array([not c[i] for c in condkeys])
        if missing.any():groups[k+'_missing']=missing
    write('distribution',[dict(group=k,**stats(v)) for k,v in groups.items()])
    pair_ct=Counter(p);recipes=defaultdict(set)
    for a,c in pc:recipes[a].add(c)
    def adj(z):return np.mean([a==b for a,b in zip(z,z[1:])])
    struct=dict(n=len(y),possible_pairs=len(set(keys['boron']))*len(set(keys['leaving'])),observed_pairs=len(pair_ct),
        pairs_with_multiple_recipes=sum(len(v)>1 for v in recipes.values()),max_repeats=max(pair_ct.values()),
        max_y=float(y.max()),min_y=float(y.min()),zeros=int(sum(y==0)),levels=len(set(y)),std=float(np.std(y)),
        rmse_needed_for_r2_06=float(y.std()*np.sqrt(.4)),rmse_needed_for_r2_09=float(y.std()*np.sqrt(.1)),
        adjacent_recipe_fraction=adj(condkeys),random_recipe_fraction=sum(v*(v-1) for v in Counter(condkeys).values())/len(y)/(len(y)-1),
        adjacent_scaffold_fraction=adj(sc),random_scaffold_fraction=sum(v*(v-1) for v in Counter(sc).values())/len(y)/(len(y)-1))
    log('sparsity',struct)
    rec=[]
    for k,(a,c,b,g,_) in plans.items():
        old=by.get('locked_'+k)
        assert np.array_equal(old['idx'],b) and digest(by.H/('locked_'+k+'.npz'))==by.cfg_lock[k]
        assert not set(g[a])&(set(g[c])|set(g[b])) and not set(g[c])&set(g[b])
        for name,z in keys.items():
            tr=set(z[j] for j in a);seen=np.array([z[j] in tr for j in b])
            for state,sel in [('seen',seen),('novel',~seen)]:
                if not sel.any():continue
                sub=b[sel]
                rec.append(dict(protocol=k[:-2],fold=k[-1],key=name,state=state,n=len(sub),mae=abs(y[sub]-old['ens'][sel]).mean(),high=(y[sub]>=80).mean()))
    write('support_by_fold',rec)
    a=pd.DataFrame(rec)
    out=[]
    for name,m in a.groupby(['protocol','key','state']):
        out.append(dict(zip(['protocol','key','state'],name),n=m.n.sum(),mae=np.average(m.mae,weights=m.n),high=np.average(m.high,weights=m.n)))
    write('support',out)
    print(audit,struct,flush=True)
if __name__=='__main__':
    by.cfg_lock=json.loads((by.D/'locked.json').read_text())['test']
    audit()
