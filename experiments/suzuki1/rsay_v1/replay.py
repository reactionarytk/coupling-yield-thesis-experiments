"""Reproduce the prior, unfiltered mapping audit separately. No historical site reused in main models."""
from rsay import *
from test_role_site_yield import GEN
from phase2_features import rooted
rows,_,ids,_,plans=get('p0/input.pkl')
tr,_,_,g,banks=plans['product_scaffold_1']
cache={r['index']:r.get('mapped_reaction') for r in map(json.loads,open(Path(os.environ['SUZUKI1_INPUT_DIR'])/'source_cache.jsonl'))}
for i in tr:
    if cache[ids[i]] and rows[i]['prepared']['status']!='prepared':rows[i]['prepared']=prepare(cache[ids[i]])
def replay(bank):
    a,b=bank
    pkg=fit([rows[i]['prepared'] for i in a],family='Suzuki')
    def pairs(idx):
        out=[]
        for i in idx:
            r=rows[i]; ass=role_output(r,pkg)
            if r['unambiguous_boron'] and None not in ass['correct']:
                out.append(tuple(GEN.GetFingerprint(Chem.MolFromSmiles(s),fromAtoms=[ass['correct'][ass['pair'].index(s)]]) for s in r['role_pair']))
        return out
    train,valid=pairs(a),pairs(b)
    u,v=[np.array([DataStructs.BulkTanimotoSimilarity(x[s],[y[s] for y in train]) for x in valid]) for s in range(2)]
    return [len(valid),(((u+v)==(u+v).max(1)[:,None]).sum(1)>1).sum(),((u.max(1)+v.max(1))==2).sum(),((u+v).max(1)==2).sum()]
if __name__=='__main__':
    x=np.sum(parallel(replay,banks),axis=0)
    print(x)
    assert list(x)==[2866,2373,2338,1559]
    public('replay.json',dict(legacy=x.tolist(),strict=[2862,2369,2335,1557],order=['valid','top_tied','both_separate','both_joint']))
