"""Metamorphic tests beyond prediction-layer symmetrization. Reorder fitted data too."""
from align import *
@lru_cache(None)
def has_b(s):
    return any(a.GetAtomicNum()==5 for a in Chem.MolFromSmiles(s).GetAtoms())
def rule(p):
    a,b=p
    if has_b(a)==has_b(b):return tuple(sorted(p))
    return (a,b) if has_b(a) else (b,a)
def tests():
    info=Counter();starts=Counter();minimum=1.;lengths=[]
    for i in np.flatnonzero(td.co.keep):
        r=gm.rows[i];pair=tuple(r['input_pair'])
        assert rule(pair)==rule(pair[::-1])==ordered(r)
        assert orient(r,pair[::-1])==-F[i,7]
        swapped=dict(r,role_pair=ordered(r)[::-1])
        side,v,u,nf,nr=replay(swapped)
        assert (-side,u,v,nf,nr)==tuple(F[i,:5])
        info['graph_and_fixed_swaps']+=1
        if F[i,5]:
            s=r['prepared']
            gm.rows[i]['prepared']=dict(s,endpoints=s['endpoints'][::-1])
            info['flipped_prepared']+=1
    for k in keys:
        u,c,b,g,_=checks(k)
        pack=fit(u[::-1])
        original=read(O/('model_'+k+'.json'))
        assert pack['model']['prototype_probabilities']==original['model']['prototype_probabilities']
        assert pack['parent_smarts']==original['parent_smarts']
        info['training_reversals']+=1
        labels=np.load(O/('role_'+k+'.npz'))['flags']
        for i in b:
            assert predict_one(int(i),pack,False)==list(labels[i])
            info['held_out_routes']+=1
        for a in original['model']['starts']:
            starts[a['stop_reason']]+=1
            lengths.append(len(a['objective_trace']))
            minimum=min(minimum,a['similarity_to_selected_up_to_swap'])
    data=dict(counts=dict(info),stop=dict(starts),iterations=[min(lengths),np.median(lengths),max(lengths)],minimum=minimum,
        scope='Fixed archived atom maps and specified target. Endpoint order, training row order, graph replay and query order. No remapping.')
    save(D/'bench.json',data);print(data)
if __name__=='__main__':tests()
