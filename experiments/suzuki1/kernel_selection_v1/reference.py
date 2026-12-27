"""Fresh RSIFS 1.1 B0 Ridge and RF development baselines. Original numerical screening logic."""
from inputs import *
from types import SimpleNamespace
import time
sys.path.insert(0,str(D.parent/'role_site_feature_selection_v11'))
import core as r
from phase2_inputs import condition_matrices
refsig=sha(base,digest(Path(__file__)),digest(Path(r.__file__)))
def one(k):
    path=O/('ref_'+k+'.json')
    if path.exists():
        assert read(path)['signature']==refsig
        return
    tic=time.time()
    a,c,b,g,cv=checks(k)
    frames=[]
    for u,v in cv:
        cond=condition_matrices(gm.rows,u,v,True)
        frames.append(tuple(SimpleNamespace(base=r.stack(gm.whole[i],m),qm=[Z[0,i]],y=td.y[i],pos=i) for i,m in zip([u,v],cond)))
    design=r.Inputs.__new__(r.Inputs)
    design.compact=gm.whole
    for ft,fv in frames:
        for f in (ft,fv):
            f.sites=[f.base[:,:0]];f.site_masks=np.zeros((len(f.pos),2))
    ev=r.Evaluator(design,frames)
    rank=r.rank_rf(ev,('B0',),repeats=5)
    shortlist,mdi,pfi=r.reduce_rank(rank)
    diag=r.increment(ev,'B0','ridge',(),r.NAMES_Q)
    def select(names):
        ok=[n for n in names if diag[n]['reason']=='pred_eligible']
        menu=sorted(ok,key=lambda n:(diag[n]['increment'][0],n),reverse=True)[:8]
        chosen,trace=r.greedy(ev,'B0','ridge',(),menu)
        return dict(labels=chosen,cols=list(r.cfg_columns(chosen)),trace=trace)
    out=dict(signature=refsig,split=td.spl[k],pfi=rank,shortlist=shortlist,rf_order=[NAMES.index(n) for n in r.top_k(mdi,46)],ridge=diag,
             E3=select(r.NAMES_Q),E3s=select(NAMES))
    save(path,out)
    for fn in [ev.background,ev.predict]:fn.cache_clear()
    print(k,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    for key in keys[int(sys.argv[1])::int(sys.argv[2])]:one(key)
