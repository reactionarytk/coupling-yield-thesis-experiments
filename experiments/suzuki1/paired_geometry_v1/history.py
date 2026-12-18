"""Post-hoc robustness check. Requires trusted P5 archives. No fitting or retuning."""
from evaluate import load,effects,emit,rank
from geometry import HERE,R,root,audit,plans,y,np,pickle
import csv

class RR(R):
    def find_class(self,mod,n):
        if (mod,n) in {('pandas.core.frame','DataFrame'),('pandas.core.internals.managers','BlockManager'),
                    ('pandas._libs.internals','_unpickle_block'),('builtins','slice'),('pandas.core.indexes.base','_new_Index'),
                    ('pandas.core.indexes.base','Index'),('pandas.core.indexes.range','RangeIndex')}:
            return pickle.Unpickler.find_class(self,mod,n)
        return super().find_class(mod,n)

def read_archive(key):
    with (root/'rsay/p5'/(key+'.pkl')).open('rb') as f:
        sig,bag=RR(f).load()
    assert sig==audit['protocol_sha256']
    return bag
def main():
    with (HERE.parent/'rsay_v1/p5_performance.csv').open(encoding='utf8') as f:
        ref={(r['protocol'],r['model']):r for r in csv.DictReader(f) if r['key']=='pooled' and r['cohort']=='all'}
    rows=[]
    for proto in ('product_scaffold','boryl_unseen','leaving_unseen'):
        chunks=[]
        for fold in range(1,6):
            key=proto+'_'+str(fold)
            bag=read_archive(key)
            b=plans[key][2]
            sel=bag['all','historical'].locked.to_numpy(bool)
            extra=[]
            for m in ('historical','F2','F4'):
                d=bag['all',m]
                assert np.array_equal(d.idx.values,b) and np.allclose(d.y.values,y[b])
                assert np.array_equal(sel,d.locked.to_numpy(bool))
                extra.append(d.point.to_numpy()[sel])
            for m in ('RF','XGB'):
                ix,_,P,_=load(key,0,m)
                assert np.array_equal(b,ix)
                mu=P.mean(0)
                if m=='RF': overlap=sel[rank(b,mu[0])].sum()
                extra.extend(mu[[0,4,5]][:,sel])
            chunks.append((b[sel],np.repeat(fold,sel.sum()),plans[key][3][b[sel]],np.vstack(extra),overlap))
        idx,fold,g,P=(np.concatenate(v,axis=-1) for v in list(zip(*chunks))[:4])
        assert len(set(idx))==len(idx)
        err=abs(P-y[idx])
        hits=int((y[idx]>=80).sum())
        assert hits==int(ref[proto,'historical']['hits'])
        for i,m in enumerate(('historical','F2','F4')):
            assert abs(float(ref[proto,m]['locked_MAE'])-err[i].mean())<1e-5
        for k,m in enumerate(('RF','XGB')):
            a=3+3*k
            effects(rows,proto,m,'posthoc_RSay_locked',idx,fold,g,{'E10-E11':err[a+1]-err[a+2]})
            rows[-1].update(hits=hits,overlap=sum(v[4] for v in chunks),historical=err[0].mean(),F2=err[1].mean(),F4=err[2].mean(),B0=err[a].mean(),E10=err[a+1].mean(),E11=err[a+2].mean())
    emit('history',rows)
if __name__=='__main__':main()
