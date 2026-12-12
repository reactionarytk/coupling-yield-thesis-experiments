import unittest
from paired import *
from gate import median_blend,coefficients

class Locks(unittest.TestCase):
    def test_rerank_with_replicates(self):
        rng=np.random.default_rng(13)
        t=pd.DataFrame(dict(score=np.repeat([1.,2.,3.],12),id=np.arange(36),y=np.tile([79.,80.,90.],12)))
        w=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=50)
        K=np.maximum(1,np.rint(w.sum(1)*.1)).astype('i')
        check=[]
        for counts in w:
            r=t.iloc[np.repeat(np.arange(len(t)),counts)]
            check.append(int((r.y.values[top(r.score,r.id)]>=80).sum()))
        assert np.array_equal(hit_counts(t,w,K),check)

    def test_fallback(self):
        t=pd.DataFrame(dict(pg=[.4,.6],pl=[.4,.6],A=[0.,0.],B=[0.,0.],y=[70.,90.],
                            G=[60.,85.],L=[60.,85.]))
        assert coefficients(t,[],1)==median_blend(t)==0
