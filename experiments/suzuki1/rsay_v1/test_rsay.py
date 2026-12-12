import unittest
from forest import *
class Invariants(unittest.TestCase):
    def test_empirical(self):
        g,f=distribution(sp.csr_matrix([[.2,.3,.5],[0,1,0]]),np.array([79,80,93]))
        assert np.all(np.diff(f,axis=1)>=0) and np.allclose(f[:,-1],1)
        assert np.allclose(p80(g,f),[.8,1]) and (quant(g,f,.5)==80).all()
    def test_leaf(self):
        x=np.arange(30)[:,None]
        y=np.tile([37.,80.,91.],10)
        m=RandomForestRegressor(n_estimators=11,min_samples_leaf=3,random_state=524).fit(x,y)
        w=forest_weights(m,x,x)
        assert w.min()>=0 and np.allclose(w.sum(1),1) and np.allclose(w@y,m.predict(x))
        g,f=distribution(w,y)
        assert (np.diff(f,axis=1)>=-1e-12).all() and np.allclose(p80(g,f),w@(y>=80))
