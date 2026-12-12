import unittest
from complement import *

class Scores(unittest.TestCase):
    def test_continuous(self):
        rng=np.random.default_rng(524)
        x=np.array([1., 43.4, 78, 80, 99])
        y=np.array([0., 43.4, 80., 100.])
        g,l=rng.dirichlet(np.ones(5),8).reshape(2,4,5)
        G,L=g.cumsum(1),l.cumsum(1)
        exact=((g*abs(x-y[:,None])).sum(1)-.5*((g@abs(x[:,None]-x))*g).sum(1))/100
        assert np.allclose(score(x,G,y),exact)
        B=(L-G)**2@np.diff(np.r_[x,100])/100
        A=(exact-score(x,L,y)+B)/2
        for a in [0,.27,1]:
            assert np.allclose(score(x,G+a*(L-G),y),exact+B*a*a-2*A*a)

    def test_entity(self):
        w=sp.csr_matrix([[.25,.25,.5]])
        assert np.isclose(ess(project(w,np.array([2,2,0]))),2).all()
        assert np.isclose(ess(w),8/3).all()
