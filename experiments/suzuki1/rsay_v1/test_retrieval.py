from test_rsay import unittest,np
class Retrieval(unittest.TestCase):
    def test_ties(self):
        from retrieval import choose_weights
        x=np.array([[1,.75,.75,.75,.5],[0,0,0,0,0.]])
        w,v,t=choose_weights(x,2,.1)
        r=w.toarray()
        assert t.all() and np.allclose(r[1],.2) and np.isclose(r[0,0]/r[0,1],3*np.exp(2.5))
        assert r[0,4]==0 and np.allclose(r.sum(1),1)
