"""Regression checks use synthetic reactions only. The local identity module checks the historical environment."""
from review import *
def test():
    a,b,q='OB(O)c1ccccc1','Brc1ccccc1','c1ccccc1-c1ccccc1'
    assert classify(a,b,q)['grade']=='exact' and reverse(a,b,q)
    assert classify(b,a,q)['grade']=='exact'
    assert classify(a,'Brc1ccccc1Cl','Clc1ccccc1-c1ccccc1')['handle']=='Br'
    assert classify('CC1(C)OB(B2OC(C)(C)C(C)(C)O2)OC1(C)C',b,q)['grade']=='no_pair'
    assert classify('OB(O)c1cccc(C)c1',b,'Cc1ccc(-c2ccccc2)cc1')['grade']=='no_match'
    assert classify(a,'Clc1ccccc1','c1ccccc1-c1ccccc1.[Na+]')['product_multifragment']==1
    assert extra(*[parse(x)[0] for x in [a,'Brc1ccc(Br)cc1','c1ccc(-c2ccc(-c3ccccc3)cc2)cc1']],True)=='double'
    assert mapped('c1ccccc1>>c1ccccc1')=='no_cross'
    assert classify(a,'Brc1ccccc1','c1ccccc1')['match']==0
    print('9 synthetic checks passed')
if __name__=='__main__':test()
