"""Exact comparison with the archived RF structure channels, no outcomes read for feature choice."""
from data import *
sys.path.insert(0,str(H.parent/'code'))
from phase2_inputs import structure_matrix
verify()
recreated=structure_matrix(rows,radius=2,size=1024,counts=False,kind='fixed')
assert recreated.shape==whole.shape==(4627,3072)
assert np.all(recreated.data==1) and (whole!=recreated).nnz==0
m=read(H/'input_parity.json')
m['P5_structure']=dict(rows=len(rows),width=3072,radius=2,binary=True,chiral=True,slots=['role_pair[0]','role_pair[1]','target'],differing_entries=0,empty_slots=[int(np.sum(whole[:,i:i+1024].getnnz(axis=1)==0)) for i in [0,1024,2048]],implementation_sha256=digest(H.parent/'code/phase2_inputs.py'))
m['P5_condition']='DictVectorizer fit only on train, typed field unknown indicators on held out, training temperature scaling for neural branches. Tree input temperature not standardized.'
save('input_parity.json',m)
print(m['P5_structure'])
