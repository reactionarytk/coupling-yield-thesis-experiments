from pathlib import Path
import sys, os, json, time
from types import MethodType
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SRC=ROOT/'00_当前论文/07_分章代码数据与结果/第四章/代码/E04_01_角色图单模型与模块检查'
sys.path.insert(0,str(SRC/'chapter45_revision_20261031'))
import graph_core as g
import data
import run_role_graph_inner as original_inputs
import torch
from torch import nn
import dgl
import copy

source=ROOT/'reaction-center-platform/experiments/suzuki_feature_validation'
data.SOURCE = g.SOURCE = original_inputs.SOURCE = source
data.WORKSPACE=ROOT
data.GEOMETRY=ROOT/'suzuki_external_structure_validation_20261004/03_xtb_enrichment/xtb_3d_bond_invariant_features.csv'

class SymmetricSubstrates(g.CompactRoleGraph):
    """The two readout channels see both substrates with equal weight."""
    def forward(self, graph, incidence, product, b_ids, l_ids, conditions, rows):
        z=self.encoder(graph)
        first,second=z[b_ids[rows]],z[l_ids[rows]]
        x=(self.project_b(first)+self.project_b(second))*.5
        y=(self.project_l(first)+self.project_l(second))*.5
        context=self.project_ctx(incidence[rows]@z-(first+second))
        cond=torch.cat([e(conditions[rows,j]) for j,e in enumerate(self.condition_embeddings)],-1)
        x=x*(1+.25*torch.tanh(self.film_b(cond)))
        y=y*(1+.25*torch.tanh(self.film_l(cond)))
        out=self.predictor(torch.cat([x,y,x*y,context,cond],-1))
        return out[:,0]+self.condition_head(cond).squeeze(-1),out[:,1]

def make_model(name,nmol,sizes):
    if name=='no_aux_symmetric':
        return SymmetricSubstrates(nmol,sizes)
    if name=='no_aux':
        return g.CompactRoleGraph(nmol,sizes)
    raise ValueError(name)

g.build_model=make_model
EPOCHS=360
SEEDS=(20261128,20261129)
bundle=g.Bundle()
def get_folds():
    d=bundle.data
    for k in range(10):
        tr,te=g.official_split(d,k)
        yield 'official',str(k),tr,te
    for r in ('b','l'):
        for i in sorted(np.unique(d[r])):
            yield {'b':'boryl','l':'leaving'}[r],str(i),np.flatnonzero(d[r]!=i),np.flatnonzero(d[r]==i)
    # Matched by Ch. 3 pair definition, e.g. (4,10).
    for b,l in sorted(set(zip(d['b'],d['l']))):
        mask=(d['b']==b)&(d['l']==l)
        yield 'pair',f'{b:02d}-{l:02d}',np.flatnonzero(~mask),np.flatnonzero(mask)

# Reuse the original training loop while explicitly turning off the role-wise
# auxiliary grouping loss for both arms.
import inspect
text=inspect.getsource(g.fit).replace("name=='no_aux'","name.startswith('no_aux')")
exec(compile(text,inspect.getfile(g.fit),'exec'),g.__dict__)

start=time.perf_counter()
for task,fold,tr,te in get_folds():
    if len(sys.argv)>1 and {task,f'{task}:{fold}'}.isdisjoint(sys.argv[1:]):continue
    seeds=SEEDS if task!='pair' else SEEDS[:1]
    arms=('no_aux','no_aux_symmetric') if task!='pair' else ('no_aux',)
    for seed in seeds:
        for name in arms:
            dest=OUT/'pred'/f'{task}_{fold}_{seed}_{name}.npz'
            if dest.exists():continue
            dest.parent.mkdir(exist_ok=True)
            assert np.intersect1d(tr,te).size==0 and len(tr)+len(te)==5760
            m,c,cp=g.fit(bundle,tr,name,seed,dest.with_suffix('.pt'),epochs=EPOCHS)
            prediction=g.predict(bundle,m,c,te,cp['mean'],cp['std'],passes=30,seed=seed+17)
            invariant_error=None
            if name=='no_aux_symmetric':
                orig_b,orig_l=bundle.bids,bundle.lids
                original=g.predict(bundle,m,c,te,cp['mean'],cp['std'],passes=1)
                bundle.bids,bundle.lids=orig_l,orig_b
                exchanged=g.predict(bundle,m,c,te,cp['mean'],cp['std'],passes=1)
                bundle.bids,bundle.lids=orig_b,orig_l
                invariant_error=float(np.max(np.abs(original-exchanged)))
                assert invariant_error<1e-6,invariant_error
            np.savez_compressed(dest,tr=tr,te=te,seed=seed,name=name,yield_true=bundle.data['y'][te],
                                pred=prediction,parameters=cp['parameters'],seconds=cp['seconds'],
                                invariant_error=invariant_error if invariant_error is not None else np.nan,
                                task=task,fold=fold,epochs=EPOCHS)
            print(task,fold,seed,name,g.metrics(bundle.data['y'][te],prediction)['mae'],cp['parameters'],round(time.perf_counter()-start,1),flush=True)

