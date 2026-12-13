"""Offline summaries. Never mix historical, replay or partial runs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
h=Path(__file__).resolve().parent
v=h.parent/'literature_benchmark_gnn_v2'
for name in ['overall_metrics','high_yield_metrics','fixed_candidate_metrics','literature_baseline_metrics','paired_bootstrap','dropout_cpu_comparison']:
 f=name+'.csv'
 df=pd.read_csv(v/f)
 df.insert(0,'source','historical_v2_0e48138_only')
 df.to_csv(h/f,index=False)
curve=pd.read_csv('private/lb3/curve_0.csv')
curve.to_csv(h/'learning_curves.csv',index=False)
g=pd.read_csv(h/'perera_reproduction_metrics.csv').query("model=='GNAN_author_weights'")
s=pd.read_csv(h/'structure_support_metrics.csv')
assert len(g)==10
c=curve.iloc[-1]
pd.DataFrame([dict(dataset='Perera',split=0,status='interrupted' if c.epoch<500 else 'check_final',epoch=int(c.epoch),updates=int(c.updates),planned=500,train_MAE=c.train_MAE,lr=c.lr),
dict(dataset='Suzuki1',split='product_scaffold',status='v2_heldout_pooled_only',epochs_by_fold='43/27/35/33/28',test_MAE=15.66660311850405)]).to_csv(h/'gnan_training_budget.csv',index=False)
fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
ax[0].plot(g.split,g.MAE,'o-',color='#166265')
ax[0].axhline(g.MAE.mean(),color='#b44d22',ls='--',label='Mean %.3f'%g.MAE.mean())
ax[0].legend(frameon=False)
ax[0].set(title='Perera | Author checkpoints',xlabel='Published split',ylabel='Test MAE (pp)',xticks=range(10))
ax[1].plot(curve.epoch,curve.train_MAE,color='#166265')
ax[1].set(title='Perera | New fit, split 0',xlabel='Epoch (500 planned)',ylabel='Training MAE (pp)')
s.pivot(index='role',columns='arm',values='MAE').loc[['both','boryl_only','leaving_only','neither']].plot.bar(ax=ax[2],color=['#166265','#da8e51'],rot=0)
ax[2].set_xticklabels(['Both','B only','LG only','Neither'])
ax[2].set(title='Suzuki1 | Historical v2',ylabel='Scaffold MAE (pp)',xlabel='Substrates seen in training',ylim=(0,24))
ax[2].legend(ncol=2,frameon=False,loc='upper center')
fig.savefig(h/'diagnostics.png',dpi=170)

