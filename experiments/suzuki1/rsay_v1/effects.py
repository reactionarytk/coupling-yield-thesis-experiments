"""Frozen paired contrasts. Positive values favor the second model."""
import pandas as pd
from figures import plt
from pathlib import Path

f=pd.read_csv(Path(__file__).with_name('paired_bootstrap.csv'))
pairs=[('RF','F4','Tuned RF to F4'),('historical','F4','Historical RF to F4'),
       ('F0','F4','QRF to F4'),('F1','F4','Constant to F4'),('F2','F4','Generic gate to F4'),
       ('F3','F4','Add support gaps'),('R1','R2','Asymmetric roles'),('R2','R3','Add local context')]
fig,axs=plt.subplots(1,3,figsize=(11.8,4.6),sharey=True)
for ax,proto,title in zip(axs,f.protocol.unique(),['Product scaffold','Unseen boron side','Unseen leaving side']):
    ax.axvline(0,color='#666',ls='--',lw=1)
    for i,(a,b,label) in enumerate(pairs):
        r=f[(f.protocol==proto)&(f.cohort=='all')&(f.control==a)&(f.proposed==b)&(f.metric=='ae')].iloc[0]
        ax.plot([r.low,r.high],[-i,-i],lw=2,color='#49728c')
        ax.scatter(r.gain,-i,color='#083c5a',s=27,zorder=3)
    ax.set(xlim=(-.6,1.27),yticks=[-i for i in range(len(pairs))],yticklabels=[r[2] for r in pairs],title=title)
    ax.grid(axis='y',alpha=.15)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
fig.supxlabel('Reduction in MAE (yield percentage points), paired 95% intervals',fontsize=11)
fig.tight_layout()
fig.savefig('effects.png',dpi=160)
