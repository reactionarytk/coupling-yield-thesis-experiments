from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
H=Path(__file__).resolve().parent
d=list(csv.DictReader((H/'paired_bootstrap.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(10.3,4.25),sharey=True)
for ax,tag,title in zip(axes,['E10-E11','E01-E11'],['Add paired geometry','Continue the force field']):
    labels=[]
    vals=[q for q in d if q['contrast']==tag and q['scope']=='all']
    for i,q in enumerate(vals):
        name={'product_scaffold':'Scaffold','boryl_unseen':'New boron','leaving_unseen':'New leaving'}[q['protocol']]
        labels.append(name+' / '+q['model'])
        dx,lo,hi=[float(q[z]) for z in ['gain','low','high']]
        color='#006764' if i%2==0 else '#ac5127'
        ax.hlines(5-i,lo,hi,color=color,linewidth=2)
        ax.plot(dx,5-i,'o',color=color)
        ax.text(.98,5-i,f'{dx:+.3f}',va='center',ha='right',transform=ax.get_yaxis_transform(),fontsize=9)
    ax.set_yticks(range(6),labels[::-1])
    mx=max(.12,max(abs(float(q[z])) for q in vals for z in ['high','low']))
    ax.set_xlim(-mx*1.1,mx*1.65);ax.set_ylim(-.65,5.7)
    ax.set_title(title,fontweight='bold',loc='left')
    ax.axvline(0,color='#78909c',ls='--',lw=1)
    ax.grid(axis='y',alpha=.18)
    ax.spines[['top','right','left']].set_visible(False)
fig.supxlabel('MAE reduction in yield points   /   positive favors the change   /   95% paired group intervals',fontsize=10)
fig.tight_layout()
fig.savefig(H/'paired.png',dpi=180,bbox_inches='tight')
