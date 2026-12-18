"""Paper-independent summary of the frozen evaluation; no reaction-level data."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
D=Path(__file__).resolve().parent
def data(f):return pd.read_csv(D/(f+'.csv'))
green='#057869';blue='#26486b';red='#b9512c';muted='#586e7e'
plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'text.color':blue,'axes.labelcolor':blue,
    'xtick.color':muted,'ytick.color':muted,'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans']})
fig,ax=plt.subplots(2,2,figsize=(12.8,8.8))
fig.subplots_adjust(left=.09,right=.967,top=.845,bottom=.107,hspace=.55,wspace=.32)
fig.text(.055,.94,'Suzuki1    /    未见结构下的产率预测',weight='bold',fontsize=19)
fig.text(.055,.899,'三种留出均使用五个外层折。预测时已知反应底物、指定目标产物及计划实验条件。',color=muted,fontsize=11)
protos=['product_scaffold','boryl_unseen','leaving_unseen']
ch=['产物骨架','含硼未见','离去侧未见']
for a,title in zip(ax.flat,['全体反应的 MAE 改善及 95% 配对区间','事先知道档位会低估预测难度','优先估值预计误差最低的反应','同等筛选预算下的高产命中率']):
    a.spines[['top','right','left']].set_visible(False)
    a.spines['bottom'].set_color('#c8d7dd')
    a.tick_params(length=0,pad=6);a.grid(axis='y',alpha=.14);a.set_axisbelow(True)
    a.set_title(title,loc='left',fontsize=13,weight='bold',pad=15)
a=ax[0,0];z=data('paired_intervals').query("scope=='all' and method=='ens'")
for dy,s,lab,c in [(.13,'historical','相对原 RF',green),(-.13,'F2','相对普通融合 F2',red)]:
    r=z[z.control==s].set_index('protocol').loc[protos]
    a.errorbar(r.gain,2-np.arange(3)+dy,xerr=[r.gain-r.low,r.high-r.gain],fmt='o',capsize=3,color=c,label=lab)
a.axvline(0,ls='--',color=muted,lw=1);a.set_yticks([2,1,0],ch)
a.set_xlabel('MAE 降低量（产率百分点，正值有利）');a.set_ylim(-.7,2.6)
a.legend(frameon=False,loc='lower right',ncol=2,fontsize=9)
def bars(a,sets,top,bot=0,fmt='.2f'):
    for j,(val,lab,c) in enumerate(sets):
        off=.8/len(sets)
        x=np.arange(3)+(j-(len(sets)-1)/2)*off
        a.bar(x,val,off*.88,label=lab,color=c)
        for u,g in zip(x,val):a.text(u,g+(top-bot)*.014,format(g,fmt),ha='center',fontsize=8.5)
    a.set_xticks(np.arange(3),ch);a.set_ylim(bot,top);a.legend(frameon=False,ncol=len(sets),loc='upper left',fontsize=9)
a=ax[0,1];z=data('diagnostic_only').set_index('protocol').loc[protos]
m=data('metrics').query("fold==0 and model=='ens'").set_index('protocol').loc[protos]
bars(a,[(z.unusable_true_band_MAE,'真档位（不可用）','#abbcc8'),(z.hard,'预测后分档',red),(m.mae,'低成本组合',green)],19)
a.set_ylabel('MAE（产率百分点）')
a=ax[1,0];z=data('coverage_risk').query("rule=='risk'")
for proto,label,c in zip(protos,ch,[blue,green,red]):
    r=z[z.protocol==proto]
    a.plot(r.requested*100,r.accepted,'o-',label=label,color=c,lw=2)
a.set_ylim(6,15);a.set_xticks([25,50,75,100]);a.set_xlabel('提供估值的记录比例（%）')
a.set_ylabel('已选记录 MAE（产率百分点）');a.legend(frameon=False,loc='lower right')
a=ax[1,1];z=data('screening').query("tail=='high' and fold==0")
bars(a,[(z[z.model==n].set_index('protocol').loc[protos].precision*100,lab,c) for n,lab,c in [('historical','原 RF',blue),('highAP','高产概率排序',red),('ens','组合估值排序',green)]],105,0,'.1f')
a.set_ylabel('前 10% 中产率达到 80% 的比例（%）')
fig.text(.055,.026,'左下图各点的覆盖人群不同。右下图固定各折名额，三种策略各自排序。以上均为开发期评价。',fontsize=10,color=muted)
fig.savefig(D/'overview.png',dpi=150,facecolor='white')
