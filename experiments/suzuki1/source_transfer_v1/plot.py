"""Re-render solely from public aggregate outputs."""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
d=Path(__file__).parent
def df(s):return pd.read_csv(d/(s+'.csv'))
main=['product_scaffold','boryl_unseen','leaving_unseen']
stress=['random','block','recipe']
order=main+stress
short=['产物骨架','含硼未见','离去未见','随机行','相邻块','条件未见']
ink='#1c3346';blue='#366b91';jade='#087864';rust='#b9532d';muted='#596c7d'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
fig,ax=plt.subplots(2,2,figsize=(13.8,9.5))
fig.subplots_adjust(left=.077,right=.968,top=.844,bottom=.114,hspace=.55,wspace=.27)
fig.text(.052,.94,'Suzuki1    /    条件复用与跨结构产率预测',fontsize=20,weight='bold')
fig.text(.052,.899,'每种划分五个外层折。前三项沿用结构留出，另外三项只用于评估划分敏感性。',fontsize=11,color=muted)
for a,title in zip(ax.ravel(),['相同底物组合几乎没有重复实验','同一模型遇到未见条件组合时的误差','不同测试划分的全体 R²','同预算下前 10% 高产命中率']):
    a.set_title(title,fontsize=13,weight='bold',loc='left',pad=13)
    a.spines[['top','right','left']].set_visible(False)
    a.spines['bottom'].set_color('#bdc9d1');a.set_axisbelow(True);a.grid(axis='y',color='#dce2e7',lw=.75)
    a.tick_params(length=0,pad=6)
a=ax[0,0]
s=df('histogram');x=np.arange(len(s))
a.bar(x,s.n,color=[blue]*8+[rust]*2,width=.8)
for j,v in enumerate(s.n):a.text(j,v+15,str(v),ha='center',size=9)
a.set_xticks(x,[str(i) for i in s.left]);a.set_ylim(0,1060);a.set_ylabel('条数');a.set_xlabel('产率分箱下限（%），最后一档包含 100%')
a.text(.02,.87,'4,627 条记录  /  4,623 对底物',color=muted,transform=a.transAxes)
a=ax[0,1];x=np.arange(3)
for i,(tag,lab,c) in enumerate([('shared','开发集见过条件组合',jade),('novel','未见条件组合',rust)]):
    t=df('subgroups').query("model=='MAE' and group==@tag").set_index('protocol').loc[main]
    pos=x+.32*(i-.5)
    a.bar(pos,t.mae,width=.30,label=lab,color=c)
    for j,v in zip(pos,t.mae):a.text(j,v+.25,f'{v:.2f}',ha='center',fontsize=9)
a.set_ylim(0,21);a.set_xticks(x,short[:3]);a.set_ylabel('MAE（产率百分点）');a.legend(frameon=False,ncol=2,loc='upper center',fontsize=9)
for a,s,metric in [(ax[1,0],'metrics','r2'),(ax[1,1],'rank','precision')]:
    z=df(s).query("fold==0")
    order2=order if s=='metrics' else main
    x=np.arange(len(order2))
    for i,(m,lab,c) in enumerate([('RF','原 RF',blue),('MAE','MAE 组合',jade),('MSE','MSE 组合',rust)]):
        t=z[z.model==m].set_index('protocol').loc[order2,metric].values
        offset=x+.245*(i-1)
        if s=='rank':
            t=t*100
            for j,v in zip(offset,t):a.text(j,v+1,f'{v:.1f}',ha='center',fontsize=9)
        a.bar(offset,t,width=.232,label=lab,color=c)
    a.set_xticks(x,short[:len(x)]);a.legend(frameon=False,ncol=3,loc='upper center',fontsize=9)
    if s=='metrics':a.set_ylim(min(0,z.r2.min()-.03),max(.65,z.r2.max()+.1));a.set_ylabel('合并五折 R²');a.axvline(2.5,color=muted,ls='--',lw=.8)
    else:a.set_ylim(0,106);a.set_ylabel('候选中真实产率 ≥ 80% 的比例（%）')
fig.text(.055,.027,'条件组合指试剂、催化剂、溶剂及温度编码。相邻块不能代替文献来源。筛选每折各自排序，不能按真实产率预先删选。',color=muted)
fig.savefig(d/'summary.png',dpi=140)

