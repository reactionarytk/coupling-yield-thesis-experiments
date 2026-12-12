"""Only aggregates or schematic examples. No private atom identity or individual prediction."""
from figures import plt
from matplotlib import font_manager
from matplotlib.patches import Circle
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import subprocess
subprocess.run(['dot','-Tpng','architecture.dot','-o','architecture.png'],check=True)
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
colors=['#195969','#c55828','#6866a5','#388778','#9b5578','#756033','#55677a']
P=['product_scaffold','boryl_unseen','leaving_unseen']
L=['产物骨架留出','含硼底物未见','离去侧底物未见']
def end(fig,name):
    fig.tight_layout(pad=1.25)
    fig.savefig(name+'.png',dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def panels(title):
    fig,axs=plt.subplots(1,3,figsize=(12,4.3),sharey=True)
    fig.suptitle(title,fontsize=14,fontweight='bold')
    for ax,label in zip(axs,L):
        ax.set_title(label,fontsize=11,pad=10)
        ax.grid(axis='x',alpha=.17)
        ax.set_axisbelow(True)
    return fig,axs
def concept():
    fig,ax=plt.subplots(figsize=(8.6,3.3))
    ax.set_xlim(-.7,8.9);ax.set_ylim(-1.25,1.85);ax.axis('off');ax.set_aspect('equal')
    xy=np.array([[0,0],[.8,.83],[1.86,.65],[2.53,-.18],[1.61,-.67],[.65,-.77],[-.2,1.36]])
    for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(1,6)]:
        ax.plot(*xy[[i,j]].T,color=colors[0],lw=2.6)
    for i in [3,4]:
        ax.plot(*xy[[1,i]].T,color=colors[1],lw=1.7,ls='--')
    for i,(x,y) in enumerate(xy):
        ax.add_patch(Circle((x,y),.18,fc=colors[1] if i==1 else colors[0],zorder=3))
        ax.text(x,y,('B' if i==6 else 'C'),color='white',ha='center',va='center',zorder=4)
    for i,(name,desc) in enumerate([('原子节点','元素、手性、电荷、角色与位点标记'),('化学键边','键型、键长、键级与结构编辑'),('空间边','同一构象内的非键邻居，距离不超过 4 Å')]):
        y=1.38-i*1.02
        ax.text(3.3,y,name,color=colors[i==2],fontsize=12,fontweight='bold')
        ax.text(3.3,y-.39,desc,fontsize=10)
    ax.set_title('双关系图示意  ·  实线为共价键，虚线为空间边示例',fontsize=13)
    end(fig,'relations')
    fig,ax=plt.subplots(figsize=(7.2,3.7))
    mask=np.zeros((4,6))
    for a,b in [(0,0),(1,1),(2,4),(3,5)]:mask[a,b]=2
    for a,b in [(1,1),(2,4)]:
        mask[a,b]+=1
        mask[max(0,a-1):a+2,max(0,b-1):b+2]+=.5
    im=ax.imshow(mask,cmap='GnBu',aspect='auto')
    ax.set_xticks(range(6),['A 邻位','A 中心','A 柄','B 柄','B 中心','B 邻位'])
    ax.set_yticks(range(4),['产物 A 邻位','产物 A 中心','产物 B 中心','产物 B 邻位'])
    for i,j in np.ndindex(mask.shape):
        ax.text(j,i,f'{mask[i,j]:g}',ha='center',va='center',color='white' if mask[i,j]>2 else '#16405a')
    ax.set_title('原子交叉注意力的软偏置  ·  示意值',pad=11)
    ax.set_xlabel('列为反应物键值原子。偏置加到注意力分数后再归一化。')
    end(fig,'attention')
def curves():
    d=pd.read_csv('curves.csv').query('i>0')
    fig,axs=plt.subplots(1,2,figsize=(10.6,3.7),sharey=True)
    for ax,m in zip(axs,['M3','M4']):
        z=d[d['mode']==m].groupby('epoch')
        for label,col,color in [('训练','training_MAE',colors[0]),('验证','validation_MAE',colors[1])]:
            x=z[col].mean();ax.plot(x.index,x.values,label=label,color=color,lw=2)
            ax.fill_between(x.index,z[col].min().values,z[col].max().values,color=color,alpha=.1)
        ax.set_title(m+' 四个开发池的均值与范围');ax.set_xlabel('训练轮次')
        ax.legend(frameon=False);ax.grid(alpha=.2);ax.set_xticks([1,4,8,12,16])
    axs[0].set_ylabel('MAE（产率百分点）')
    end(fig,'learning')
def compare():
    d=pd.read_csv('overall_metrics.csv')
    ms=['RF','XGB','F1','F2','M3','M4']
    for field,title,xlabel,name in [('MAE','全产率预测  ·  主种子与冻结基线','MAE（越低越好）','overall'),('hits','各外折按预测产率取前 10%  ·  达标命中','命中数（越高越好）','screening')]:
        fig,axs=panels(title)
        for ax,p in zip(axs,P):
            v=d[d.protocol==p].set_index('model').loc[ms,field]
            y=-np.arange(len(v))
            ax.barh(y,v.values,color=[colors[0]]*4+[colors[2],colors[1]],height=.59)
            ax.set_yticks(y,ms);ax.set_xlabel(xlabel);ax.set_xlim(0,max(v.values)*1.21)
            for j,a in zip(y,v.values):ax.text(a*1.015,j,f'{a:.2f}' if field=='MAE' else str(int(a)),va='center')
        end(fig,name)
    d=pd.read_csv('paired_bootstrap.csv').query("model=='M4' and metric=='MAE'")
    for ms,labels,title,name in [(['M3','RF','XGB','F1','F2'],['M3','RF','XGB','F1','F2'],'相对各对照的 MAE 改善及 95% 区间','effects'),
       (['noSpace','noLocal','noBias','noDelta'],['空间消息','物化属性','注意力偏置','变化表示'],'保留模块的 MAE 改善及 95% 区间','ablation')]:
        if not set(ms)<=set(d.control):continue
        fig,axs=panels(title)
        lim=d[d.control.isin(ms)]
        for ax,p in zip(axs,P):
            ax.axvline(0,color='#7b8990',lw=1,ls='--')
            v=d[d.protocol==p].set_index('control').loc[ms]
            for i,(_,r) in enumerate(v.iterrows()):
                ax.plot([r.low,r.high],[-i,-i],color=colors[0],lw=2)
                ax.scatter([r.value],[-i],s=36,zorder=4,color=colors[1])
                ax.text(r.value,-i+.17,f'{r.value:+.3f}',ha='center',fontsize=9)
            ax.set_yticks(-np.arange(len(ms)),labels)
            ax.set_xlim(lim.low.min()-.08,lim.high.max()+.08)
            ax.set_ylim(-len(ms)+.55,.65);ax.set_xlabel('产率百分点（正值有利于完整模型）')
        end(fig,name)
if __name__=='__main__':concept();curves();compare()
