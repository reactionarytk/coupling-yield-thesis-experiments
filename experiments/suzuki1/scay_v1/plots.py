"""Aggregate figures only. Original RF selects all candidates shown."""
from scay import *
from figures import plt
from matplotlib import font_manager
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'font.size':10,'axes.titleweight':'bold'})
palette=['#176477','#c45a29','#58619d','#6b854a','#a44f72']
labels=['产物骨架留出','含硼底物未见','离去侧底物未见']
def panels(title):
    fig,axs=plt.subplots(1,3,figsize=(12.6,4.4),sharey=True)
    fig.suptitle(title,fontsize=14,weight='bold',y=.995)
    for ax,title in zip(axs,labels):
        ax.set_title(title,pad=9)
        ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    return fig,axs
def savefig(fig,axs,f,leg=True):
    if leg:fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=[0,.085 if leg else 0,1,.98])
    fig.savefig(f+'.png',dpi=170)
    plt.close(fig)
def main():
    setup()
    records={}
    for p in PROTOCOLS:
        arr=[]
        for k in db.plans:
            if k[:-2]!=p:continue
            d=read(f'p0/{k}.pkl')['test']
            t=pick(d)
            t['y']=db.y[t.idx]
            arr.append(t)
        records[p]=stack(arr)
    fig,axs=panels('原 RF 前 10% 候选的残差分布')
    for ax,t in zip(axs,records.values()):
        for col,m in zip(palette,['RF','F2']):
            edges=np.arange(-45,36,5)
            prob,_=np.histogram(np.clip(t.y-t[m],-45,35),edges)
            ax.stairs(prob*100/len(t),edges,label=m,color=col,linewidth=2)
        ax.axvline(0,color='gray',ls='--')
        ax.set_xlabel('真实产率减预测值（百分点，尾部并入端组）')
    axs[0].set_ylabel('候选占比（%）')
    savefig(fig,axs,'residual')
    fig,axs=panels('入选后的预测排名与残差中位数')
    for ax,t in zip(axs,records.values()):
        for col,m in zip(palette,['RF','F2']):
            idx=(100*(1-t.pct)).astype(int)
            series=(t.y-t[m]).groupby(idx).median()
            ax.plot(series.index+.5,series.values,'o-',color=col,label=m)
        ax.axhline(0,color='gray',ls='--')
        ax.set_xlabel('距最高名次的百分比（越小排名越高）')
        ax.set_xticks(range(0,11,2))
    axs[0].set_ylabel('残差中位数（百分点）')
    savefig(fig,axs,'rank')
    d=pd.read_csv('calibration_metrics.csv').query("selector=='RF'")
    for metric,title,unit,f in [('MAE','同一候选名单的估值误差','MAE（产率百分点）','mae'),
                                 ('over10','高估实际产率超过 10 个百分点的比例','严重高估率（%）','risk')]:
        fig,axs=panels(title)
        for ax,p in zip(axs,PROTOCOLS):
            df=d[d.protocol==p].set_index('model')
            for j,(tag,name) in enumerate([('C0','未校正'),('C1','全体中位数'),('C2','候选中位数'),('policy','冻结策略')]):
                x=np.arange(2)+.2*(j-1.5)
                v=df.loc[['RF.'+tag,'F2.'+tag],metric].values*(100 if f=='risk' else 1)
                ax.bar(x,v,.18,label=name,color=palette[j])
                for a,b in zip(x,v):ax.text(a,b+.12,f'{b:.2f}' if f=='mae' else f'{b:.1f}',ha='center',fontsize=8)
            ax.set_xticks([0,1],['RF','F2'])
            ax.set_ylim(0,11 if f=='mae' else 25)
        axs[0].set_ylabel(unit)
        savefig(fig,axs,f)
    fig,axs=panels('配对 MAE 改善及 95% 区间')
    ci=pd.read_csv('paired_bootstrap.csv').query("selector=='RF' and metric=='MAE'")
    pairs=[('RF.C0','RF.C2'),('RF.C1','RF.C2'),('RF.C2','F2.C2'),('F2.C0','F2.C2'),('F2.C1','F2.C2'),('F2.C2','F2.policy')]
    for ax,p in zip(axs,PROTOCOLS):
        ax.axvline(0,color='gray',ls='--')
        for j,(a,b) in enumerate(pairs):
            r=ci[(ci.protocol==p)&(ci.control==a)&(ci.proposed==b)].iloc[0]
            ax.plot([r.low,r.high],[-j,-j],lw=2,color=palette[0])
            ax.scatter(r.gain,-j,color=palette[1],zorder=3)
        ax.set_yticks(-np.arange(len(pairs)),['原 RF → RF 候选','RF 全体 → RF 候选','RF 候选 → F2 候选','原 F2 → F2 候选','F2 全体 → F2 候选','F2 候选 → 冻结策略'])
        ax.set_xlim(-.72,1.25)
        ax.set_xlabel('MAE 改善（百分点，正值有利）')
    savefig(fig,axs,'paired',False)
if __name__=='__main__':main()
