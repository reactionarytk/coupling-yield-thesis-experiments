import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def chart(data,title,unit,out):
    ax=data.plot.bar(figsize=(8.6,4.4),color=['#066c72','#da7529','#414f94','#9b4971','#7d9762'],width=.78,rot=0)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
    ax.set(title=title,ylabel=unit,xlabel='')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='best',fontsize=8)
    plt.tight_layout()
    plt.savefig(out,dpi=160)
    plt.close()
if __name__=='__main__':
    f=pd.read_csv('p0_structure.csv').groupby('view').sum(numeric_only=True)
    x=f[['top_tied','K_boundary','K_change_L0']].div(f.valid,axis=0)*100
    x.columns=['Tied maximum','Tie across K=20','Changed set vs L0']
    chart(x,'Local fingerprint retrieval in development folds','Query appearances (%)','p0.png')
