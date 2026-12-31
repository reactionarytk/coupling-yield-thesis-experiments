"""Standalone plot from public summaries only."""
from pathlib import Path
import csv
from html import escape
D=Path(__file__).resolve().parent
def read(file):
    with (D/file).open(encoding='utf8') as f:return list(csv.DictReader(f))
a=read('role_paired.csv')+read('paired.csv')
data={(r['split'],r['ref'],r['method']):r for r in a}
splits=['recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random']
labels=['条件组合','产物骨架','含硼侧','离去侧','相邻块','随机']
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="585" viewBox="0 0 1060 585"><rect width="1060" height="585" fill="#fafbfc"/><g font-family="Microsoft YaHei,Arial,sans-serif" fill="#17304a">']
def text(x,y,s,sz=15,w=400,align='start'):
    out.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" text-anchor="{align}">{escape(s)}</text>')
def line(x,y,a,b,c,w=1):
    out.append(f'<path d="M {x} {y} L {a} {b}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
text(36,52,'角色对齐与联合核的配对检验',27,700)
text(36,85,'基准 MAE 减目标 MAE（产率百分点）   ·   点位于零线右侧表示目标误差更小   ·   线段为 95% 配对区间',16)
for u,(ref,method,head) in enumerate([('R2','R4','无序平均核 → 学习对齐'),('K5','K6','简单混合核 → 六项联合核')]):
    x=32+u*508
    text(x+5,143,head,19,700)
    text(x+480,143,ref+' − '+method,16,500,'end')
    extent=max(.2,max(abs(float(data[s,ref,method][f])) for s in splits for f in ['lo','hi']))
    extent=(int(extent*10+.999999))/10
    axis=x+250
    for c in [-1,-.5,0,.5,1]:
        xx=axis+c*142
        line(xx,166,xx,466,'#8399ae' if not c else '#dbe3ec',1.6 if not c else 1)
        text(xx,491,f'{c*extent:+.2f}' if c else '0',13,400,'middle')
    for i,(s,label) in enumerate(zip(splits,labels)):
        row=data[s,ref,method]
        y=192+i*50
        text(x+5,y+5,label,15,700 if not i else 400)
        lo,d,hi=[axis+float(row[f])/extent*142 for f in ('lo','delta','hi')]
        color='#00796b' if not i else '#446c99'
        line(lo,y,hi,y,color,3)
        out.append(f'<circle cx="{d}" cy="{y}" r="6" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
        text(x+477,y+5,format(float(row['delta']),'+.3f'),15,600,'end')
line(36,522,1010,522,'#cfdae4')
text(36,554,'第一行是预设主划分。每折按留出组配对重抽样 3,000 次。三项主比较的多重性调整区间另见报告。',15)
(D/'plot.svg').write_text(''.join(out)+'</g></svg>\n',encoding='utf8')
