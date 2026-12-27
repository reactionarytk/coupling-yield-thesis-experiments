"""Draw paired absolute error reductions. Uses only aggregate comparison table."""
import csv
from pathlib import Path
root=Path(__file__).parent
data={(r['split'],r['reference'],r['target']):r for r in csv.DictReader((root/'paired.csv').open())}
labels={'recipe':'条件组合','product_scaffold':'产物骨架','boryl_unseen':'含硼底物','leaving_unseen':'离去侧底物','block':'相邻块','random':'随机划分'}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="620" viewBox="0 0 1180 620"><rect width="1180" height="620" fill="#fcfbf7"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
def text(x,y,s,size=16,c='#163548',anchor='start',bold=False):
    svg.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{s}</text>')
def line(x,y,z,w,color,sw=1):
    svg.append(f'<line x1="{x}" x2="{z}" y1="{y}" y2="{w}" stroke="{color}" stroke-width="{sw}"/>')
text(36,54,'同样的结构和条件信息，改哪一步能降低预测误差？',29,bold=True)
text(36,94,'Suzuki1  /  对照组 MAE 减去比较组 MAE，正值表示误差降低（产率百分点）',17,'#516770')
for j,(name,l,r) in enumerate([('外部等权下加入交互','EqAdd','Eq6'),('由固定权重改为学习六项权重','K','MKL6')]):
    x0=170+510*j
    xx=lambda t:x0+(t+.2)*460
    text(x0,154,name,21,bold=True)
    text(x0,185,l+'  →  '+r,15,'#526e7b')
    for i in range(-1,4):
        x=xx(i*.2)
        line(x,203,x,516,'#738c96' if i==0 else '#d8dfdf',1.8 if i==0 else 1)
        text(x,542,('%g'%(i*.2)),14,'#526e7b','middle')
    for i,(s,label) in enumerate(labels.items()):
        y=232+52*i
        if not j:text(36,y+6,label,17,bold=(i==0))
        a,b,g=(float(data[s,l,r][n]) for n in ['lo','hi','gain'])
        col='#036d65' if a>0 else ('#af4c27' if b<0 else '#5b7084')
        line(xx(a),y,xx(b),y,col,3)
        for pos in [xx(a),xx(b)]:line(pos,y-6,pos,y+6,col,2)
        svg.append(f'<circle cx="{xx(g)}" cy="{y}" r="6" fill="{col}"/>')
        text(x0+388,y+6,f'{g:+.3f}',17,col,bold=True)
text(36,591,'横线为 3,000 次折内分组配对重抽样的 95% 区间。右图第一行为主检验，其余为探索性比较。',16,'#445d6a')
svg.append('</g></svg>')
(root/'effect.svg').write_text('\n'.join(svg),'utf8')
