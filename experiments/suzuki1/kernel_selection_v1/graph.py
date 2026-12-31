"""Generate the forest plot from the public paired table. No record-level input."""
from pathlib import Path
import csv,math
D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D/'paired.csv').open(encoding='utf8')))
splits=[('recipe','条件组合未见'),('product_scaffold','产物骨架未见'),('boryl_unseen','含硼底物未见'),('leaving_unseen','离去侧未见'),('block','相邻记录分块'),('random','随机划分')]
arms=[('E0','E6','分组与交互筛选','E0 − E6','#126b65'),('E0','E4','单属性筛选','E0 − E4','#2253a0'),('E3s','E4flat','相同核组合方式下更换筛选器','E3s − E4flat','#924b1a')]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="645" viewBox="0 0 1250 645"><rect width="100%" height="100%" fill="white"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
def txt(x,y,s,size=16,color='#1c3146',weight=400,anchor='middle'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}">{s}</text>')
def line(x,y,a,b,color,w):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{w}"/>')
txt(26,42,'Suzuki1  |  特征筛选能降低外层预测误差吗？',26,weight=700,anchor='start')
txt(28,75,'差值为参照方法的 MAE 减去目标方法的 MAE，单位为产率百分点。落在零线右侧表示改善。',16,anchor='start')
for i,(p,lab) in enumerate(splits):
    y=180+i*66
    if i%2==0:svg.append(f'<rect x="19" y="{y-24}" width="1210" height="66" fill="#f2f6f9"/>')
    txt(32,y+12,lab,17,weight=600,anchor='start')
def get(p,l,r):return next(q for q in rows if (q['split'],q['reference'],q['target'])==(p,l,r))
mx=max(abs(float(get(p,l,r)[v])) for p,_ in splits for l,r,*_ in arms for v in ('lo','hi'))
lim=math.ceil(mx*10)/10
for j,(l,r,label,model,color) in enumerate(arms):
    x=350+345*j
    txt(x,116,label,18,color,600)
    txt(x,143,model,15,color)
    def pos(v):return round(x+145*v/lim,1)
    for tick in (-lim,0,lim):
        xx=pos(tick)
        line(xx,157,xx,548,'#a1adba' if not tick else '#dde4eb',1)
        txt(xx,572,f'{tick:g}',14)
    for i,(p,_) in enumerate(splits):
        y=180+i*66
        v,a,b=[float(get(p,l,r)[n]) for n in ['gain','lo','hi']]
        line(pos(a),y,pos(b),y,color,3)
        for z in (a,b):line(pos(z),y-5,pos(z),y+5,color,2)
        svg.append(f'<circle cx="{pos(v)}" cy="{y}" r="5" fill="{color}"/>')
        txt(x,y+25,f'{v:+.3f}   [{a:.3f}, {b:.3f}]',15,color)
txt(27,616,'95% 配对区间按外层折内分组重抽样 3,000 次估计。主比较为左上角的条件组合留出 E0 − E6，其他比较为探索性。',16,anchor='start')
(D/'plot.svg').write_text(''.join(svg)+'</g></svg>','utf8')
