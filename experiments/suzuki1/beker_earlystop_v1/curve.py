"""SVG chart of the predefined condition-holdout diagnostics from public summaries."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D/'dev_curves.csv').open()))
data=[float(x['dev_mae_mean']) for x in rows if x['protocol']=='recipe' and x['model']=='coarseLig']
assert len(data)==50
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="626" viewBox="0 0 1000 348">','<rect width="1000" height="348" fill="white"/>']
def line(x,y,r,s,col='#d2dde1',dash='',w=1.3):
 svg.append(f'<line x1="{x}" y1="{y}" x2="{r}" y2="{s}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def text(x,y,s,color='#233e50',a='middle',f=20,b=400):
 svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{a}" font-size="{f}" font-weight="{b}" font-family="Microsoft YaHei, sans-serif">{s}</text>')
X=lambda e:84+(e-1)*867/49
Y=lambda v:283-48*(v-17)
text(28,26,'验证集 MAE（产率百分点）',a='start',f=20,b=600)
for y in range(17,22):
 line(84,Y(y),951,Y(y));text(65,Y(y)+6,str(y),a='end')
for k in [1,5,10,15,20,25,30,35,40,45,50]:
 text(X(k),309,str(k))
text(520,340,'训练轮次')
for k,c in [(4,'#107468'),(30,'#9a4e20'),(50,'#28475b')]:
 line(X(k),45,X(k),283,c,'5,6',1.6)
curve=' '.join(f'{X(i+1):.2f},{Y(v):.2f}' for i,v in enumerate(data))
svg.append(f'<polyline points="{curve}" fill="none" stroke="#12675f" stroke-linejoin="round" stroke-width="3.6"/>')
for k,c,tx,ty,a in [(4,'#107468',211,261,'start'),(30,'#9a4e20',X(30)-16,161,'end'),(50,'#28475b',939,142,'end')]:
 svg.append(f'<circle cx="{X(k)}" cy="{Y(data[k-1])}" r="6.5" fill="{c}" stroke="white" stroke-width="1.5"/>')
 text(tx,ty,f'第{k}轮  {data[k-1]:.3f}',c,a,21,600)
svg.append('</svg>')
(D/'validation.svg').write_bytes(('\n'.join(svg)+'\n').encode('utf8'))
