# -*- coding: utf-8 -*-
"""Derive a readable, non-selective interpretation from the signed-off summary tables."""
from pathlib import Path
import pandas as pd
import base64,json,re
H=Path(__file__).resolve().parent
def csv(n):return pd.read_csv(H/(n+'.csv'))
def summary():
 t=csv('aligned_summary');t=t[t.protocol=='product_scaffold']
 ci=pd.concat([v for v in [csv('partial_intervals'),csv('paired_bootstrap')] if len(v)])
 ci=ci[(ci.protocol=='product_scaffold')&(ci.metric=='MAE')]
 h=['## 当前能回答的问题']
 for arm,label in [('N0','GNAN'),('Y0','Yield-BERT 未增强版'),('Y1','YieldBERT-DA'),('Y2','YieldBERT-DA 多视图')]:
  u=t[t.comparator==arm].set_index('model')
  if u.empty:
   h.append(f'**{label}** 暂无完整的骨架外层折，不给出外层结论。')
   continue
  m=u.loc[arm];d=ci[(ci.arm==arm)&(ci.folds==m.folds)].set_index('reference')
  text=f'**{label}** 已完成产物骨架 {int(m.folds)}/5 折，共 {int(m.n)} 条反应。MAE 为 {m.MAE:.3f}。'
  for ref,name in [('RF','原 RF'),('XGB','XGBoost'),('M4','历史 RSGT')]:
   delta=u.loc[ref].MAE-m.MAE
   text+=f'相对 {name} 的 MAE 改善为 {delta:+.3f}'
   if ref in d.index:
    l,r=d.loc[ref].low,d.loc[ref].high
    text+=f'，95% 区间 [{l:+.3f}, {r:+.3f}]'
   text+='。'
  if m.folds==5:
   full=csv('overall_metrics')
   row=full[(full.model==arm)&(full.protocol=='product_scaffold')].iloc[0]
   text+=f'五折合并 RMSE 为 {row.RMSE:.3f}，R² 为 {row.R2:.3f}，平均偏差为 {row.bias:+.3f} 个百分点。'
  text+=f'各自排序时命中 {int(m.hits)}/{int(m.K)}，原 RF 为 {int(u.loc["RF"].hits)}/{int(m.K)}。固定原 RF 名单后，两者的估值 MAE 分别为 {m.fixed_MAE:.3f} 与 {u.loc["RF"].fixed_MAE:.3f}。'
  h.append(text)
 h.append('全文 MAE 改善均按参照值减候选值计算，正值表示候选模型误差更低。只有完整五折用于主要比较。')
 h.append('**训练预算** 首个开发组内，提高宽度并使用较长训练预算和早停，普通 GINE 从 15.652 降至 14.288，完整 RSGT 从 15.730 降至 15.003。原 RF 为 13.503。训练不足可以解释部分差距，仍不足以判断加大模型是否能稳定追平 RF。')
 dev=csv('development_metrics')
 for a,b,n in [('Y1','Y0','训练增强'),('Y2','Y1','测试多视图')]:
  q=dev[dev.model==a].set_index('bank');ref=dev[dev.model==b].set_index('bank')
  if 1 in q.index and 1 in ref.index:
   h.append(f'**{n}** 首个开发组同一批 740 条记录，{a} 的 MAE 为 {q.loc[1].MAE:.3f}，{b} 为 {ref.loc[1].MAE:.3f}。仅作工程诊断。')
 z=csv('ablation_metrics')
 for a,b,n in [('G1','G0','图网络增加注意力'),('G1','G-FFN','等参数注意力对照'),('F4','F2','图表示加入指纹网络'),('F5','F-FFN','指纹融合中的注意力'),('F4','RF','指纹与图联合模型对原 RF')]:
  r=z[(z.model==a)&(z.reference==b)]
  if len(r):
   h.append(f'**{n}** 在已配对的 {len(r)} 个开发组，{a} 相对 {b} 的平均 MAE 改善为 {r.gain.mean():+.3f}，其中 {sum(r.gain>0)} 组改善。开发组结果只用于判断是否继续。')
 gate=csv('decisions')
 if gate[gate.stage=='P4 guided'].status.iloc[0]=='stop':
  h.append('**停止引导注意力扩展。** 普通注意力未达到至少三个开发组同时优于无注意力和等参数前馈对照各 0.2 个百分点的门槛。保留原对照，暂不投入 G2、G3 或 F6。该结果未检验引导本身的效果。')
 h.append('**第二、三章衔接** 已逐位核对全部 4627 条反应的 3072 维结构指纹。原 RF 与本轮指纹分支的差异位数为零。固定角色分槽不等同于学习角色。现有对照未独立证明学习角色、位点、三维或量化机制的下游增量，暂不据此改变正式论文结论。')
 return '\n\n'.join(h)
def html(dest):
 from markdown_it import MarkdownIt
 md=MarkdownIt('commonmark',{'html':False}).enable('table')
 sections=['REPORT.md','historical_audit.md','literature_reproduction_audit.md']
 s='\n\n'.join((H/name).read_text(encoding='utf8') for name in sections)
 s=re.sub(r'(?<!!)\[([^\]]+)\]\([^)]*\)',r'\1',s)
 body=md.render(s)
 for name in re.findall(r'<img src="([^"]+)"',body):
  assert name in ['dropout_cpu.png','intervals.png','external.png','selection.png','capacity_curves.png','attention.png','complement.png']
  body=body.replace('src="'+name+'"','src="data:image/png;base64,'+base64.b64encode((H/name).read_bytes()).decode()+'"')
 css="""body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#253949;margin:3rem auto;max-width:1050px;padding:0 4%}h1{font-size:1.65rem;border-bottom:3px solid #156779;padding-bottom:.5rem}h2,h3,strong{color:#076474}h2{font-size:1.26rem;margin:2em 0 .8em}table{border-collapse:collapse;width:100%;font:14px/1.65 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}td,th{padding:.35em .5em;border-bottom:1px solid #d8e4e6;text-align:right}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f1f6f8}th{background:#1b5366;color:white}img{max-width:100%}tr,img{break-inside:avoid}h1,h2,h3{break-after:avoid}p{overflow-wrap:anywhere}@media print{body{font-size:11pt;margin:0;padding:0}table{font-size:8pt}img{max-height:70vh}}"""
 Path(dest).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Suzuki1 第四章实验进度</title><style>'+css+'</style><body>'+body+'</body></html>',encoding='utf8')
if __name__=='__main__':
 import sys
 html(sys.argv[1])
