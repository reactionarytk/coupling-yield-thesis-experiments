# -*- coding: utf-8 -*-
"""Aggregate only completed checkpoints and clearly separate partial protocols from full ones."""
from score import *
from archive import filehash
import itertools,subprocess
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as pl
from matplotlib import font_manager
if any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist):mpl.rcParams['font.family']='Microsoft YaHei'
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':9,'axes.edgecolor':'#a2afb7','axes.labelcolor':'#24374c','text.color':'#19374b'})
palette=['#116a7b','#ae4a21','#4057a1','#c8830d','#7d427e','#459579','#343c4d','#a64a67','#176cb0','#866152']
protocols=dict(product_scaffold='产物骨架留出',boryl_unseen='含硼底物未见',leaving_unseen='离去侧未见')
labels={'M3':'GINE v1','M4':'RSGT v1','F1':'RSAY F1','F2':'RSAY F2','F4':'RSAY F4','N0':'GNAN','Y0':'BERT','Y1':'BERT-DA','Y2':'DA + TTA','RF':'RF','XGB':'XGB'}
def frame(n):return pd.read_csv(H/(n+'.csv'))
def table(d):
 def txt(v):return '—' if pd.isna(v) else f'{v:.3f}' if isinstance(v,float) else str(v)
 return '\n'.join(['|'+'|'.join(map(str,d.columns))+'|','|'+'|'.join(['---']*len(d.columns))+'|']+['|'+'|'.join(map(txt,r))+'|' for r in d.itertuples(index=False,name=None)])
def plot(name,f):
 f.tight_layout(pad=1.35);f.savefig(H/(name+'.png'),dpi=155,facecolor='white',bbox_inches='tight');pl.close(f)
def draw(d,col,name,title):
 f,axs=pl.subplots(1,3,figsize=(11,3.8),sharex=True)
 for ax,(p,desc) in zip(axs,protocols.items()):
  q=d[d.protocol==p].set_index('model')
  keys=[k for k in labels if k in q.index]
  v=q.loc[keys,col].to_numpy()*(100 if col=='precision' else 1)
  ax.barh([labels[k] for k in keys],v,color=['#c26333' if k in ['N0','Y1','Y0','Y2'] else '#216880' for k in keys],height=.62)
  for i,t in enumerate(v):ax.text(t+.02*v.max(),i,f'{t:.2f}',va='center',fontsize=8)
  ax.invert_yaxis();ax.set_title(desc);ax.set_xlim(0,100 if col=='precision' else max(21,v.max()*1.25))
 f.suptitle(title+'   |   仅列各自五折齐全的结果',fontsize=12)
 plot(name,f)
def training():
 cap=frame('capacity_diagnostics');cv=frame('learning_curves')
 f,axs=pl.subplots(2,2,figsize=(9.8,6.6))
 for i,mode in enumerate(['M3','M4']):
  ax=axs[i,0];sub=cap[cap.model.str.contains(mode)]
  for l,w in enumerate(['32','128']):
   r=cv[cv.model==f'capacity_1_{mode}_{w}_100']
   for col,ty,lab in [('val','-','验证'),('train',':','训练')]:ax.plot(r.epoch,r[col],ty,color=palette[l],label=w+'维 '+lab)
  ax.legend(frameon=False,fontsize=8,ncol=2);ax.set(xlabel='训练轮次',ylabel='MAE（产率百分点）',title=('GINE' if not i else 'RSGT')+'  /  最多 100 轮')
  ax=axs[i,1];sub=sub.set_index('model').loc[[f'capacity_1_{mode}_{q}' for q in ['32_16','32_100','128_16','128_100']]]
  for l,(col,desc) in enumerate([('train_last','末轮训练'),('last_MAE','末轮验证'),('MAE','报告验证')]):
   ax.plot(['T0','T1','T2','T3'],sub[col],marker='o',label=desc,color=palette[l])
  ax.legend(frameon=False,fontsize=8,ncol=3);ax.set(title='固定 16 轮与早停对照',ylabel='MAE（产率百分点）',ylim=(8,19));ax.grid(axis='y',alpha=.2)
 f.suptitle('开发组 1   |   同一批 740 条验证反应，早停使用本组标签',fontsize=12)
 plot('capacity_curves',f)
def contrasts():
 dev=frame('development_metrics');entries=[]
 for j,part in dev.groupby('bank'):
  m={k.replace(f'small_{j}_',''):v for k,v in zip(part.model,part.MAE)}
  for a,b in [('G1','G0'),('G1','G-FFN'),('F4','F2'),('F4','G0'),('F5','F4'),('F5','F-FFN'),('F4','RF'),('F4','N0'),('F5','RF'),('F5','N0')]:
   if a in m and b in m:entries.append(dict(bank=j,scope='development',model=a,reference=b,MAE=m[a],baseline=m[b],gain=m[b]-m[a]))
 put('ablation_metrics',entries)
 a=pd.DataFrame(entries)
 for group,name,desc in [(['G1','F5'],'attention','原子级交叉注意力'),(['F4'],'complement','Morgan 与图表示的互补性')]:
  sub=a[a.model.isin(group)]
  if sub.empty:continue
  f,ax=pl.subplots(figsize=(8,3.5))
  for j,r in sub.groupby('bank'):
   ax.scatter(r.gain,r.model+' vs '+r.reference,color=palette[int(j)-1],label='开发组 '+str(j),s=58)
  ax.axvline(0,color='#273640',lw=1);ax.grid(axis='x',alpha=.23);ax.set(xlabel='参照 MAE 减候选 MAE（百分点，正值为改善）',title=desc+'  |  仅显示已完成配对')
  ax.legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=4,frameon=False);ax.margins(.14,.21);plot(name,f)
 rows=[]
 def decision(step,state,detail):rows.append(dict(stage=step,status=state,reason=detail))
 decision('P3','pilot_complete','8/8 capacity settings, scaffold_1 inner 1 only')
 n=a[(a.model=='G1')&a.reference.isin(['G0','G-FFN'])].groupby('bank').gain.agg(['min','count'])
 n=n[n['count']==2];win=int((n['min']>=.2).sum())
 results=a[(a.model=='G1')&a.reference.isin(['G0','G-FFN'])]
 impossible=int(results[results.gain<.2].bank.nunique())
 decision('P4 guided','stop' if impossible>1 else 'pending' if len(n)<4 else ('eligible' if win>=3 else 'stop'),f'{win}/{len(n)} paired successes vs both; {impossible} banks already failed at least one threshold, require 3/4')
 for name in ['F2','G0','G1','F4','F5']:
  z=dev[dev.model.str.endswith('_'+name)]
  decision('P4/P5 '+name,'complete' if len(z)==4 else 'pending',str(len(z))+'/4 completed banks')
 decision('P6','not_run','Literature and development evidence incomplete. No transfer, FiLM or hyperparameter choice from tests.')
 decision('P7/P8 new mechanisms','not_run','Requires competitive development results. No guided attention, 3D or site expansion yet.')
 put('decisions',rows)
 return a
def checkpoint_summary():
 out=[]
 for p in sorted(D.glob('*.pt')):
  family=p.stem.split('_')[0]
  if family not in ['N0','Y0','Y1','capacity','small']:continue
  q=ck(p);h=q['hist']
  if not h:continue
  if family in ['N0','Y0','Y1']:
   k,j=p.stem[len(family)+1:].rsplit('_',1);j=int(j);a,_,b,_,bank=plans[k]
   if j:a,b=bank[j-1]
   assert np.array_equal(q['idx'],b)
   if family=='N0':
    e=500 if j else len(h) if q['done'] else None
    if e:assert q['sig']==sha([digest(H/'protocol.json'),digest(H/'gn.py'),ids[a].tolist(),ids[b].tolist(),e])
   else:
    assert q['signature']==sha([digest(H/'yield_train.py'),digest(H/'yield_input.py'),read(H/'yield_protocol.json'),ids[a].tolist(),ids[b].tolist(),digest(D/'rxnfp/models/transformers/bert_pretrained/pytorch_model.bin')])
  out.append(dict(run=p.stem,epochs=len(h),complete=q['done'],params=q['n_params'],timed_seconds=sum(v['seconds'] for v in h),signature=q.get('sig',q.get('signature')),bytes=p.stat().st_size))
 put('training_status',out)
def publish():
 verify();checkpoint_summary();training();a=contrasts()
 perf=frame('overall_metrics');app=frame('high_yield_metrics');app=app[app.budget==.1];fixed=frame('fixed_candidate_metrics')
 draw(perf,'MAE','external','全产率 MAE（产率百分点，越低越好）');draw(app,'precision','selection','各折前 10% 的达标比例（%，越高越好）')
 fold=frame('completed_fold_metrics');screen=frame('completed_fold_screening');val=frame('completed_fold_fixed')
 main=frame('paired_bootstrap');tmp=frame('partial_intervals')
 ci=main.copy() if tmp.empty else pd.concat([main,tmp],ignore_index=True)
 ci=ci[(ci.reference=='RF')&(ci.metric=='MAE')&ci.arm.isin(['M4','Y1','Y0','Y2','N0','F2'])]
 ci=ci.drop_duplicates(['protocol','arm','folds'])
 f,ax=pl.subplots(figsize=(9,.4*len(ci)+1.9))
 for i,u in enumerate(ci.itertuples()):
  col=palette[0 if u.folds==5 else 1];ax.plot([u.low,u.high],[i,i],lw=2,color=col);ax.scatter([u.gain],[i],color=col,s=32)
 ax.set_yticks(range(len(ci)),[protocols[u.protocol]+'   '+labels[u.arm]+f'   {u.folds}/5' for u in ci.itertuples()])
 ax.invert_yaxis();ax.axvline(0,color='#2f343d',lw=1);ax.set(xlabel='RF 的 MAE 减对应模型的 MAE（百分点）',title='结构组配对区间   |   3,000 次重抽样，橙色为未满五折');plot('intervals',f)

 summary=[]
 for (p,m),u in fold[fold.model==fold.comparator].groupby(['protocol','comparator']):
  same=fold[(fold.protocol==p)&(fold.comparator==m)]
  for name in [m,'RF','XGB','M3','M4','F2']:
   q=same[same.model==name]
   pick=screen[(screen.protocol==p)&(screen.comparator==m)&(screen.budget==.1)&(screen.model==name)]
   locked=val[(val.protocol==p)&(val.comparator==m)&(val.model==name)]
   if not len(q):continue
   assert set(q.fold)==set(pick.fold)==set(locked.fold)==set(u.fold)
   summary.append(dict(protocol=p,comparator=m,folds=len(q),n=int(q.n.sum()),model=name,MAE=np.average(q.MAE,weights=q.n),hits=int(pick.hits.sum()),K=int(pick.K.sum()),fixed_MAE=np.average(locked.MAE,weights=locked.n)))
 put('aligned_summary',summary)
 dev=frame('development_metrics')
 dev['method']=[s.split('_')[-1] if s.startswith('small_') else s for s in dev.model]
 dev=dev[~dev.model.str.startswith('capacity')]
 board=dev.pivot(index='method',columns='bank',values='MAE').reindex(['RF','XGB','M3','M4','N0','Y0','Y1','Y2','G0','G1','G-FFN','F2','F4','F5','F-FFN'])
 board['四组平均']=board.mean(axis=1,skipna=False);board.index.name='开发模型'
 result=perf.pivot(index='model',columns='protocol',values='MAE').reindex(columns=protocols).rename(columns=protocols,index=labels)
 result.index.name='外层模型'
 fmt=pd.DataFrame(summary).replace({'protocol':protocols,'model':labels,'comparator':labels})
 fmt.columns=['结构留出','配对模型','折数','记录数','模型','MAE','命中','预算','固定名单 MAE']
 z=ci[ci.arm.isin(['N0','Y0','Y1','Y2'])][['protocol','arm','folds','n','groups','gain','low','high']].replace({'protocol':protocols,'arm':labels})
 z.columns=['结构留出','模型','折数','记录数','结构组','MAE 改善','下限','上限']
 text=['# Suzuki1 第四章文献基准与图表示诊断',
 '本表只读取完整检查点。开发组、部分外层折、完整五折分别列示。数据曾多次用于研究开发，结果属于开发期证据。',
 '## 文献模型与同记录对照',
 table(fmt),
 '表中每个配对模型独立确定已完成的外层折。每折在本模型排序的前 10% 中计算命中，真实产率达到 80% 即达标。最后一列统一锁定原 RF 名单，保留全部未达标记录。以点预测排序，不将产率当作达标概率。MAE 均以产率百分点计。',
 '## 相对原 RF 的误差改善',
 table(z),
 '正值表示文献模型 MAE 较低。按折内结构组重抽样 3,000 次，区间反映固定预测的抽样波动，不包含重新训练波动。不满五折时仅作进度诊断。',
 '![配对区间](intervals.png)',
 '## 完整五折 MAE',
 table(result.reset_index()),
 '![结构留出](external.png)',
 '![高产率筛选](selection.png)',
 '## 首个骨架开发池内部四组',
 table(board.reset_index()),
 '开发表的 F2 为纯 Morgan-MLP，F4 为 Morgan 与图表示在网络内部拼接，F5 再加入原子级注意力。这里的编号与外层表中的历史 RSAY 模型分开。G-FFN 和 F-FFN 是等参数量前馈对照。横线代表尚无完整结果。早停使用验证组，不据此估计泛化置信区间。',
 '![学习曲线](capacity_curves.png)',
 '![注意力](attention.png)',
 '![特征互补](complement.png)',
 '## 当前决策',
 table(frame('decisions')),
 '开发组判断以相同记录的 ablation_metrics.csv 为准。只有 G1 相对两种参照在至少三个开发组均改善 0.2 个百分点，才进入引导注意力实验。0.3 个百分点仅作竞争力判断的资源分配依据。未运行的模块没有效果结论。',
 '## 数据及复现范围',
 '4684 条原始反应中，4627 条用于预测，高产率 1285 条，其中恰为 80% 的有 96 条。保留独立校正池，模型选择限于开发池。GNAN 与 Yield-BERT 使用可解析的催化剂及溶剂分子，未纳入 RF 所用的文本试剂或温度，因此跨模型差异包含条件信息覆盖差异。两个作者实现均作了 Suzuki1 适配。',
 '[容量及工程审计](historical_audit.md) · [文献适配](literature_reproduction_audit.md) · [复现说明](README.md) · [训练进度](training_status.csv)']
 from brief import summary
 import diagtext
 text.insert(2,summary())
 text.extend(diagtext.report(H,table))
 (H/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':publish()
