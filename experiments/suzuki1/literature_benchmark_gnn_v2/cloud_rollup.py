"""Complement the recovered report; no recalibration or model selection here."""
from score import *
from archive import filehash
from paired_eval import analyze
from pathlib import Path
import sys,json,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from refresh import table
import brief
import platform
def loadmetrics(n):return pd.read_csv(H/(n+'.csv'))
def checkpts():
 rows=[];curves=[]
 a,b=plans['product_scaffold_1'][4][0]
 from yield_input import B
 for arm,spec,drop,meth in [('Y0-CPU','Ycontrol_cpu',.7987,'control_cpu.py'),('Y0-D-CPU','Yprobe_cpu',.1,'dropout_cpu.py')]:
  p=D/spec/'Y0_product_scaffold_1_1.pt'
  if not p.exists():continue
  z=ck(p);cf=z['augment']
  assert cf['dropout']==drop and cf['code_sha']==digest(H/meth)
  assert z['signature']==sha([digest(H/'yield_train.py'),digest(H/'yield_input.py'),cf,ids[a].tolist(),ids[b].tolist(),digest(B/'pytorch_model.bin')])
  assert np.array_equal(z['idx'],b)
  for v in z['hist']:curves.append(dict(model=arm,hidden_dropout=drop,**v))
  if not z['done']:continue
  assert len(z['hist'])==10
  r=z['pred'];assert np.isfinite(r).all()
  rows.append(dict(model=arm,scope='development',bank=1,dropout=drop,arithmetic='fp32',epochs=10,pred_sd=r.std(),target_sd=y[b].std(),train_MAE=z['hist'][-1]['train'],**metrics(r,y[b]),**screen(r,y[b],top(r,ids[b],.1))))
 if len(rows)!=2:return []
 put('dropout_cpu_comparison',rows);put('dropout_cpu_curves',curves)
 fig,axs=plt.subplots(1,2,figsize=(9.6,3.5),sharey=True)
 for ax,q in zip(axs,rows):
  t=pd.DataFrame([v for v in curves if v['model']==q['model']])
  ax.plot(t.epoch,t.train,'--',c='#176880',label='Training')
  ax.plot(t.epoch,t.val,'o-',ms=3.5,c='#b44f28',label='Validation')
  ax.set_title('Hidden dropout = '+str(q['dropout']));ax.set_xlabel('Epoch');ax.grid(axis='y',alpha=.15);ax.legend(frameon=False)
 axs[0].set_ylabel('MAE (yield points)')
 fig.tight_layout();fig.savefig(H/'dropout_cpu.png',dpi=150);plt.close(fig)
 m=pd.DataFrame(rows)[['model','dropout','train_MAE','MAE','RMSE','R2','pred_sd','hits']]
 m.columns=['未增强模型','失活率','训练 MAE','验证 MAE','RMSE','R²','预测标准差','命中 / 74']
 return ['## 相同 CPU 和 FP32 下的失活率诊断',
  '仅用首个骨架开发池的第一验证组。两次拟合固定 2220 条训练记录、740 条验证记录、同一预训练权重、种子 524 和第 10 轮。改变隐藏层失活率时分类头继承其设置，注意力概率失活率不变。表中的训练误差来自训练时的在线批次。',
  table(m),'![开发组曲线](dropout_cpu.png)',
  '预先锁定的比较使用末轮。不能按曲线中较好的轮次代替末轮，也不能用未增强版对照证明数据增强有效。']
def transfer():
 pieces=[];frames=list(gather());scored=[];statistics=[]
 for direction,heading in [('boryl_unseen','含硼底物未见'),('leaving_unseen','离去侧底物未见')]:
  valid=[]
  for key,b,grp,pp in frames:
   if not key.startswith(direction):continue
   path=D/'cpuN0'/('N0_'+key+'_0.pt')
   if not path.exists():continue
   z=ck(path)
   if not z['done']:continue
   a,_,be,g,bank=plans[key];assert np.array_equal(z['idx'],be)
   es=[]
   for j,(tr,va) in enumerate([*bank,(a,be)],start=1):
    q=ck(path.with_name('N0_'+key+'_'+str(j%5)+'.pt'))
    assert np.array_equal(q['idx'],va) and q['done']
    ep=500 if j<5 else int(np.median(es)+.5)
    assert q['sig']==sha([digest(H/'protocol.json'),digest(H/'gn.py'),digest(H/'cpu_gnan.py'),digest(H/'gn_lowmem.py'),ids[tr].tolist(),ids[va].tolist(),ep])
    if j<5:es.append(q['ep'])
    else:assert ep==len(q['hist'])
   line={m:pp[m] for m in ('RF','XGB','M4','F2')};line['N0']=z['pred']
   valid.append((key,b,grp,line))
  if not valid:continue
  sel=np.concatenate([top(d['RF'],ids[b],.1) for k,b,g,d in valid]);t=y[np.concatenate([v[1] for v in valid])]
  for arm in valid[0][-1]:
   point=np.concatenate([d[arm] for k,b,g,d in valid]);mask=np.concatenate([top(d[arm],ids[b],.1) for k,b,g,d in valid])
   scored.append(dict(protocol=direction,folds=len(valid),model=arm,**metrics(point,t),**screen(point,t,mask),fixed_MAE=np.abs(point[sel]-t[sel]).mean(),fixed_misses=int((t[sel]<80).sum())))
  statistics.extend([r for r in analyze(valid,direction,scope='partial' if len(valid)<5 else 'outer') if r['arm']=='N0'])
  q=pd.DataFrame([r for r in scored if r['protocol']==direction])[['model','n','MAE','RMSE','R2','hits','K','fixed_MAE']]
  q.columns=['模型','样本量','MAE','RMSE','R²','命中','名额','固定名单 MAE']
  pieces.extend([f'## {heading}  ·  {len(valid)}/5 折','只使用已在云端完整核查的测试折。CPU 版延用原参数，在各折开发组内独立早停。设备更换会改变随机数和数值轨迹。未满五折时不能据此下全方向结论。',table(q)])
 put('transfer_cpu',scored);put('transfer_intervals',statistics)
 return pieces
def main():
 verify()
 notes=['## 云端恢复及证据范围','从 Windows 阶段归档恢复五个骨架测试折，逐条核对记录编号、分组和训练签名。重新计算 GNAN 与 RF、XGBoost、历史 RSGT 及 RSAY F2 的 28 项配对结果，区间及点估计与原汇总最大绝对差小于 10⁻¹²。','四组精简模型共 28 项，26 项沿用原汇总，第二组 F5 与 F-FFN 用原参数在云端补跑。第二组 F5 在历史 Windows 日志中为 15.339，本次复跑为 15.402，两次结果均保留。下文决策采用可完整恢复的云端记录。','增强版原始检查点只收到三个分包中的前两个。校验 768 个完整条目后，恢复了全部 740 条开发预测及多视图预测，但只能取回 201 个权重张量中的 178 个。不能依靠这两段还原训练。']
 notes+=checkpts()
 if 'transfer' in sys.argv:notes+=transfer()
 notes+=['## 研究决策','当前四组中，纯 Morgan 网络的平均 MAE 为 14.480。加入图表示后为 14.654，再加交叉注意力后为 14.733。对应等参数前馈对照为 14.779。注意力相对前馈的平均改善约 0.045 个百分点，只有一组改善。保留指纹基线，停止引导注意力和更重的局部、三维模块扩展。','角色分槽、分子表示、条件覆盖和计算设置同时影响模型间差距。未经独立消融，不能将收益归于第二章或第三章。高产率识别与固定候选估值继续分开评价。尚无证据表明本轮自主架构在结构外推中稳定超过 RF。']
 f=H/'REPORT.md';prefix=f.read_text(encoding='utf8').split('## 云端恢复及证据范围')[0].rstrip()
 f.write_text(prefix+'\n\n'+'\n\n'.join(notes)+'\n',encoding='utf8')
if __name__=='__main__':main()

