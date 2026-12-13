"""Final development readout. Always use both fixed epoch-10 checkpoints. No model selection."""
from score import *
from text_coverage import analyze_coverage
from refresh import table
import brief,sys
def effects():
 x=pd.read_csv(H/'paired_bootstrap.csv')
 x=x[(x.scope=='outer')&(x.reference=='RF')&(x.arm=='F2')]
 data=[]
 for k,nm in [('product_scaffold','产物骨架'),('boryl_unseen','含硼底物未见'),('leaving_unseen','离去侧未见')]:
  v=x[x.protocol==k].set_index('metric')
  assert len(v)==7 and (v.repeats==3000).all()
  def fmt(metric,d=3):
   z=v.loc[metric];return f'{z.gain+0:.{d}f} [{z.low:.{d}f}, {z.high:.{d}f}]'
  data.append([nm,fmt('MAE'),fmt('hits',0),fmt('RF_fixed_MAE')])
 return table(pd.DataFrame(data,columns=['留出方向','全体 MAE 降低','命中数增加','固定名单 MAE 降低']))
def finalize():
 z=pd.read_csv(H/'dropout_cpu_comparison.csv').set_index('model')
 a,b=z.loc['Y0-CPU'],z.loc['Y0-D-CPU']
 assert a.epochs==b.epochs==10 and a.n==b.n==740 and a.dropout==.7987 and b.dropout==.1
 s=analyze_coverage()
 summary=f'在同一批 740 条开发记录上，未增强序列的隐藏层失活率从 0.7987 调到 0.1 后，预测标准差从 {a.pred_sd:.3f} 变为 {b.pred_sd:.3f}。第 10 轮验证 MAE 从 {a.MAE:.3f} 降至 {b.MAE:.3f}，前 74 条命中从 {int(a.hits)} 条变为 {int(b.hits)} 条。低失活率版本的训练 MAE 到末轮降至 {b.train_MAE:.3f}，验证 MAE 却从第 2 轮的 14.393 回升至 {b.MAE:.3f}，出现过拟合迹象。'
 summary+=' 该对照支持失活率会影响本次未增强模型的区分度。增强版未做同样的成对实验，不能直接断定其退化原因。'
 start='## 第四章最值得保留的结果'
 lead='\n\n'.join([start,'在相同的原 RF 入选名单上，以普通动态融合 RSAY F2 重新估值，三个方向的 MAE 均降低。独立排序时，三个方向的命中数差异区间均含零。估值改善和筛选命中需要分别叙述。',effects(),'数值为相对原 RF 的变化及 95% 配对区间。每折按结构组重抽样 3,000 次。命中按各自点预测重新排序，估值固定原 RF 名单。三种留出共享数据，这些比较属于开发期辅助证据。','在产物骨架留出中，原 RF 选出 462 条，其中 139 条未达到 80%。按这份完整名单估值，GNAN、原 RF、RSAY F2、完整 RSAY F4 的 MAE 分别为 11.315、9.637、8.800、8.782。F2 相对 GNAN 降低 2.515 个百分点，配对区间为 [1.558, 3.593]。F4 相对 F2 的数值差只有 0.018，现有证据不足以将估值改善归因于角色或位点门控。','建议第四章围绕两个可检验的问题组织实验。先比较未见结构下的全体预测和有限预算筛选，再研究固定候选后如何利用全局分布与相似反应信息降低估值误差。保留原 RF、固定融合和普通动态融合作为强对照。历史 SCAY 研究未证明自适应校正稳定超过候选中位数校正。继续扩展前应优先完成文本模型外层复核，并用独立新增反应检验估值收益。'])
 p=H/'REPORT.md';t=p.read_text(encoding='utf8')
 assert '## 同一开发组' in t and '## 相同 CPU' in t
 if start in t:t=t.split(start)[0]+'## 当前能回答的问题'+t.split('## 当前能回答的问题')[-1]
 t=t.replace('含硼方向的单折为此前 Windows 归档汇总，本阶段未能在云端恢复其逐条预测，仅列作历史进度。设备间不合并结果。\n\n','')
 t=t.replace('## 当前能回答的问题',lead+'\n\n## 当前能回答的问题')
 t=t.replace('相对 原 RF','相对原 RF').replace('相对 历史 RSGT','相对历史 RSGT').replace('相对 XGBoost','相对 XGBoost')
 t=t.replace('## 文献模型与同记录对照','## 文献模型与同记录对照\n\n含硼方向的单折为此前 Windows 归档汇总，未能在云端恢复其逐条预测，仅列作历史进度。设备间不合并结果。')
 t=t.replace('![开发组曲线](dropout_cpu.png)','![开发组曲线](dropout_cpu.png)\n\n'+summary+'\n\n'+s)
 t=t.replace('全文 MAE 改善','下文 MAE 改善')
 t=t.replace('## 研究决策','## 尚未完成的对照\n\n目前的 CPU 环境无法在本阶段完成全套迁移训练。YieldBERT-DA 仍缺三种留出的完整外层结果，不能给出其相对 GNAN、RF 和 RSGT 的正式配对区间。GNAN 的另两种底物留出也未完成五折。增大容量的 GINE 和 RSGT 仅做首组诊断，未形成外层评价。现有条件编码和数据来源存在差异，未独立验证条件调制和预训练本身的效果。历史多种子性能不能替代本轮单种子的稳定性检验。\n\n## 研究决策')
 t=t.replace('本表只读取完整检查点。','仅报告已完成的评估，部分历史项目沿用已核对的汇总。').replace('其中 0 条截断后没有保留目标产物的词元','这些序列在截断后均保留了至少一部分目标产物词元').replace('各模型分别按点预测选前 74 条，计算命中数和平均精确率（AP）。','各模型分别按点预测选前 74 条计算命中数，平均精确率（AP）使用全部 740 条的排序。').replace('|Y0-CPU|0.799|','|Y0-CPU|0.7987|')
 t=t.replace('## 当前决策','## 开发阶段的继续与停止记录')
 t=t.replace('未能在云端恢复其逐条预测','本阶段未能在云端恢复其逐条预测')
 t=t.replace('在产物骨架留出中，原 RF','历史 RSAY 用分位数随机森林估计全局产率分布，用相似反应的实测产率构建局部分布。F1 采用固定权重，F2 根据通用支持信息和分布特征动态分配权重，F4 再加入角色与位点支持。三者共享局部检索专家。\n\n在产物骨架留出中，原 RF')
 p.write_text(t,encoding='utf8')
 d=pd.read_csv(H/'decisions.csv')
 d=d[~d.stage.isin(['CPU dropout','P4/P5 expansion'])]
 d.loc[len(d)]=['CPU dropout','diagnostic_complete','1 bank, unaugmented FP32 only. No retuning of Y1 or replacement of epoch 10.']
 d.loc[len(d)]=['P4/P5 expansion','stop','0/7 models met the within-0.3 requirement in at least 3/4 matched banks vs RF and GNAN. Y1 outer results outstanding.']
 d.to_csv(H/'decisions.csv',index=False)
 brief.html(sys.argv[1])
if __name__=='__main__':finalize()

