"""Attach development-only comparisons. No test access, no tuning."""
from matched_dev import run,repeated,H,pd,table
def report():
 df=run()
 fix,count=repeated()
 x=pd.read_csv(H/'development_fixed_four.csv')
 assert len(x)==32 and (x.fixed_n==74).all() and count.max()==2
 a=x.groupby('model').agg({'MAE':'mean','hits':'sum','fixed_MAE':'mean','fixed_over10':'mean','fixed_under10':'mean','misses':'sum'})
 assert (a.misses==100).all()
 m=fix['Morgan-MLP']
 assert (m<fix.RF).sum()==3 and (m<fix['RSAY F2']).sum()==1
 a['better']=(fix.lt(fix.RF,axis=0)).sum().astype(str)
 a=a.drop(columns='misses').reset_index()
 a.columns=['模型','全组 MAE','命中 / 296','固定名单 MAE','高估 >10','低估 >10','估值优于 RF 的组数']
 for n in ['高估 >10','低估 >10']:a[n]=a[n].map(lambda v:f'{100*v:.1f}%')
 a.loc[a['模型']=='RF','估值优于 RF 的组数']='—'
 return '\n\n'.join(['## 同一开发组上的文献模型与自主模型',
 '产物骨架第一折的第一验证组共有 740 条记录，其中 186 条产率达到 80%。各模型分别按点预测选前 74 条，计算命中数和平均精确率（AP）。最后一列固定 RF 的 74 条候选，保留其中 22 条未达标记录。GNAN 此组仅取回汇总，无法重算固定名单误差。',table(df),
 'Y0、Y1 和 Y2 分别是原始序列、训练增强和训练增强加测试多视图。与同组历史 RSGT 相比，GNAN 的 MAE 低 1.395，Y1 高 0.617。Y1 的预测几乎为常数，微小数值差异就可能改变排序。该结果只描述本次迁移配置。CPU 失活率诊断使用未增强序列。',
 '## 改善候选估值是否也会增加高产率命中',
 '在首个骨架开发池内复核四个分组，每组 740 条、独立选择 74 条。固定估值名单共 296 条，其中 100 条实际未达标。各组样本量相同，表中误差和风险率为四组平均。高估和低估分别指预测高于或低于真实值超过 10 个产率百分点。M3 与 M4 分别为历史 GINE 和 RSGT。',table(a),
 '纯 Morgan 网络在四组中有三组的固定名单 MAE 低于 RF，平均降低 0.358 个百分点。但其严重高估率由 RF 的 12.8% 升至 18.9%，独立筛选也少命中 6 条。普通动态融合 RSAY F2 的固定名单 MAE 为 8.865，优于纯 Morgan 网络的 9.131。由此不能将单一误差改善解释为整体筛选能力提升。',
 '纯 Morgan 网络和 Morgan 加图网络各有 2/4 组同时满足相对 RF 和 GNAN 落后不超过 0.3 个百分点的条件，其他五种配置各为 1/4。没有配置达到至少三组的扩展要求。第一组中 GNAN 相对历史 RSGT 的优势在骨架五折中缩小，说明单组结果不适合决定论文结论。四组内的早停与估值共享验证数据，所有新增比较均为探索性诊断。'])
if __name__=='__main__':
 p=H/'REPORT.md';s=p.read_text(encoding='utf8')
 t=report()
 if '## 同一开发组上的文献模型与自主模型' in s:
  s=s.split('## 同一开发组上的文献模型与自主模型')[0]+'## 研究决策'+s.split('## 研究决策')[-1]
 assert s.count('## 研究决策')==1
 p.write_text(s.replace('## 研究决策',t+'\n\n## 研究决策'),encoding='utf8')

