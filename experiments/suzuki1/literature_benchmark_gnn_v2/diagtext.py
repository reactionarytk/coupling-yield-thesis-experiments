# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd
def report(home,table):
 if not (home/'yield_diagnostics.csv').exists():return []
 diag=pd.read_csv(home/'yield_diagnostics.csv').set_index('model')
 if 'Y1' not in diag.index:return []
 d=diag.loc['Y1']
 h=['## 文本模型为何需要单列诊断',
    f'作者脚本中的隐藏层失活率为 0.7987，预训练配置为 0.1。首个开发组的 740 条反应经截断和分词后仍有 {int(d.unique_token_sequences)} 个不同序列。真实产率标准差为 {d.target_sd:.3f}，增强模型预测标准差仅 {d.pred_sd:.4f}。使用相同权重全精度推断时为 {d.fp32_sd:.4f}。预测几乎没有区分度，不能将这次适配的表现视为模型能力上限。']
 if 'Y0-D' in diag.index:
  q=diag.loc['Y0-D'];r=diag.loc['Y0']
  h.append(f'在未增强版上只将隐藏层失活率调整到 0.1，其他设置不变。第 10 轮验证 MAE 从 {r.MAE:.3f} 变为 {q.MAE:.3f}，预测标准差从 {r.pred_sd:.3f} 变为 {q.pred_sd:.3f}。这是观察到开发组预测集中后追加的诊断。它没有检验低失活率下的增强效果，也没有改变正式 Y0、Y1、Y2 的配置。')
  dy=diag.reset_index()[['model','MAE','RMSE','R2','pred_sd','hits','K']]
  dy.columns=['开发诊断','MAE','RMSE','R²','预测标准差','达标命中','预算']
  h.append(table(dy))
 return h
