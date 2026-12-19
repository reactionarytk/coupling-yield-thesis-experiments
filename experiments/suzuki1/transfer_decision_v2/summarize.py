from pathlib import Path
import os,csv
D=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader((D/(f+'.csv')).open(encoding='utf-8-sig')))
data,alarms,ranks,paired=[read(f) for f in ('performance','alarms','selection','paired')]
labels={'recipe':'条件组合','product_scaffold':'产物骨架','boryl_unseen':'含硼侧','leaving_unseen':'离去侧','block':'相邻块','random':'随机'}
def val(p,k,m='mae',s='all'):
    return float(next(z for z in data if z['protocol']==p and z['model']==k and z['subset']==s)[m])
def risk(p,k,m):
    return float(next(z for z in alarms if z['protocol']==p and z['model']==k)[m])
def top(p,k,m='hits',rate=.10):
    return float(next(z for z in ranks if z['protocol']==p and z['model']==k and float(z['rate'])==rate)[m])
def pair(p,r,k,m='mae_reduction'):
    return next(z for z in paired if z['protocol']==p and z['reference']==r and z['method']==k and z['metric']==m)
def diff(x,dec=3):
    g,l,u=[float(x[k]) for k in ('gain','low','high')]
    return f'{g:+.{dec}f} [{l:.{dec}f}, {u:.{dec}f}]'
def table(header,func):
    return '\n'.join([header,'|'+'---|'*(header.count('|')-1)]+['|'+lab+'|'+'|'.join(map(str,func(p)))+'|' for p,lab in labels.items()])
def effects():
    return [pair('recipe',r,k,m) for r,k,m in [('Kadd','K','mae_reduction'),('ST','adaptive','mae_reduction'),('Abbad','Afbad','recall_gain_pp'),('STprob','Afhi','extra_hits')]]
def report():
    raw=['联合 K 相对匹配加法，降低 MAE','自适应校正相对原 ST，降低 MAE','扩展预警相对基础预警，提升召回百分点','校准概率相对原 ST 概率，增加命中条数']
    s='''# Suzuki1　迁移、严重误差预警与高产选择

2026 年 12 月 19 日　开发期冻结验证

[方法和复现](README.md) · [事先冻结的协议](protocol.json) · [参数及预测锁定](lock.json) · [独立复算](checks.json) · [评价散列](verification.json)

沿用上轮经反应净变换复核的 4,613 条主语料，含硼及离去侧留出各 4,609 条。固定原记录和分组，在六种五折留出下拟合。120 个内层验证折只为误差修正供给折外预测。独立校准池确定预警及筛选概率，测试池只评分。未删除未达标记录。相邻块是行序与骨架或条件连续性代理，不代表文献独立。

## 条件组合未见的预设检验

差值按改进方向定义，正值有利于后者。区间为折内按组配对重抽样 3,000 次的百分位区间，条件于本次拟合。原始区间与四项比较调整后的经验尾概率分别展示。没有用测试表现改写主比较。

|问题|改善 [95% 区间]|Holm 近似尾概率|
|---|---|---|
'''
    for i,x in enumerate(effects()):
        assert int(x['primary'])==1
        s+=f"|{raw[i]}|{diff(x,3 if i<2 else 2)}|{float(x['holm']):.4f}|\n"
    s+='\n## 结构与条件迁移\n\n下表均为合并折外 MAE。Kadd 保留两侧匹配及条件内部的配对，将结构与条件的乘积替换为均值。Klinear 仅消除条件分量两两相乘的新增信息。最后两列在 K 的基础上学习校正。\n\n'
    s+=table('|留出|RF|原 ST|Kadd|Klinear|联合 K|通用校正|自适应|',lambda p:[f'{val(p,k):.3f}' for k in ['RF','ST','Kadd','Klinear','K','generic','adaptive']])
    s+='\n\n'+table('|留出|Kadd 至 K|Klinear 至 K|通用至自适应|ST 至自适应|',lambda p:[diff(pair(p,a,b)) for a,b in [('Kadd','K'),('Klinear','K'),('generic','adaptive'),('ST','adaptive')]])
    s+='\n\n双重压力分析保持原折，仅统计结构或分块留出中也没有相同历史条件组合的记录。不同亚组的难度可能不同，不能作因果推断。\n\n'
    s+=table('|留出|新组合记录|ST|自适应|联合相对加法|',lambda p:[int(val(p,'K','n','novel')),f"{val(p,'ST','mae','novel'):.3f}",f"{val(p,'adaptive','mae','novel'):.3f}",diff(pair(p,'Kadd','K','novel_mae_reduction' if p!='recipe' else 'mae_reduction'))])
    s+='\n\n## 预测可靠性\n\n在同一自适应估值器上比较两种预警。严重指绝对误差超过 20 个百分点。优先复核风险最高的 20%，理想随机参照期望约为 20%。最后一列只代表保留记录。原 ST 自身的对应对照另见 alarms.csv。\n\n'
    s+=table('|留出|复核数|检出 / 严重|基础召回|扩展召回|召回增量百分点|扩展后保留 MAE|',lambda p:[int(risk(p,'Afbad','flag')),str(int(risk(p,'Afbad','caught')))+' / '+str(int(risk(p,'Afbad','bad'))),f"{risk(p,'Abbad','recall'):.1%}",f"{risk(p,'Afbad','recall'):.1%}",diff(pair(p,'Abbad','Afbad','recall_gain_pp'),2),f"{risk(p,'Afbad','kept_mae'):.3f}"])
    s+='\n\n## 有限预算\n\n每折选前 10%，下列为五折总命中数。实测产率达到 80% 计入命中，低于 50% 另记低产。双阈值排序按达标概率减去半倍的低产概率，仅作代价偏好的示例。列内括号为低产误选数。\n\n'
    s+=table('|留出|名额|RF|RF 分类|原 ST 概率|ST 同校准|K 原概率|自适应基础|自适应扩展|双阈值|',lambda p:[int(top(p,'RF','quota'))]+['%d (%d)'%(top(p,k),top(p,k,'low')) for k in ['RF','RFcls','STprob','Sfhi','Kprob','Abhi','Afhi','Afutil']])
    s+='\n\n'+table('|留出|原 ST 至自适应命中变化|同校准 ST 至自适应|自适应至双阈值命中变化|双阈值避免低产数|',lambda p:[diff(pair(p,a,b,c),1) for a,b,c in [('STprob','Afhi','extra_hits'),('Sfhi','Afhi','extra_hits'),('Afhi','Afutil','extra_hits'),('Afhi','Afutil','avoided_low')]])
    s+='\n\n固定 RF 名单比较估值误差，不因未达标改变名单。排序和估值回答不同问题。\n\n'
    s+=table('|留出|RF|ST|自适应|RF 至自适应改善|',lambda p:[f"{val(p,k,'fixed_mae'):.3f}" for k in ['RF','ST','adaptive']]+[diff(pair(p,'RF','adaptive','fixed_mae_reduction'))])
    s+='\n\n[回归结果](performance.csv) · [逐折结果](folds.csv) · [误差预警](alarms.csv) · [5%、10%、20% 筛选](selection.csv) · [配对统计](paired.csv)\n'
    return s+'\n'+(D/'INTERPRETATION.md').read_text(encoding='utf8')+'\n'
if __name__=='__main__':
    (D/'REPORT.md').write_text(report(),encoding='utf8')
