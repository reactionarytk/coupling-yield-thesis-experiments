from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
def markdown(df):
    names=list(df.columns);lines=['| '+' | '.join(names)+' |','|'+'|'.join(['---']*len(names))+'|']
    for values in df.itertuples(index=False,name=None):lines.append('| '+' | '.join(f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v) for v in values)+' |')
    return '\n'.join(lines)
def main():
    features=[json.loads(p.read_text(encoding='utf-8')) for p in (HERE/'geometry/features').glob('*.json')]
    a=pd.read_csv(HERE/'geometry/conformer_audit.csv');tasks=[r for p in (HERE/'geometry/conformers').rglob('manifest.json') if p.parent.name in ['20261017','20261029'] for r in json.loads(p.read_text(encoding='utf-8'))['conformers']]
    geometry=dict(n_components=len(features),n_searches=len(a),n_candidate_entries=len(tasks),n_new_xtb=sum(r['status']=='succeeded' for r in tasks),n_reused_xtb=sum(r['status']=='reused_geometrically_equivalent_old_input' for r in tasks),n_failed=sum(r['status']=='failed' for r in tasks),new_job_seconds_sum=float(sum(r.get('elapsed_seconds',0) for r in tasks if r['status']=='succeeded')),retained_mean=float(a.n_retained.mean()),n_components_with_multiple_in_primary=int((a[a.seed==20261017].n_retained>1).sum()),max_rotation_translation_error=float(a.rotation_error.max()),seed_difference_95=np.quantile([r['seed_mean_abs_difference'] for r in features],.95,axis=0).tolist(),temperature_difference_95=np.quantile([r['temperature_mean_abs_difference'] for r in features],.95,axis=0).tolist(),note='70 dataset component entries are 70 distinct source SMILES, not a claim of 70 disjoint Murcko scaffolds; reports use historical yield data, not fresh confirmation')
    dump(HERE/'geometry/quality_summary.json',geometry)
    available=all((HERE/'prediction'/ds/f).exists() for ds in ['perera','angello','aircp'] for f in ['complete.json','nested_complete.json'])
    if not available:print(json.dumps({'geometry':geometry,'prediction':'not all completed'},indent=2));return
    datasets={};nested=[];allchecks=[]
    for ds in ['perera','angello','aircp']:
        p=HERE/'prediction'/ds;s=pd.read_csv(p/'summary.csv');pool=pd.read_csv(p/'pooled_metrics.csv');e=pd.read_csv(p/'paired_effects.csv');n=pd.read_csv(p/'nested_choices.csv')
        tables=s.merge(pool[['model','scheme','arm','r2']],on=['model','scheme','arm']).rename(columns={'r2':'pooled_r2'})
        datasets[ds]=dict(summary=tables.to_dict('records'),effects=e.to_dict('records'),choices=n.to_dict('records'),cache_parity=json.loads((p/'cache_parity.json').read_text(encoding='utf-8')),completion=json.loads((p/'complete.json').read_text(encoding='utf-8')))
        nested.extend(dict(dataset=ds,**r) for r in n.to_dict('records'))
        for model,scheme in tables[['model','scheme']].drop_duplicates().itertuples(index=False,name=None):
            def val(arm):return float(tables[(tables.model==model)&(tables.scheme==scheme)&(tables.arm==arm)].mae_mean.iloc[0])
            effect=e[(e.model==model)&(e.scheme==scheme)&(e.arm=='G4')&(e.reference=='B')].iloc[0]
            allchecks.append(dict(dataset=ds,model=model,scheme=scheme,delta_G4_vs_B=val('G4')-val('B'),delta_G4_vs_G2=val('G4')-val('G2'),delta_G4_vs_G3=val('G4')-val('G3'),delta_G4_vs_newmin=val('G4')-val('G3_newmin'),delta_G4_vs_G6=val('G4')-val('G6'),delta_G5_vs_B=val('G5')-val('B'),random16_best=min(val(f'R16_{seed}') for seed in [11,23,37]),G4=val('G4'),B=val('B'),descriptive_high=float(effect.high),descriptive_low=float(effect.low),winning_units=int(effect.winning_units),n_units=int(effect.n_units)))
    checks=pd.DataFrame(allchecks);checks.to_csv(HERE/'adoption_checks.csv',index=False,encoding='utf-8-sig');nt=pd.DataFrame(nested);nt.groupby(['dataset','scheme','chosen']).size().reset_index(name='n').to_csv(HERE/'nested_choice_counts.csv',index=False,encoding='utf-8-sig')
    # A strong adoption claim requires both predictors and both role-group protocols
    # within at least one dataset to favor the primary block over cheap and literature
    # references. This is intentionally distinct from an isolated positive mean.
    structural=checks[checks.scheme.str.contains('leave_|group5_')]
    qualified=[]
    for ds,g in structural.groupby('dataset'):
        if len(g)>=4 and (g.delta_G4_vs_B<0).all() and (g.delta_G4_vs_G2<0).all() and (g.G4<g.random16_best).all():qualified.append(ds)
    expanded=json.loads((HERE/'expanded_search_audit.json').read_text(encoding='utf-8')) if (HERE/'expanded_search_audit.json').exists() else []
    evidence=dict(geometry=geometry,expanded_structure_only_audit=expanded,datasets=datasets,adoption_checks=allchecks,nested_counts=nt.chosen.value_counts().to_dict(),strong_primary_adoption_datasets=qualified,interpretation='any isolated positive remains a task-specific exploratory result; no breakthrough or general yield superiority follows from mean improvement')
    dump(HERE/'evidence_summary.json',evidence)
    # Robustness is a prediction comparison, not just small coordinate movement.
    robust=[]
    for ds in datasets:
        p=pd.read_csv(HERE/'prediction'/ds/'predictions.csv.gz',dtype={'fold':str})
        for (model,scheme),g in p.groupby(['model','scheme']):
            b=g[g.arm=='G4'].set_index(['fold','row_id'])
            for arm in ['G4_seed2','G4_warm','G7']:
                cur=g[g.arm==arm].set_index(['fold','row_id']).loc[b.index];diff=np.abs(cur.y_pred.to_numpy()-b.y_pred.to_numpy())
                robust.append(dict(dataset=ds,model=model,scheme=scheme,alternative=arm,mean_abs_prediction_change=float(diff.mean()),p95_prediction_change=float(np.quantile(diff,.95)),mae_change=float(np.abs(cur.y_pred-cur.y_true).mean()-np.abs(b.y_pred-b.y_true).mean())))
    pd.DataFrame(robust).to_csv(HERE/'prediction_robustness.csv',index=False,encoding='utf-8-sig')
    decision=dict(thesis_modified=False,reason='No stable benefit justifies replacing or promoting the new geometry candidate; honor the user condition to revise the thesis only after positive impact',strong_primary_adoption_datasets=qualified,original_thesis='00_当前论文/01_完整论文/黄程远_硕士学位论文完整版初稿_信息增量对照与量化融合验证版_20261017.docx',nested_counts=nt.chosen.value_counts().to_dict())
    dump(HERE/'adoption_decision.json',decision)
    lines=['# 第三章几何与构象补充实验结果和采用审查','',
    '本轮未发现足够稳定的正面预测收益，因此按“有正面影响后修改论文”的条件保留原论文，不将新增多构象方案提升为主输入或创新性突破。完成了方法自审、文献对照、构象和位点审计、固定预测器比较与训练内部选择，完整数据可复核。','',
    '## 主要发现','',
    '1. Perera官方划分下，XGBoost的强廉价基线MAE为7.8796，多构象主方案为7.8698，改善仅0.0097个百分点；RMSE由10.9851升至11.0025，汇总R²由0.8468降至0.8463。文献位阻参照MAE为7.8549，同维随机种子37为7.8346，均优于主方案。RF下主方案MAE由7.8977降至7.8923，改善同样很小。',
    '2. 局部正向结果保留：Perera按硼侧留出时，RF加入构象均值及波动G5，MAE约改善2.480个百分点，描述性区间为[-5.159,-0.102]；但仅3/6个测试组改善，同设置XGBoost反而恶化0.411，不能作为稳定通用收益。AI_RCP硼侧留出时，XGBoost主方案改善0.439，RF反而恶化1.635。',
    '3. 45个外层设置的训练内部选择为44次廉价基线、1次文献位阻参照，没有选择新增方向性或多构象方案；唯一文献位阻选择位于已经观察的Angello历史留出。',
    '4. 主搜索之外，对5个几何分歧较大的结构追加41次新xTB优化。扩大采样后，个别L/B5仍有超过1 Å的变化，不能宣称当前有限构象集合已充分代表真实溶液构象。',
    '5. 原子/整体结合、Sterimol、埋藏体积、构象加权及xTB/DFT组合均已有文献先例。模板驱动的统一片段与方向定义具有可追溯的方法组织特点，但本轮没有证实其预测优势，不能据此宣称突破。','',
    '执行日期为2026年10月17日。候选定义和方案自审先于本轮新预测实验冻结。三套数据均已在此前研究中观察，本轮属于后续探索与稳健性诊断，不是新的盲测。第二章模板及人工例外索引复用，第四章模型和第五章联邦学习不开展新实验。','',
    '## 对应解决方案与合理性审查','',
    '几何摘要不足通过原12维、完整柄侧去除、文献位阻参照、方向及多尺度描述分别检验；单构象代表性通过独立种子、有限构象集合与权重敏感性检验；条件信息增量通过强廉价结构、廉价3D、固定电子块、同维随机及适用时错配控制检验。没有直接把XYZ列输入树模型，没有构造未实际计算的底物间距离。','',
    '原“骨架占据率”排除的只是中心碳与柄原子；新G1通过切断模板键取中心侧连通片段。两者定义不同，不预设新定义预测一定更好。柄侧其余原子本身可能有真实位阻作用，因此完整柄侧去除是另一种特征分区，并非已经证明更正确的物理修复；原量应准确称为“排除中心/柄后的其余原子占据率”。方向块以中心指向柄作为正轴，以中心另一邻键确定横向坐标；旋转/平移检查的有限网格误差单独报告。','',
    '## 文献重合与创新性边界','',
    '- [Raghavan等，JACS 2024及作者特征代码](https://raw.githubusercontent.com/priyanka-rag/suzuki_yield_predict_external/master/src/data/featurize.py)已经结合Suzuki关键原子、分子属性和VBur。当前G2并非其48维DFT特征的完整复现，不把G2对照成绩写成战胜该论文。',
    '- [Brethome、Fletcher、Paton，ACS Catalysis 2019](https://doi.org/10.1021/acscatal.8b04043)已提出构象加权Sterimol及能窗范围分析，因此构象平均和标准差本身不是本论文首创。',
    '- [Gensch等，JACS 2022 Kraken](https://doi.org/10.1021/jacs.1c09718)已结合xTB/DFT与代表性构象集合；本轮不宣称首次多层级构象描述。',
    '- [Morfeus官方Sterimol](https://digital-chemistry-laboratory.github.io/morfeus/sterimol.html)和[埋藏体积](https://digital-chemistry-laboratory.github.io/morfeus/buried_volume.html)作为本轮文献方法参照。G2为每侧L/B1/B5/3.5 Å占据率，共8维；使用0.7.2官方实现，radii和排除规则见feature_definitions.json。中心放在反应碳而非金属上，是本任务的参考定义，不称真实催化口袋。',
    '- [Ismail等，JACS 2026](https://doi.org/10.1021/jacs.6c02213)比较反应产率表示，说明3D并不自动优于拓扑表示。本轮以实际增量检验其适用性。',
    '',
    '本轮可能的增量设计在于：第二章模板统一确定角色、反应轴及片段边界，随后以同一接口组织方向性位阻和有限构象统计，并在已有拓扑/电子输入之后审查条件增量。这是需要实验支持的方法组合和可追溯接口，不能仅凭组合名称宣称突破。','',
    '## 计算与构象证据','',
    f"三套数据共{geometry['n_components']}个底物，另经异构规范SMILES核对为70个不同结构；两个种子共{geometry['n_searches']}组初始搜索，处理{geometry['n_candidate_entries']}个候选输入，新增{geometry['n_new_xtb']}次成功xTB计算、复用{geometry['n_reused_xtb']}次已有等价结果、失败{geometry['n_failed']}次。种子独立，但命中几何等价输入时共享缓存优化结果，不将其称为两套完全独立量化样本。主种子中{geometry['n_components_with_multiple_in_primary']}/70个底物保留多个构象，全部搜索平均保留{geometry['retained_mean']:.2f}个。新增作业耗时之和为{geometry['new_job_seconds_sum']:.1f}秒，属于并行作业时间之和，不能当端到端墙钟时间。",
    '',
    f"刚体旋转/平移后最大特征数值差为{geometry['max_rotation_translation_error']:.6f}，主要受数值位阻计算与网格精度影响，并非严格符号零。两个种子下L、B1、B5差值的95%分位分别为{geometry['seed_difference_95'][0]:.3f}、{geometry['seed_difference_95'][1]:.3f}、{geometry['seed_difference_95'][2]:.3f} Å；局部Morfeus占据率差值95%分位为{geometry['seed_difference_95'][3]:.3f}个百分点。有限采样下部分全局长度/宽度尚不稳定。",
    '',
    '能量权重来自GFN2-xTB/GBSA水总能，固定298.15 K；353.15 K与均匀平均为敏感性对照。它不是实测构象布居，没有包含可靠的构象自由能、溶剂动态或简并度校正。为单独研究几何改动，xTB/DFT共同电子块均保持原冻结版本，没有逐构象重算电子属性，因此组合输入不称完整的构象一致量化平均；DFT仍为原xTB几何上的单点，本轮未新增独立DFT几何优化。prediction_robustness.csv比较各特征流程重新训练后的预测，属于端到端流程敏感性，不是对同一个冻结模型直接扰动输入。','',
    '## 固定预测器结果','',
    'B为Morgan、条件、局部指纹及廉价结构量。G0旧几何12维，G1改变片段边界12维，G2文献位阻8维，G3方向块16维，G4主方案为方向块的构象加权均值16维，G5加标准差32维，G6廉价力场构象均值16维。所有方案共享外层划分与训练内预处理；X/D/XD指在B上加入固定共同电子块。旧基线与电子预测在逐数据/逐模型重放核对后复用，避免完整重复训练。','']
    for ds,vals in datasets.items():
        s=pd.DataFrame(vals['summary']);sel=s[(s.model=='xgboost')&s.arm.isin(['B','G0','G1','G2','G3','G4','G5','G6','X','D','XD','X+G4','D+G4','XD+G4'])]
        lines+=['### '+ds,'',markdown(sel[['scheme','arm','mae_mean','rmse_mean','pooled_r2']]),'',f'随机森林、全部随机/错配及权重敏感性结果完整保留于prediction/{ds}/summary.csv、pooled_metrics.csv和paired_effects.csv；下节同时列出RF主方案配对结果，未仅据XGBoost择优。','']
    lines+=['## 预先指定主方案的配对审查','',markdown(checks),'','负的ΔMAE表示改善。区间按角色留出组或底物对描述性重采样；底物共享、重复训练和历史开发限制仍在。不能将其视为独立分子总体的确认性显著性。','',
    '## 训练内部选择','',markdown(nt.groupby(['dataset','scheme','chosen']).size().reset_index(name='n')),'',
    '每个外层训练集内采用三折分组选择；一个标准误差范围内优先保留廉价或较小候选。外层指标没有用于选候选。即使个别候选外层均值较好，若训练内选择不支持，也不据此宣布它是最终最佳特征。','',
    '## 采用决定','',
    f"满足本轮较强主方案采用条件的数据集：{qualified if qualified else '无'}。45个外层设置的内部选择统计为：{nt.chosen.value_counts().to_dict()}。",
    '',
    '汇总时的保守采用审查要求同一数据集两个角色分组、XGBoost和RF均支持G4优于强廉价基线及文献位阻参照，并优于同维随机码。这个条件用于约束本论文的优势表述，不是文献统一标准，也不是预注册的数值显著性阈值；预先冻结的是候选和主比较。所有原始指标仍完整展示。局部正向结果可限定任务记录，不自动升级为普遍优越性、强机理解释或文献突破。',
    '',
    '论文是否采用性能改进须结合上述完整结果。方法定义澄清、构象覆盖和稳定性审计可以作为证据补强；不以这些质控完成替代产率优势。第四章保留原冻结输入与模型，未依据第三章外层结果重新调参。G4对旧G3的比较同时包含新搜索与平均的影响，G4对G3_newmin的比较才更接近隔离平均作用。G4对G6同时改变几何、能量排序和集合，不称纯单变量优化实验。',
    '',
    '## 扩大采样的结构审计','',
    '按两个种子的几何分歧选择5个结构，额外请求80个初始构象、最多12个多样xTB输入。选择没有使用产率或预测误差；结果从未反馈给产率特征候选或模型。其作用是检查有限预算是否足够，不是发现一个更好的外层特征版本。',
    '',
    markdown(pd.DataFrame([dict(key=r['key'],embedded=r['n_embedded'],inputs=r['n_xtb_inputs'],retained=r['n_retained'],new_xtb=r['n_new'],reused=r['n_reused'],L_change_A=r['absolute_change_from_primary'][0],B5_change_A=r['absolute_change_from_primary'][2],VBur_change_pp=r['absolute_change_from_primary'][3]) for r in expanded])) if expanded else '扩大采样审计尚未完成。',
    '',
    '## 可复核入口','',
    '- protocol.json、方案与自我审查.md：实验前候选和边界。',
    '- geometry/component_features.csv、conformer_audit.csv、features/*.json：位点、构象、均值/波动及稳定性。',
    '- prediction/*/：逐折预测、配对效应、缓存重放和训练内选择。',
    '- prediction_robustness.csv：独立搜索种子与权重变化对最终预测的影响。',
    '- evidence_summary.json、adoption_checks.csv：统一数值与采用条件。','']
    target=ROOT/'00_当前论文/04_评审与修改/第三章几何构象补实验与创新性审查_20261017.md';target.write_text('\n'.join(lines),encoding='utf-8');print(str(target));print(checks.to_string(index=False));print('nested',nt.chosen.value_counts().to_dict())
    paths=[*HERE.glob('*.py'),HERE/'protocol.json',HERE/'方案与自我审查.md',HERE/'interpretation_amendment.json',HERE/'expanded_audit_selection.json']
    dump(HERE/'source_manifest.json',[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
if __name__=='__main__':main()
