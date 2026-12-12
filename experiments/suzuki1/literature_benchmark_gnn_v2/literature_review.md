# 文献与可比性

[Schwaller 等的原始 Yield-BERT](https://doi.org/10.1088/2632-2153/abc81d)使用预训练反应序列。另见[数据增强工作](https://doi.org/10.26434/chemrxiv.13286741)与[作者实现](https://github.com/rxn4chemistry/rxn_yields/tree/d9e6b87ce1b881978490d68bfc00021e3b48127a)。增强论文表1是 Buchwald–Hartwig 的十次 70/30 随机划分。规范序列、五次组分置换和十五次随机化的平均 R² 分别为 0.951、0.964、0.970。表3的添加剂留出没有得到同样稳定的改善。该增强工作对应研讨会及预印本，与原始论文分开。不能将文献的 R² 当作 Suzuki1 的 MAE。

[Kwon 等 2025，Interpretation of chemical reaction yields with graph neural additive network](https://doi.org/10.1088/2632-2153/addfaa) 与[作者代码](https://github.com/seokhokang/interpretable_yield_prediction/tree/070fc4540999265f389ee9c08ae21c5a32057e09)。作者 Suzuki 示例以4032条作为训练集，十个预定义划分，标准协议也报告不同训练规模。分子共享参数，组分对产率的贡献在反应上下文下求和。公开高通量体系与本轮真实记录的底物覆盖及条件字段不同，历史 Perera 结果只作来源对照。不得按论文数字反推本数据误差。

统一记录与相同信息是两个问题。文献输入保留可解析的催化剂和溶剂，无法直接容纳试剂文本和温度。与历史全信息 RF 的差异同时包括输入差异，不能单独归因于架构。GNAN 和 Yield-BERT 都有指定目标产物。另有四条角色歧义记录保留在骨架评价，单侧方向沿用原协议。预训练可能包含相关专利结构，无法排除重叠。