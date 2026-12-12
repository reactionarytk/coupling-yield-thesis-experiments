## 技术重合审计

[ReactionForge 公开项目](https://github.com/kroy3/ReactionForge) 的 Suzuki 任务与本工作相关。参考任务指定的交叉注意力方向，不把仓库、预印本与本数据的分数视为同一协议。[YieldNet](https://proceedings.mlr.press/v267/ghosh25a.html) 研究通过可微原子对应学习凝聚图，[AlignReact](https://doi.org/10.1186/s13321-026-01201-w) 涉及原子对应与条件适配，[3DReact](https://pubmed.ncbi.nlm.nih.gov/39007724/) 涉及三维反应几何。RSGT 仅检验本数据上模板核验、距离消息与结构变化读出的增量。未宣称基础模块首创。ReactionForge 的 DOI 页面本次未能直接读回。

当前为 CPU 环境。使用 PyTorch 稀疏边索引聚合与掩码多头注意力。预先固定 32 维、64 条批量、16 轮共同训练预算，不在重复使用的开发折选择超参数，也不利用外折早停。限制是只能评价该预算下的实现。历史 GINE 读出和输入不同，本次另训 M3。
