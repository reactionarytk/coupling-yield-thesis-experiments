# Suzuki1 量化描述符与多分支产率预测

第二章将底物按角色排列并输出成键中心、发生键变化的相邻原子及邻域索引。第三章用这些索引读取局部描述符，与整分子输入配对比较。第四章恢复原分支和权重，在相同测试记录上评估图、角色条件和随机森林的组合。这里的 Suzuki1 结果采用结构留出，历史 Perera 结果采用官方随机划分。[协议](quantum_fusion_protocol.json) · [历史集成结果](../../appendix/tables/table-A.3.csv)

## 第三章描述符与位点对照

程序先检查原结构中的中心、柄原子能否映射到用于量化计算的规范底物，再核验相邻关系。每种底物生成一份 ETKDGv3 构象，在有适用参数时用 MMFF94s 或 UFF 松弛，之后进行闭壳层 GFN2-xTB 单点计算。坐标用于读取几何属性，xTB 输出提供电荷、Wiberg 键级及前线轨道信息。HOMO、LUMO、能隙和偶极矩按整分子读取。构象或电子属性缺失时，完整样本实验采用训练内填补和缺失标记。

Ridge 特征实验比较 F1 基础指纹与条件、F2 位点指纹、F3 局部电子、F4 局部几何、F5 整分子电子、F6 局部电子与几何、F7 完整特征。F8 将局部位点换成等规格的结构位点，或者在各数据分区内置换电子和几何属性。正确位点与错位点对照只使用两侧可核验、可计算并存在错位控制的共同记录，采用相同的可用坐标掩码。历史 xTB 先导实验仍可复核。

3,243 种底物中，3,219 种完成了 xTB 计算，4,583 条反应的两侧底物均有结果。其余 24 种属于本轮未覆盖的自由基或断连结构。骨架、含硼侧、离去侧留出分别得到 4,118、4,115 和 4,115 条共同对照记录。[量化覆盖](results/quantum_fusion/quantum_coverage.json) · [骨架留出各折覆盖](results/quantum_fusion/feature_coverage_product_scaffold.csv)

| 共同记录的 MAE（百分点） | 产物骨架 | 含硼未见 | 离去侧未见 |
| --- | ---: | ---: | ---: |
| 整分子指纹与条件 | 14.64 | 13.76 | 15.15 |
| 加入正确位点指纹 | 14.57 | 13.69 | 15.10 |
| 加入全部特征 | 14.63 | 13.81 | 15.25 |

局部指纹带来小幅改善，局部电子与几何的联合增益没有在三组重现。全特征对错位点的三个配对区间均跨零。第二章的位点索引由此得到一次大批量读取验证，预测性能仍需以各组对照为依据。[产物骨架](results/quantum_fusion/features_paired_product_scaffold.csv) · [含硼未见](results/quantum_fusion/features_paired_boryl_unseen.csv) · [离去侧未见](results/quantum_fusion/features_paired_leaving_unseen.csv)

## 第四章分支与定权

| 分支 | 迁移后的实现 |
| --- | --- |
| 基础 GIN | 复用原 Han 风格图编码器，将两侧底物向量相加，再与指定目标产物向量一起预测 |
| 角色条件 | 复用原 `RoleModel` 的角色指纹、局部结构指纹、条件门控和低秩交互。六项历史几何公式在 Suzuki1 的新构象上重算，含训练内缺失值处理 |
| 角色 GINE | 保留共享编码、角色投影、条件门控、两侧交互和产物表示。使用经修正的条件字段投影，额外反应组分图留空 |
| 量化与局部读出扩展 | 分别给角色条件分支加入局部电子与整分子电子属性，给角色 GINE 加入中心邻域的图读出 |
| 随机森林和 XGBoost | 采用固定角色整分子指纹、目标产物和相同条件字段，随机森林也作为可选融合成员 |

固定双分支的权重为 0.60、0.40。固定三分支的权重为 0.35、0.20、0.45。三个比例依次对应基础 GIN、角色条件、角色 GINE。结构留出时，每个外层训练集先留出一个分组校正折。其余开发集做四折交叉拟合，用各分支的折外预测估计权重。

$$
\min_{w_j\geq 0,\ \sum_j w_j=1}\frac{1}{n}\sum_i\left|y_i-\sum_j w_j\hat y^{\mathrm{OOF}}_{ij}\right|
$$

各分支最后在同一开发集拟合，权重冻结后对校正池和测试池评分。原始分数确定每个模型的候选名单，随后用校正池的全局或候选残差中位数调整估值。相同候选的命中数对校正保持一致。主预算为前 10%，目标为实测产率至少 80%。测试前固定分组、预算及比较，误差区间在固定预测上按组重抽样。

主表采用单成员、图分支 18 轮、角色条件 65 轮。主表的 RF 同样预留校正折，训练样本数与前一期完整外层训练的 RF 有差别。骨架留出另检验 3/5/3 成员和两种图分支 54 轮的固定融合。历史 Perera 使用独立训练日程、多次 Dropout 推断及原构象档案。

| 全产率 MAE（百分点） | 产物骨架 | 含硼未见 | 离去侧未见 |
| --- | ---: | ---: | ---: |
| 原双分支固定权重 | 15.70 | 14.86 | 15.67 |
| 原三分支固定权重 | 16.02 | 15.42 | 16.06 |
| 原三分支训练内定权 | 15.34 | 14.39 | 15.50 |
| 量化与局部读出三分支训练内定权 | 15.20 | 14.24 | 15.32 |
| 随机森林 | 14.20 | 13.02 | 14.37 |
| 量化与局部读出三分支加入 RF | 14.08 | 12.97 | 14.34 |
| 训练内选出的融合 | 14.13 | 12.96 | 14.32 |

固定三分支在三组均优于单个角色 GINE，同时高于原双分支和 RF 的误差。仅给角色条件分支增加电子属性，三组 MAE 减少约 0.05–0.22，配对区间都跨零。局部图读出在两个单侧留出下分别降低 0.43 和 0.30，骨架留出的区间跨零。局部读出同时增加参数，因此还需结合前期等容量实验判断位点本身的贡献。训练内所选融合中 RF 的平均权重为 81.1%、86.5% 和 88.6%，相对 RF 的 MAE 平均改善 0.05–0.07，三组区间均跨零。展开后的量化加 RF 配置在骨架留出降低 0.12，另两组区间跨零。[骨架配对](results/quantum_fusion/fusion_paired_product_scaffold.csv) · [含硼配对](results/quantum_fusion/fusion_paired_boryl_unseen.csv) · [离去侧配对](results/quantum_fusion/fusion_paired_leaving_unseen.csv)

骨架留出中，3/5/3 成员使固定三分支的 MAE 从 16.02 降至 15.89。只把原图分支训练延长到 54 轮，固定三分支 MAE 为 15.30，相对同口径的 RF 仍高 1.10，配对区间为 [0.79, 1.44]。这两项分别检验增加成员和延长训练的作用，适用范围为本次骨架留出。[全产率分段结果](results/quantum_fusion/fusion_full_product_scaffold.csv) · [逐折训练成本](results/quantum_fusion/fusion_training_cost_product_scaffold.csv)

前 10% 的实测达标比例，RF 为 74.0%、81.3% 和 68.5%，所选融合为 70.8%、79.6% 和 68.5%。锁定所选融合各自的候选后，中位残差校正让 MAE 分别从 8.86 降至 8.47、从 7.43 降至 6.98、从 10.06 降至 10.00。三组配对区间仅含硼留出低于零。前 10% 条件下，RF 在骨架和含硼留出中有更高命中比例。入选集合可能不同，候选内误差仅用于同一排序器的校正对照。[筛选与校正表](results/quantum_fusion/)

## 复跑

输入文件和环境见 [Suzuki1 实验说明](README.md)。另外设置 `SUZUKI1_XTB_BIN` 指向 xTB。使用已有的底物角色输出时，`SUZUKI1_LEGACY_ROLE_DIR` 指向原角色缓存目录。全部逐条结果写在本地 `quantum_fusion/`。

```bash
python experiments/suzuki1/code/quantum_descriptors.py --workers 6
python experiments/suzuki1/code/quantum_features.py product_scaffold
python experiments/suzuki1/code/quantum_features.py boryl_unseen
python experiments/suzuki1/code/quantum_features.py leaving_unseen
python experiments/suzuki1/code/fusion_graph.py product_scaffold boryl_unseen leaving_unseen
python experiments/suzuki1/code/fusion_tabular.py product_scaffold
python experiments/suzuki1/code/fusion_tabular.py boryl_unseen
python experiments/suzuki1/code/fusion_tabular.py leaving_unseen
python experiments/suzuki1/code/fusion_evaluate.py product_scaffold
python experiments/suzuki1/code/fusion_evaluate.py boryl_unseen
python experiments/suzuki1/code/fusion_evaluate.py leaving_unseen
python scripts/verify_results.py
```

复跑骨架留出敏感性实验时，在基础运行上分别以 1524、2524 执行 `fusion_graph.py product_scaffold --evaluate-only --branches gin gine --seed <seed>`，以 1524、2524、3524、4524 执行 `fusion_tabular.py product_scaffold --evaluate-only --branches role_geometry --seed <seed>`。延长预算使用 `fusion_graph.py product_scaffold --evaluate-only --branches gin gine --epochs 54`。最后运行 `fusion_evaluate.py product_scaffold --multiseed --long-graph-epochs 54`。
