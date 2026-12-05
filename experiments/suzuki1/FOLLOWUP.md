# Suzuki1 补充实验

第二章使用 Suzuki1 归纳父模板，输出角色顺序和经核验的成键位点。第三章使用同一批记录检验这些结构信息如何进入产率特征。第四章在不同的结构留出条件下评价排序和产率估值。产物骨架留出包含 4,627 条，两个单侧底物留出各包含 4,623 条。每种留出均采用五折，测试组与对应训练组分开。[协议](followup_protocol.json) · [原始实验说明](README.md)

## 条件字段处理

催化剂和溶剂按大小写敏感的 SMILES 解析并规范化。当前 Suzuki1 的有效字段中未发现小写化实际合并了不同结构。催化剂有 20 次无法解析的标记，按原文本单列。温度包含 3,805 条单值、133 条区间、115 条多阶段及 574 条缺失。温度输入采用取值中点、跨度和状态标记。每个训练折独立建立条件词表，测试中未见标记使用词表外编码并单独统计覆盖率。

| 划分 | 随机森林旧编码 MAE | 新编码 MAE |
| --- | ---: | ---: |
| 产物骨架留出 | 13.91 | 13.86 |
| 含硼底物未见 | 12.73 | 12.67 |
| 离去侧底物未见 | 14.12 | 14.03 |

表内 MAE 单位为产率百分点。对照采用相同的 100 棵树和相同的训练集。编码修正使输入更符合原始字段含义，三种留出的误差变化均不足 0.10 个百分点。[字段审计](results/followup/condition_audit.json) · [各模型的编码对照](results/followup/encoding_summary.csv)

## 第三章角色一致性与位点增量

交换原始输入顺序时，未对齐模型同一反应的两次预测平均相差 10.85 和 10.56 个百分点。换序增强把平均差降到约 0.002 个百分点，固定角色与学习角色在本次回放中也保持稳定。产物骨架留出的 4,463 条学习流程接受记录里，3 条与固定规则的底物顺序不同。含硼底物留出接受 4,460 条，两者在这些记录上的顺序一致。

对学习失败的记录，分别采用固定含硼规则和对称编码。采用对称编码时，相对固定角色的 MAE 差为 +0.016 和 +0.021 个百分点，95% 配对区间上界分别为 +0.076 和 +0.087，均低于协议采用的探索性界值 +0.5。学习流程已知反应属于 Suzuki 家族。结果支持角色对齐作为输入整理和位点特征接口，尚不足以判断真实分歧记录上的哪种角色判定更好。[骨架留出角色对照](results/followup/role_noninferiority_product_scaffold.csv) · [含硼底物留出角色对照](results/followup/role_noninferiority_boryl_unseen.csv)

在能够为正确位点和错位点构造同规格特征的记录上，半径 2 位指纹加入正确位点后，较整分子指纹的 MAE 分别少 0.096 和 0.090 个百分点。与第一种错位点比较，两个全样本配对区间均跨零。与第二种错位点比较，配对差分别为 −0.138 和 −0.106。按测试反应对训练集的最近邻相似度分层后，最低相似度组相比第一种错位点少 0.199 和 0.405 个百分点。这是多组特征和相似度分层中的探索结果。主预测采用整分子表示，有核验位点时可用来分析局部信息的作用。[骨架留出位点对照](results/followup/feature_redundancy_product_scaffold.csv) · [含硼底物留出位点对照](results/followup/feature_redundancy_boryl_unseen.csv)

## 第四章筛选与估值

外层每折先在训练组里做四折交叉拟合，为每条训练记录生成一次折外预测。在每个内层验证池中按预测值取同预算候选，用这些候选的残差估计校正量。之后在完整外层训练集重训基础模型。测试候选名单由该模型的原始评分一次确定，无校正、全局中位残差、候选中位残差、线性、分位数、保序、分段、分段收缩及高产率专用模型都在这份名单上评价。高产率专用模型与 XGBoost 排序配对。

| 留出方式 | 前 10% 条数 | 实测产率 ≥80% | 原始 MAE | 候选中位残差 MAE | 分段收缩 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 产物骨架 | 462 | 75.1% | 8.69 | 8.00 | 8.05 |
| 含硼底物 | 460 | 83.5% | 7.24 | 6.56 | 6.51 |
| 离去侧底物 | 460 | 72.2% | 9.37 | 8.72 | 8.73 |

主表使用随机森林，候选池中实测 ≥80% 的比例约为 27.8%。取前 10% 找回全部高产率记录的约 26% 至 30%。各校正方法沿用同一候选名单，命中比例相同。候选中位残差降低了三个留出的 MAE，同时骨架留出上高估超过 10 个百分点的比例从 11.0% 增至 14.7%，应同时报告误差方向。分段收缩相对候选中位残差的三组 95% 配对区间上界均大于零。[5% 至 50% 的各预算结果](results/followup/candidate_summary.csv) · [配对区间](results/followup/candidate_paired.csv)

重随机种子后，骨架留出候选 MAE 从 8.96 降到 8.01，分段收缩为 8.05。只留一个内层校正折且不重训随机森林，三个留出的候选中位残差仍降低 MAE。改用绝对误差目标的 XGBoost 后，骨架留出 MAE 从 10.14 变为 10.24。各项敏感性检验沿用自己的原始排序名单。原角色 GINE 的轮数上限从 36 增至 72，骨架留出 MAE 从 15.21 变为 15.10，配对差的 95% 区间为 [−0.44, +0.22]。结论限于现有模型和训练预算。[GINE 逐折结果](results/followup/graph_budget_by_fold.csv) · [轮数敏感性区间](results/followup/graph_budget_comparison.json)

## 跨来源测试

用 Suzuki1 训练，并在独立输入文件的 Crystal-Yield USPTO 专利记录上评价。两边的条件字段口径不同，迁移模型只用两侧底物和指定目标产物。外部记录按不含原子映射的规范结构检查，剔除与训练集相同的底物对，按底物、产物、产率和条件去重。该测试属于跨数据来源的回顾性评价。Suzuki1 尚未逐条对应 DOI、专利家族和产率测定方式，同一底物对的排查只能排除这一层面的重合。[Crystal-Yield 作者数据](https://github.com/emmaking-smith/Modular_Latent_Space/tree/master/suzuki) · [外部样本审计](results/followup/external_cohort.json) · [外部各预算结果](results/followup/external_summary.csv) · [外部配对结果](results/followup/external_paired.csv)

外部测试保留 8,383 条。随机森林全样本 MAE 为 20.45，1,693 条双侧底物均未见记录的 MAE 为 22.91。前 10% 的 838 条中，实测 ≥80% 的比例为 41.5%，外部池的对应比例为 26.2%。直接使用在 Suzuki1 拟合的候选中位残差，前 10% 的 MAE 从 18.03 升至 18.80，配对差的 95% 区间为 [+0.48, +1.05]。分段收缩的 MAE 为 18.85。

Suzuki1 内部严格双侧同时未见时，任何共享一侧底物的记录必须处于同一训练或测试分组。沿共享底物连通后，最大的组含 3,841 条，占合格样本的 83.1%。因此主表采用两个单侧留出，另外在专利测试中报告两侧底物均未见的子集。[双侧留出可行性审计](results/followup/double_unseen_audit.json) · [外部全产率结果](results/followup/external_full_metrics.csv)

## 复跑

先按首轮实验说明准备四个 Suzuki1 本地输入。在相同输入目录另放两份 Crystal-Yield 作者文件 `suzuki_from_arom_USPTO_parsed_het.txt` 和 `suzuki_from_arom_USPTO_parsed_homo.txt`。如已有预整理的 CSV，可用 `SUZUKI1_EXTERNAL_CSV` 指定同字段的文件。[Suzuki1 输入和运行环境](README.md#复跑实验) · [Crystal-Yield 作者数据](https://github.com/emmaking-smith/Modular_Latent_Space/tree/master/suzuki)

```bash
python experiments/suzuki1/code/phase2_features.py product_scaffold
python experiments/suzuki1/code/phase2_features.py boryl_unseen
python experiments/suzuki1/code/phase2_calibration.py product_scaffold
python experiments/suzuki1/code/phase2_calibration.py boryl_unseen
python experiments/suzuki1/code/phase2_calibration.py leaving_unseen
python experiments/suzuki1/code/phase2_calibration.py product_scaffold --seed 1524 --no-controls
python experiments/suzuki1/code/phase2_calibration.py product_scaffold --models xgb_mae --tag absolute --no-controls
python experiments/suzuki1/code/phase2_external.py
python experiments/suzuki1/code/phase2_summary.py
python scripts/verify_results.py
```

复跑 GINE 轮数对照时，先保存首轮训练输出目录中的 `followup/`，把该目录设为 `SUZUKI1_LEGACY_ROLE_DIR`。在新工作输出的 `followup/` 中放入五份 `roles_product_scaffold_*.json`，然后运行 `python experiments/suzuki1/code/graph.py --protocol product_scaffold --models original --epochs 72 --refit --tag graph_long`，再运行汇总脚本。两个轮数的逐条结果保存在各自的本地目录。

配对区间使用 3,000 次分组重抽样，衡量固定预测在当前结构分组上的误差差异。三个 Suzuki1 留出协议都属于同一语料，产物骨架与含硼底物划分也已在先前方法比较中使用。
