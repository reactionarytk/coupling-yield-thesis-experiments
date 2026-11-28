# 反应角色对齐与父模板归纳

程序从同一偶联家族的已映射反应中识别跨底物的新键，提取两个成键端点。训练时重复条件下的同一结构和键变化只计一票。端点特征包括中心原子、局部键变化和保留的邻接关系。V1 把原有角色学习移到主导变化筛选之前。V2 默认使用数据中的高差异端点作为多个起点，交替比较两种端点排列并更新特征频率，保存目标值最高的已更新原型。

原型学习使用无序端点对。原子映射号承担结构对应和位点回查，底物位置用于回查原始输入。训练和应用共用排列分差与最低单侧相似度的门槛。模型拟合后，可以用训练集中的结构参照冻结化学名称，也可以指定一个已知训练底物作为 A 侧。Suzuki 命名后按含硼侧、离去侧输出。接受的训练记录按固定角色统计键变化，程序据此建立候选父模板。基准实验在训练集内部确定拒识阈值和模板，之后冻结模型用于外部测试。

## 验证结果

表中分母为各划分的全部测试记录。严格通过要求角色分配被接受、模板命中、成键位点和两侧角色都与独立结构参照一致。独立参照由映射后记录的局部结构规则确定，反应位点难以唯一判定的记录仍计入总数。

| 家族 | 历史骨架留出旧流程 | 历史骨架留出 V1 | 历史骨架留出 V2 | 无序骨架键留出 V2 | 随机划分 V2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heck | 292/332 | 292/332 | 292/332 | 308/332 | 313/332 |
| Suzuki | 880/922 | 880/922 | 880/922 | 897/922 | 905/922 |

无序骨架键取两个端点骨架键中排序在前的一个，分组在角色学习前冻结。它检验分组键是否重叠。两侧各自都未见属于更严格的划分。

- **E1 角色识别。** 历史骨架留出中，V2 在有独立参照的已分配样本上，Heck 正确 293/299，Suzuki 正确 880/880。JSON 中列出输入顺序、映射号排序及历史算法的结果。
- **E2 初始化。** 在相同预设特征和门槛下比较规范排序、输入位置、随机初始化、最大端点差异和多起点。查看目标值、原型相似度和角色结果。多起点是在训练集上比较备选原型的一种方式，本批数据未显示其带来更高的角色正确数。
- **E3 特征。** 依次评估中心、消失键、变化键、保留邻域和中心原子属性，另保留基准特征。中心原子单独使用时，Suzuki 训练样本无法唯一确定化学命名。扩充特征的作用以消融结果为准。
- **E4 父模板。** 在相同划分与口径下比较输入顺序基线、历史模板优先流程和 V1/V2。表中三条训练流程的通过数相同。
- **E5 外部数据。** Perera 有 15 个与训练来源无完全重复的去重底物对。以原始无映射反应为入口时，有 5 条未生成可用端点，严格通过 8/15。以第三章已有映射记录为入口时，15/15 的双侧角色映射号和局部原子索引一致，12/15 通过本版父模板核验。
- **E6 输入表示。** 历史骨架留出的 1,254 条记录逐条检验底物换序、映射重编号和 SMILES 随机化。三种变换均保持判定结果、接受记录对应位点和模板核验结果。每种输入表示中的位点索引均重新核对。

第五章用公开 Perera 数据模拟私有端，复跑了 60 组既有设置。换序后的客户端查询向量以及同一噪声下的 `ε=2` 校正预测与有序版本逐项一致。重复划分中的回放行数合计为 237,778，含同一记录在多个设置中的重复出现。

[汇总 CSV](../../results/role-first/summary.csv) · [Heck 详细结果](../../results/role-first/heck_role_first.json) · [Suzuki 详细结果](../../results/role-first/suzuki_role_first.json) · [第三章索引核对](../../results/role-first/chapter3_perera_interface.json) · [第五章回放](../../results/role-first/chapter5_role_alignment_replay.csv)

## 运行

在本目录运行以下命令。验证环境使用 Python 3.9.21；处理已有原子映射的数据时，只需安装所列依赖。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python role_alignment.py fit train.csv --family Suzuki --package package.json --out train_roles.json
python role_alignment.py apply test.csv --package package.json --out test_roles.json
```

输入可为每行一条反应的文本，也可为带 `mapped_reaction` 或 `reaction` 列的 CSV。默认批量拟合采用预设门槛和平衡模板。使用 `--anchor-a` 可通过已知训练底物指定角色 A。省略角色命名参数时，输出中性的 A/B。无映射输入另需本地 LocalMapper，外部实验使用其 202403 模型。

复跑基准实验时，传入本地原始证据报告，其 `records` 包含映射反应和 RDChiral 精确模板。报告校验值记录在结果 JSON 的 `source_digest`。第五章回放脚本依赖论文工作区的历史归档数据和公共模型产物。

```bash
python benchmark_role_first.py --heck-evidence HECK.json --suzuki-evidence SUZUKI.json --suzuki-external PERERA.csv --output-dir results_role_first
python verify_perera_interface.py template_role_reaction_map.csv results_role_first/suzuki_role_first.json
```

历史代码见本章 [E02_01](../E02_01/family_conditioned_parent_validation) 及仓库历史提交。旧版冻结角色包仍支持 `apply`。
